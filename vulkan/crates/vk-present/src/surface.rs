//! Platform-abstracted presentation surface hosts (`SurfaceHost`).
//!
//! Supported surface hosts:
//! - [`HeadlessSurfaceHost`]: Always available on every platform; requires zero display server
//!   and supports offscreen frame capture readback for CI and validation suites.
//! - [`WaylandSurfaceHost`] (`#[cfg(target_os = "linux")]`): Strictly `VK_KHR_wayland_surface`
//!   using raw `wl_display` / `wl_surface` pointers.
//! - `Win32SurfaceHost` (`#[cfg(windows)]`): Strictly `VK_KHR_win32_surface` using raw
//!   `HINSTANCE` / `HWND` handles.

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ash::vk;
use parking_lot::Mutex;
use vk_backend::{SurfaceMode, VulkanInstance};

use crate::error::PresentError;
#[cfg(any(target_os = "linux", windows))]
use crate::error::VkResultExt;

/// Client surface dimensions in physical pixels.
///
/// A width or height of `0` signals a minimized / occluded window where swapchain
/// acquire and present must be skipped while the frame pacer continues ticking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SurfaceExtent {
    /// Client width in pixels (`0` when minimized).
    pub width: u32,
    /// Client height in pixels (`0` when minimized).
    pub height: u32,
}

impl SurfaceExtent {
    /// Constructs a new [`SurfaceExtent`].
    #[inline]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Returns `true` when either dimension is zero (window minimized / non-presentable).
    #[inline]
    pub const fn is_minimized(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Converts to `vk::Extent2D`.
    #[inline]
    pub const fn to_vk(self) -> vk::Extent2D {
        vk::Extent2D {
            width: self.width,
            height: self.height,
        }
    }

    /// Converts from `vk::Extent2D`.
    #[inline]
    pub const fn from_vk(ext: vk::Extent2D) -> Self {
        Self {
            width: ext.width,
            height: ext.height,
        }
    }

    /// Packs `(width, height)` into a single `u64` for tear-free atomic updates.
    #[inline]
    pub const fn pack_u64(self) -> u64 {
        ((self.width as u64) << 32) | (self.height as u64)
    }

    /// Unpacks a `u64` produced by [`Self::pack_u64`] back into [`SurfaceExtent`].
    #[inline]
    pub const fn unpack_u64(packed: u64) -> Self {
        Self {
            width: (packed >> 32) as u32,
            height: packed as u32,
        }
    }
}

/// Desired presentation color space / transfer curve reported by the host display.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SurfaceColorSpace {
    /// Standard dynamic range sRGB Rec.709 (`VK_COLOR_SPACE_SRGB_NONLINEAR_KHR`).
    #[default]
    SdrSrgb,
    /// High dynamic range HDR10 ST.2084 (PQ) Rec.2020 (`VK_COLOR_SPACE_HDR10_ST2084_EXT`).
    Hdr10St2084,
    /// Extended linear sRGB / scRGB (`VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT`).
    ExtendedLinear,
}

impl SurfaceColorSpace {
    /// Converts to the corresponding Vulkan `VkColorSpaceKHR`.
    #[inline]
    pub const fn to_vk(self) -> vk::ColorSpaceKHR {
        match self {
            Self::SdrSrgb => vk::ColorSpaceKHR::SRGB_NONLINEAR,
            Self::Hdr10St2084 => vk::ColorSpaceKHR::HDR10_ST2084_EXT,
            Self::ExtendedLinear => vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT,
        }
    }

    /// Returns `true` if this color space targets HDR10 ST.2084 output.
    #[inline]
    pub const fn is_hdr10(self) -> bool {
        matches!(self, Self::Hdr10St2084)
    }
}

/// Window / surface lifecycle event delivered from or to the [`SurfaceHost`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceEvent {
    /// Client area resized to a new extent (may be `0x0` on minimize).
    Resized(SurfaceExtent),
    /// Window gained or lost input focus (`true` = focused, `false` = unfocused).
    FocusChanged(bool),
    /// Pointer capture state changed (`true` = captured/locked, `false` = released).
    PointerCaptureChanged(bool),
    /// Display HDR/SDR color space preference changed.
    ColorSpaceChanged(SurfaceColorSpace),
    /// Native display surface became invalid and must be recreated.
    SurfaceInvalidated,
}

/// Host-side captured frame read back from a headless or capture-enabled presenter.
#[derive(Clone, Debug)]
pub struct CapturedFrame {
    /// Monotonic presented frame number (`1..`).
    pub frame_index: u64,
    /// Dimensions in pixels.
    pub extent: SurfaceExtent,
    /// Vulkan pixel format of `pixels`.
    pub format: vk::Format,
    /// Color space active when this frame was produced.
    pub color_space: SurfaceColorSpace,
    /// Tightly packed row-major pixel bytes (`extent.width * extent.height * bpp`).
    pub pixels: Vec<u8>,
}

/// Platform-independent surface host trait bridging OS window systems and headless CI
/// into `vk-present`'s WSI lifecycle state machine.
pub trait SurfaceHost: Send + Sync {
    /// Returns the [`SurfaceMode`] implemented by this host.
    fn surface_mode(&self) -> SurfaceMode;

    /// Returns the required Vulkan instance extensions for this surface host.
    fn required_instance_extensions(&self) -> &'static [&'static CStr];

    /// Returns `true` if this host runs purely offscreen without a `VkSurfaceKHR`.
    fn is_headless(&self) -> bool {
        self.surface_mode() == SurfaceMode::Headless
    }

    /// Creates a fresh `VkSurfaceKHR` bound to the native window, or returns `Ok(None)`
    /// for headless offscreen hosts.
    ///
    /// Called at startup and again during `VK_ERROR_SURFACE_LOST_KHR` recovery after the
    /// old swapchain and surface have been destroyed.
    fn create_vk_surface(
        &self,
        instance: &VulkanInstance,
    ) -> Result<Option<vk::SurfaceKHR>, PresentError>;

    /// Queries the current client extent in pixels (`0x0` when minimized).
    fn client_extent(&self) -> SurfaceExtent;

    /// Returns `true` if the window is currently minimized (`width == 0 || height == 0`).
    fn is_minimized(&self) -> bool {
        self.client_extent().is_minimized()
    }

    /// Queries the active display color space (SDR sRGB vs HDR10 ST.2084 vs linear).
    fn color_space(&self) -> SurfaceColorSpace;

    /// Returns `true` if the host window currently has input focus.
    fn is_focused(&self) -> bool {
        true
    }

    /// Requests pointer capture state change (e.g. release on focus loss, reacquire on regain).
    fn set_pointer_capture(&self, _captured: bool) {}

    /// Drains any pending [`SurfaceEvent`]s queued by the windowing layer.
    fn drain_events(&self) -> Vec<SurfaceEvent> {
        Vec::new()
    }

    /// Optional callback invoked when headless / capture readback finishes a frame.
    fn on_frame_captured(&self, _frame: CapturedFrame) {}
}

/// Always-available offscreen [`SurfaceHost`] requiring zero display server.
///
/// Supports deterministic extent updates, minimize (`0x0`) simulation, HDR/SDR color-space
/// switching, focus/capture event injection, surface-recreate counting, and offscreen
/// pixel readback storage for CI and VVL tests.
pub struct HeadlessSurfaceHost {
    extent_packed: AtomicU64,
    focused: AtomicBool,
    pointer_captured: AtomicBool,
    surface_create_count: AtomicU64,
    color_space: Mutex<SurfaceColorSpace>,
    events: Mutex<Vec<SurfaceEvent>>,
    last_capture: Mutex<Option<CapturedFrame>>,
    capture_history_limit: usize,
    capture_history: Mutex<Vec<CapturedFrame>>,
}

impl HeadlessSurfaceHost {
    /// Creates a new headless surface host with initial client dimensions.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            extent_packed: AtomicU64::new(SurfaceExtent::new(width, height).pack_u64()),
            focused: AtomicBool::new(true),
            pointer_captured: AtomicBool::new(false),
            surface_create_count: AtomicU64::new(0),
            color_space: Mutex::new(SurfaceColorSpace::SdrSrgb),
            events: Mutex::new(Vec::new()),
            last_capture: Mutex::new(None),
            capture_history_limit: 8,
            capture_history: Mutex::new(Vec::new()),
        }
    }

    /// Updates the simulated client extent and enqueues a [`SurfaceEvent::Resized`] event.
    ///
    /// Pass `(0, 0)` to simulate window minimization.
    pub fn set_extent(&self, width: u32, height: u32) {
        let ext = SurfaceExtent::new(width, height);
        self.extent_packed.store(ext.pack_u64(), Ordering::Release);
        self.events.lock().push(SurfaceEvent::Resized(ext));
    }

    /// Updates the simulated display color space and enqueues [`SurfaceEvent::ColorSpaceChanged`].
    pub fn set_color_space(&self, color_space: SurfaceColorSpace) {
        *self.color_space.lock() = color_space;
        self.events
            .lock()
            .push(SurfaceEvent::ColorSpaceChanged(color_space));
    }

    /// Updates simulated window focus and enqueues [`SurfaceEvent::FocusChanged`].
    pub fn set_focused(&self, focused: bool) {
        self.focused.store(focused, Ordering::Release);
        self.events.lock().push(SurfaceEvent::FocusChanged(focused));
    }

    /// Enqueues a [`SurfaceEvent::SurfaceInvalidated`] notification.
    pub fn invalidate_surface(&self) {
        self.events.lock().push(SurfaceEvent::SurfaceInvalidated);
    }

    /// Returns whether pointer capture is currently active on this host.
    #[inline]
    pub fn pointer_captured(&self) -> bool {
        self.pointer_captured.load(Ordering::Acquire)
    }

    /// Returns how many times `create_vk_surface` has been invoked (including recoveries).
    #[inline]
    pub fn surface_create_count(&self) -> u64 {
        self.surface_create_count.load(Ordering::Acquire)
    }

    /// Returns a clone of the most recently captured offscreen frame, if any.
    pub fn last_captured_frame(&self) -> Option<CapturedFrame> {
        self.last_capture.lock().clone()
    }

    /// Returns all retained recent captured frames (bounded by history limit).
    pub fn captured_history(&self) -> Vec<CapturedFrame> {
        self.capture_history.lock().clone()
    }

    /// Clears stored capture buffers.
    pub fn clear_captures(&self) {
        *self.last_capture.lock() = None;
        self.capture_history.lock().clear();
    }
}

impl SurfaceHost for HeadlessSurfaceHost {
    fn surface_mode(&self) -> SurfaceMode {
        SurfaceMode::Headless
    }

    fn required_instance_extensions(&self) -> &'static [&'static CStr] {
        &[]
    }

    fn create_vk_surface(
        &self,
        _instance: &VulkanInstance,
    ) -> Result<Option<vk::SurfaceKHR>, PresentError> {
        self.surface_create_count.fetch_add(1, Ordering::AcqRel);
        Ok(None)
    }

    fn client_extent(&self) -> SurfaceExtent {
        SurfaceExtent::unpack_u64(self.extent_packed.load(Ordering::Acquire))
    }

    fn color_space(&self) -> SurfaceColorSpace {
        *self.color_space.lock()
    }

    fn is_focused(&self) -> bool {
        self.focused.load(Ordering::Acquire)
    }

    fn set_pointer_capture(&self, captured: bool) {
        let prev = self.pointer_captured.swap(captured, Ordering::AcqRel);
        if prev != captured {
            self.events
                .lock()
                .push(SurfaceEvent::PointerCaptureChanged(captured));
        }
    }

    fn drain_events(&self) -> Vec<SurfaceEvent> {
        std::mem::take(&mut *self.events.lock())
    }

    fn on_frame_captured(&self, frame: CapturedFrame) {
        static TRACE_PIXELS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace_pixels = *TRACE_PIXELS.get_or_init(|| {
            std::env::var("LEONIDA_VK_TRACE_PRESENT_PIXELS")
                .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
                .unwrap_or(false)
        });
        if trace_pixels {
            let mut nonzero_rgb = 0u64;
            let mut max_rgb = 0u8;
            let mut nonzero_alpha = 0u64;
            let total_pixels = (frame.pixels.len() / 4) as u64;
            for px in frame.pixels.as_chunks::<4>().0 {
                let m = px[0].max(px[1]).max(px[2]);
                if m != 0 {
                    nonzero_rgb += 1;
                    if m > max_rgb {
                        max_rgb = m;
                    }
                }
                if px[3] != 0 {
                    nonzero_alpha += 1;
                }
            }
            tracing::info!(
                frame_index = frame.frame_index,
                width = frame.extent.width,
                height = frame.extent.height,
                format = ?frame.format,
                nonzero_rgb,
                nonzero_alpha,
                total_pixels,
                max_rgb,
                "headless present frame captured"
            );
        }
        crate::frame_dump::maybe_dump_captured_frame(&frame);
        let mut hist = self.capture_history.lock();
        if hist.len() >= self.capture_history_limit {
            hist.remove(0);
        }
        hist.push(frame.clone());
        *self.last_capture.lock() = Some(frame);
    }
}

/// Native Linux Wayland [`SurfaceHost`] strictly backed by `VK_KHR_wayland_surface`.
///
/// Wraps raw `wl_display` and `wl_surface` pointers supplied by the Wayland window owner
/// (for example SDL3 Wayland or a native Wayland client).
#[cfg(target_os = "linux")]
pub struct WaylandSurfaceHost {
    wl_display: *mut c_void,
    wl_surface: *mut c_void,
    extent_packed: AtomicU64,
    focused: AtomicBool,
    pointer_captured: AtomicBool,
    color_space: Mutex<SurfaceColorSpace>,
    events: Mutex<Vec<SurfaceEvent>>,
}

// SAFETY: `wl_display` and `wl_surface` are opaque Wayland handles whose lifetime is
// guaranteed by the caller of `WaylandSurfaceHost::from_raw_parts` to outlive this host
// and any swapchains created from it; mutable state is synchronized via atomics/mutexes.
#[cfg(target_os = "linux")]
unsafe impl Send for WaylandSurfaceHost {}
// SAFETY: Surface creation and metadata queries are externally synchronized or atomic.
#[cfg(target_os = "linux")]
unsafe impl Sync for WaylandSurfaceHost {}

#[cfg(target_os = "linux")]
impl WaylandSurfaceHost {
    /// Creates a [`WaylandSurfaceHost`] from raw `wl_display` and `wl_surface` pointers.
    ///
    /// # Safety
    /// - `wl_display` must be a valid, non-null `struct wl_display*`.
    /// - `wl_surface` must be a valid, non-null `struct wl_surface*` created on `wl_display`.
    /// - Both Wayland objects must remain alive and valid for the entire lifetime of this
    ///   [`WaylandSurfaceHost`] and any `VkSurfaceKHR` created from it.
    pub unsafe fn from_raw_parts(
        wl_display: *mut c_void,
        wl_surface: *mut c_void,
        initial_extent: SurfaceExtent,
    ) -> Result<Self, PresentError> {
        if wl_display.is_null() || wl_surface.is_null() {
            return Err(PresentError::InvalidArgument(
                "wl_display and wl_surface must be non-null".into(),
            ));
        }
        Ok(Self {
            wl_display,
            wl_surface,
            extent_packed: AtomicU64::new(initial_extent.pack_u64()),
            focused: AtomicBool::new(true),
            pointer_captured: AtomicBool::new(false),
            color_space: Mutex::new(SurfaceColorSpace::SdrSrgb),
            events: Mutex::new(Vec::new()),
        })
    }

    /// Returns the raw `wl_display` pointer.
    #[inline]
    pub fn wl_display(&self) -> *mut c_void {
        self.wl_display
    }

    /// Returns the raw `wl_surface` pointer.
    #[inline]
    pub fn wl_surface(&self) -> *mut c_void {
        self.wl_surface
    }

    /// Records a Wayland compositor configure resize (`0x0` when minimized/hidden).
    pub fn notify_resize(&self, extent: SurfaceExtent) {
        self.extent_packed
            .store(extent.pack_u64(), Ordering::Release);
        self.events.lock().push(SurfaceEvent::Resized(extent));
    }

    /// Records a Wayland keyboard/pointer focus change.
    pub fn notify_focus(&self, focused: bool) {
        self.focused.store(focused, Ordering::Release);
        self.events.lock().push(SurfaceEvent::FocusChanged(focused));
    }

    /// Records a Wayland `wp_color_management_v1` color-space update.
    pub fn notify_color_space(&self, color_space: SurfaceColorSpace) {
        *self.color_space.lock() = color_space;
        self.events
            .lock()
            .push(SurfaceEvent::ColorSpaceChanged(color_space));
    }
}

#[cfg(target_os = "linux")]
impl SurfaceHost for WaylandSurfaceHost {
    fn surface_mode(&self) -> SurfaceMode {
        SurfaceMode::Wayland
    }

    fn required_instance_extensions(&self) -> &'static [&'static CStr] {
        &[ash::khr::surface::NAME, ash::khr::wayland_surface::NAME]
    }

    fn create_vk_surface(
        &self,
        instance: &VulkanInstance,
    ) -> Result<Option<vk::SurfaceKHR>, PresentError> {
        if instance.surface_mode() != SurfaceMode::Wayland {
            return Err(PresentError::UnsupportedSurfaceMode(
                "VulkanInstance was not created with SurfaceMode::Wayland",
            ));
        }
        let loader = ash::khr::wayland_surface::Instance::new(instance.entry(), instance.raw());
        let create_info = vk::WaylandSurfaceCreateInfoKHR::default()
            .display(self.wl_display)
            .surface(self.wl_surface);
        // SAFETY: `self.wl_display` and `self.wl_surface` were validated non-null and
        // guaranteed valid by the unsafe constructor contract; `instance` enabled
        // `VK_KHR_wayland_surface`.
        let surface = unsafe {
            loader
                .create_wayland_surface(&create_info, None)
                .vk_ctx("vkCreateWaylandSurfaceKHR")?
        };
        Ok(Some(surface))
    }

    fn client_extent(&self) -> SurfaceExtent {
        SurfaceExtent::unpack_u64(self.extent_packed.load(Ordering::Acquire))
    }

    fn color_space(&self) -> SurfaceColorSpace {
        *self.color_space.lock()
    }

    fn is_focused(&self) -> bool {
        self.focused.load(Ordering::Acquire)
    }

    fn set_pointer_capture(&self, captured: bool) {
        let prev = self.pointer_captured.swap(captured, Ordering::AcqRel);
        if prev != captured {
            self.events
                .lock()
                .push(SurfaceEvent::PointerCaptureChanged(captured));
        }
    }

    fn drain_events(&self) -> Vec<SurfaceEvent> {
        std::mem::take(&mut *self.events.lock())
    }

    fn on_frame_captured(&self, frame: CapturedFrame) {
        crate::frame_dump::maybe_dump_captured_frame(&frame);
    }
}

/// Native Windows Win32 [`SurfaceHost`] strictly backed by `VK_KHR_win32_surface`.
///
/// Wraps raw `HINSTANCE` and `HWND` handles supplied by the Win32 lifecycle window owner.
#[cfg(windows)]
pub struct Win32SurfaceHost {
    hinstance: *mut c_void,
    hwnd: *mut c_void,
    extent_packed: AtomicU64,
    focused: AtomicBool,
    pointer_captured: AtomicBool,
    color_space: Mutex<SurfaceColorSpace>,
    events: Mutex<Vec<SurfaceEvent>>,
}

// SAFETY: `hinstance` and `hwnd` are opaque OS window handles guaranteed valid by the
// caller of `Win32SurfaceHost::from_raw_parts`; mutable state is synchronized via atomics/mutexes.
#[cfg(windows)]
unsafe impl Send for Win32SurfaceHost {}
// SAFETY: Surface creation and metadata queries are externally synchronized or atomic.
#[cfg(windows)]
unsafe impl Sync for Win32SurfaceHost {}

#[cfg(windows)]
impl Win32SurfaceHost {
    /// Creates a [`Win32SurfaceHost`] from raw Win32 `HINSTANCE` and `HWND` handles.
    ///
    /// # Safety
    /// - `hinstance` must be a valid module `HINSTANCE` handle (non-null).
    /// - `hwnd` must be a valid, live top-level Win32 `HWND` handle (non-null).
    /// - The window must remain alive for the entire lifetime of this [`Win32SurfaceHost`]
    ///   and any `VkSurfaceKHR` created from it.
    pub unsafe fn from_raw_parts(
        hinstance: *mut c_void,
        hwnd: *mut c_void,
        initial_extent: SurfaceExtent,
    ) -> Result<Self, PresentError> {
        if hinstance.is_null() || hwnd.is_null() {
            return Err(PresentError::InvalidArgument(
                "HINSTANCE and HWND must be non-null".into(),
            ));
        }
        Ok(Self {
            hinstance,
            hwnd,
            extent_packed: AtomicU64::new(initial_extent.pack_u64()),
            focused: AtomicBool::new(true),
            pointer_captured: AtomicBool::new(false),
            color_space: Mutex::new(SurfaceColorSpace::SdrSrgb),
            events: Mutex::new(Vec::new()),
        })
    }

    /// Returns the raw `HINSTANCE` pointer.
    #[inline]
    pub fn hinstance(&self) -> *mut c_void {
        self.hinstance
    }

    /// Returns the raw `HWND` pointer.
    #[inline]
    pub fn hwnd(&self) -> *mut c_void {
        self.hwnd
    }

    /// Records a `WM_SIZE` client extent change (`0x0` when minimized).
    pub fn notify_resize(&self, extent: SurfaceExtent) {
        self.extent_packed
            .store(extent.pack_u64(), Ordering::Release);
        self.events.lock().push(SurfaceEvent::Resized(extent));
    }

    /// Records a `WM_ACTIVATE` / `WM_SETFOCUS` / `WM_KILLFOCUS` change.
    pub fn notify_focus(&self, focused: bool) {
        self.focused.store(focused, Ordering::Release);
        self.events.lock().push(SurfaceEvent::FocusChanged(focused));
    }

    /// Records a display HDR/SDR color-space change.
    pub fn notify_color_space(&self, color_space: SurfaceColorSpace) {
        *self.color_space.lock() = color_space;
        self.events
            .lock()
            .push(SurfaceEvent::ColorSpaceChanged(color_space));
    }
}

#[cfg(windows)]
impl SurfaceHost for Win32SurfaceHost {
    fn surface_mode(&self) -> SurfaceMode {
        SurfaceMode::Win32
    }

    fn required_instance_extensions(&self) -> &'static [&'static CStr] {
        &[ash::khr::surface::NAME, ash::khr::win32_surface::NAME]
    }

    fn create_vk_surface(
        &self,
        instance: &VulkanInstance,
    ) -> Result<Option<vk::SurfaceKHR>, PresentError> {
        if instance.surface_mode() != SurfaceMode::Win32 {
            return Err(PresentError::UnsupportedSurfaceMode(
                "VulkanInstance was not created with SurfaceMode::Win32",
            ));
        }
        let loader = ash::khr::win32_surface::Instance::new(instance.entry(), instance.raw());
        let create_info = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(self.hinstance as isize)
            .hwnd(self.hwnd as isize);
        // SAFETY: `self.hinstance` and `self.hwnd` were validated non-null and guaranteed
        // valid by the unsafe constructor contract; `instance` enabled `VK_KHR_win32_surface`.
        let surface = unsafe {
            loader
                .create_win32_surface(&create_info, None)
                .vk_ctx("vkCreateWin32SurfaceKHR")?
        };
        Ok(Some(surface))
    }

    fn client_extent(&self) -> SurfaceExtent {
        SurfaceExtent::unpack_u64(self.extent_packed.load(Ordering::Acquire))
    }

    fn color_space(&self) -> SurfaceColorSpace {
        *self.color_space.lock()
    }

    fn is_focused(&self) -> bool {
        self.focused.load(Ordering::Acquire)
    }

    fn set_pointer_capture(&self, captured: bool) {
        let prev = self.pointer_captured.swap(captured, Ordering::AcqRel);
        if prev != captured {
            self.events
                .lock()
                .push(SurfaceEvent::PointerCaptureChanged(captured));
        }
    }

    fn drain_events(&self) -> Vec<SurfaceEvent> {
        std::mem::take(&mut *self.events.lock())
    }

    fn on_frame_captured(&self, frame: CapturedFrame) {
        crate::frame_dump::maybe_dump_captured_frame(&frame);
    }
}

impl<T: SurfaceHost + ?Sized> SurfaceHost for std::sync::Arc<T> {
    fn surface_mode(&self) -> SurfaceMode {
        (**self).surface_mode()
    }

    fn required_instance_extensions(&self) -> &'static [&'static CStr] {
        (**self).required_instance_extensions()
    }

    fn is_headless(&self) -> bool {
        (**self).is_headless()
    }

    fn create_vk_surface(
        &self,
        instance: &VulkanInstance,
    ) -> Result<Option<vk::SurfaceKHR>, PresentError> {
        (**self).create_vk_surface(instance)
    }

    fn client_extent(&self) -> SurfaceExtent {
        (**self).client_extent()
    }

    fn is_minimized(&self) -> bool {
        (**self).is_minimized()
    }

    fn color_space(&self) -> SurfaceColorSpace {
        (**self).color_space()
    }

    fn is_focused(&self) -> bool {
        (**self).is_focused()
    }

    fn set_pointer_capture(&self, captured: bool) {
        (**self).set_pointer_capture(captured)
    }

    fn drain_events(&self) -> Vec<SurfaceEvent> {
        (**self).drain_events()
    }

    fn on_frame_captured(&self, frame: CapturedFrame) {
        (**self).on_frame_captured(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_host_tracks_extent_minimize_focus_capture_and_color_space() {
        let host = HeadlessSurfaceHost::new(1280, 720);
        assert!(host.is_headless());
        assert_eq!(host.surface_mode(), SurfaceMode::Headless);
        assert!(host.required_instance_extensions().is_empty());
        assert_eq!(host.client_extent(), SurfaceExtent::new(1280, 720));
        assert!(!host.is_minimized());
        assert_eq!(host.color_space(), SurfaceColorSpace::SdrSrgb);
        assert!(host.is_focused());

        host.set_extent(0, 0);
        assert!(host.is_minimized());
        host.set_color_space(SurfaceColorSpace::Hdr10St2084);
        assert!(host.color_space().is_hdr10());
        host.set_focused(false);
        assert!(!host.is_focused());
        host.set_pointer_capture(true);
        assert!(host.pointer_captured());

        let events = host.drain_events();
        assert_eq!(
            events,
            vec![
                SurfaceEvent::Resized(SurfaceExtent::new(0, 0)),
                SurfaceEvent::ColorSpaceChanged(SurfaceColorSpace::Hdr10St2084),
                SurfaceEvent::FocusChanged(false),
                SurfaceEvent::PointerCaptureChanged(true),
            ]
        );
        assert!(host.drain_events().is_empty());
    }

    #[test]
    fn packed_atomic_u64_extent_is_tear_free_under_concurrent_resize() {
        let ext = SurfaceExtent::new(3840, 2160);
        assert_eq!(SurfaceExtent::unpack_u64(ext.pack_u64()), ext);
        assert_eq!(
            SurfaceExtent::unpack_u64(SurfaceExtent::new(0, 0).pack_u64()),
            SurfaceExtent::new(0, 0)
        );

        let host = std::sync::Arc::new(HeadlessSurfaceHost::new(1920, 1080));
        let writer_host = host.clone();
        let writer = std::thread::spawn(move || {
            for i in 0..2000u32 {
                if i % 2 == 0 {
                    writer_host.set_extent(1920, 1080);
                } else {
                    writer_host.set_extent(3840, 2160);
                }
            }
        });
        for _ in 0..4000 {
            let cur = host.client_extent();
            assert!(
                cur == SurfaceExtent::new(1920, 1080) || cur == SurfaceExtent::new(3840, 2160),
                "torn extent observed: {cur:?}"
            );
        }
        writer.join().expect("writer joined");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn wayland_host_rejects_null_handles_and_declares_wayland_only_extensions() {
        // SAFETY: Passing null pointers solely to test immediate null-check rejection.
        let res = unsafe {
            WaylandSurfaceHost::from_raw_parts(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                SurfaceExtent::new(1920, 1080),
            )
        };
        assert!(res.is_err());

        let dummy_display = 0x1000usize as *mut c_void;
        let dummy_surface = 0x2000usize as *mut c_void;
        // SAFETY: Test never invokes Vulkan `create_vk_surface` with these sentinel handles;
        // only extension declarations and metadata updates are exercised.
        let host = unsafe {
            WaylandSurfaceHost::from_raw_parts(
                dummy_display,
                dummy_surface,
                SurfaceExtent::new(1920, 1080),
            )
        }
        .expect("non-null handles accepted");
        assert_eq!(host.surface_mode(), SurfaceMode::Wayland);
        let exts = host.required_instance_extensions();
        assert_eq!(exts, &[ash::khr::surface::NAME, ash::khr::wayland_surface::NAME]);
    }

    #[cfg(windows)]
    #[test]
    fn win32_host_rejects_null_handles_and_tracks_lifecycle() {
        // SAFETY: Passing null pointers solely to verify immediate null-check rejection.
        let res_both = unsafe {
            Win32SurfaceHost::from_raw_parts(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                SurfaceExtent::new(1920, 1080),
            )
        };
        assert!(res_both.is_err());

        let dummy_hinst = 0x1000usize as *mut c_void;
        let dummy_hwnd = 0x2000usize as *mut c_void;
        // SAFETY: Testing partial-null rejection without calling Vulkan.
        assert!(unsafe {
            Win32SurfaceHost::from_raw_parts(dummy_hinst, std::ptr::null_mut(), SurfaceExtent::new(1, 1))
        }
        .is_err());
        // SAFETY: Testing partial-null rejection without calling Vulkan.
        assert!(unsafe {
            Win32SurfaceHost::from_raw_parts(std::ptr::null_mut(), dummy_hwnd, SurfaceExtent::new(1, 1))
        }
        .is_err());

        // SAFETY: Sentinel handles are never passed to `create_vk_surface`; only metadata and
        // event tracking are exercised.
        let host = unsafe {
            Win32SurfaceHost::from_raw_parts(
                dummy_hinst,
                dummy_hwnd,
                SurfaceExtent::new(1280, 720),
            )
        }
        .expect("non-null Win32 handles accepted");
        assert_eq!(host.surface_mode(), SurfaceMode::Win32);
        assert!(!host.is_headless());
        assert_eq!(
            host.required_instance_extensions(),
            &[ash::khr::surface::NAME, ash::khr::win32_surface::NAME]
        );
        assert_eq!(host.hinstance(), dummy_hinst);
        assert_eq!(host.hwnd(), dummy_hwnd);
        assert_eq!(host.client_extent(), SurfaceExtent::new(1280, 720));

        host.notify_resize(SurfaceExtent::new(0, 0));
        assert!(host.is_minimized());
        host.notify_resize(SurfaceExtent::new(1920, 1080));
        assert!(!host.is_minimized());
        host.notify_focus(false);
        assert!(!host.is_focused());
        host.set_pointer_capture(true);
        host.notify_color_space(SurfaceColorSpace::Hdr10St2084);
        assert!(host.color_space().is_hdr10());

        let events = host.drain_events();
        assert_eq!(
            events,
            vec![
                SurfaceEvent::Resized(SurfaceExtent::new(0, 0)),
                SurfaceEvent::Resized(SurfaceExtent::new(1920, 1080)),
                SurfaceEvent::FocusChanged(false),
                SurfaceEvent::PointerCaptureChanged(true),
                SurfaceEvent::ColorSpaceChanged(SurfaceColorSpace::Hdr10St2084),
            ]
        );
        assert!(host.drain_events().is_empty());
    }
}

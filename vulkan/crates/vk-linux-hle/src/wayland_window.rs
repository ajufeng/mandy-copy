//! Interactive native Linux **Wayland-only** window host (`libwayland-client.so.0` via
//! `dlopen`/`dlsym`), with automatic clean fallback to headless mode when `headless = true`,
//! `WAYLAND_DISPLAY` is unset, or the Wayland client library / compositor is unavailable.
//!
//! Strictly Wayland-only on Linux (zero legacy display server symbols, headers, or fallbacks).
//!
//! Lifetime soundness (H1): [`WaylandWindow`] owns its live Wayland client connection inside an
//! `Arc<Mutex<LiveWaylandClient>>`, and [`WaylandWindow::build_present_surface_host`] retains an
//! `Arc` keepalive inside the returned `Arc<dyn SurfaceHost>` so dropping [`WaylandWindow`] before
//! the presentation surface host can never disconnect `wl_display` or cause use-after-free.

use std::ffi::{CStr, c_void};
use std::sync::Arc;

use ash::vk;
#[cfg(target_os = "linux")]
use parking_lot::Mutex;
use vk_backend::{SurfaceMode, VulkanInstance};
use vk_os_pal::{
    DisplaySurfaceKind, HdrMetadata, PalError, WAYLAND_VK_INSTANCE_EXTENSIONS, WindowEvent,
    WindowExtent, WindowHost,
};
use vk_present::{
    CapturedFrame, PresentError, SurfaceColorSpace, SurfaceEvent, SurfaceExtent, SurfaceHost,
};

#[cfg(target_os = "linux")]
use crate::wayland_client::LiveWaylandClient;
use crate::wayland_pipewire::{WaylandSurfaceAdapter, probe_wayland_runtime};

/// Configuration for opening a [`WaylandWindow`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaylandWindowConfig {
    /// Initial window title applied to `xdg_toplevel.set_title`.
    pub title: String,
    /// Wayland application ID applied to `xdg_toplevel.set_app_id`.
    pub app_id: String,
    /// Initial client width in physical pixels.
    pub width: u32,
    /// Initial client height in physical pixels.
    pub height: u32,
    /// When `true`, skips connecting to any compositor and opens directly in headless mode.
    pub headless: bool,
}

impl Default for WaylandWindowConfig {
    fn default() -> Self {
        Self {
            title: String::from("Leonida"),
            app_id: String::from("leonida"),
            width: 1280,
            height: 720,
            headless: false,
        }
    }
}

/// [`SurfaceHost`] adapter retaining an `Arc<K>` keepalive token alongside `inner` so the
/// underlying native display/surface handles remain alive even if the owning [`WaylandWindow`]
/// is dropped first.
pub struct KeepAliveSurfaceHost<H: SurfaceHost, K: Send + Sync + 'static> {
    // Declared first so `inner` drops before `_keepalive` tears down OS display handles.
    inner: H,
    _keepalive: Arc<K>,
}

impl<H: SurfaceHost, K: Send + Sync + 'static> KeepAliveSurfaceHost<H, K> {
    /// Wraps `inner` with an `Arc<K>` keepalive token that is guaranteed to outlive `inner`.
    pub fn new(inner: H, keepalive: Arc<K>) -> Self {
        Self {
            inner,
            _keepalive: keepalive,
        }
    }
}

impl<H: SurfaceHost, K: Send + Sync + 'static> SurfaceHost for KeepAliveSurfaceHost<H, K> {
    fn surface_mode(&self) -> SurfaceMode {
        self.inner.surface_mode()
    }

    fn required_instance_extensions(&self) -> &'static [&'static CStr] {
        self.inner.required_instance_extensions()
    }

    fn is_headless(&self) -> bool {
        self.inner.is_headless()
    }

    fn create_vk_surface(
        &self,
        instance: &VulkanInstance,
    ) -> Result<Option<vk::SurfaceKHR>, PresentError> {
        self.inner.create_vk_surface(instance)
    }

    fn client_extent(&self) -> SurfaceExtent {
        self.inner.client_extent()
    }

    fn is_minimized(&self) -> bool {
        self.inner.is_minimized()
    }

    fn color_space(&self) -> SurfaceColorSpace {
        self.inner.color_space()
    }

    fn is_focused(&self) -> bool {
        self.inner.is_focused()
    }

    fn set_pointer_capture(&self, captured: bool) {
        self.inner.set_pointer_capture(captured);
    }

    fn drain_events(&self) -> Vec<SurfaceEvent> {
        self.inner.drain_events()
    }

    fn on_frame_captured(&self, frame: CapturedFrame) {
        self.inner.on_frame_captured(frame);
    }
}

#[cfg(target_os = "linux")]
struct LiveWaylandSurfaceHost {
    // Declared first so `WaylandSurfaceHost` drops before `LiveWaylandClient` disconnects.
    inner: vk_present::WaylandSurfaceHost,
    keepalive: Arc<Mutex<LiveWaylandClient>>,
}

#[cfg(target_os = "linux")]
impl SurfaceHost for LiveWaylandSurfaceHost {
    fn surface_mode(&self) -> SurfaceMode {
        self.inner.surface_mode()
    }

    fn required_instance_extensions(&self) -> &'static [&'static CStr] {
        self.inner.required_instance_extensions()
    }

    fn is_headless(&self) -> bool {
        self.inner.is_headless()
    }

    fn create_vk_surface(
        &self,
        instance: &VulkanInstance,
    ) -> Result<Option<vk::SurfaceKHR>, PresentError> {
        self.inner.create_vk_surface(instance)
    }

    fn client_extent(&self) -> SurfaceExtent {
        let ext = self.keepalive.lock().extent();
        SurfaceExtent::new(ext.width, ext.height)
    }

    fn color_space(&self) -> SurfaceColorSpace {
        self.inner.color_space()
    }

    fn is_focused(&self) -> bool {
        self.inner.is_focused()
    }

    fn set_pointer_capture(&self, captured: bool) {
        self.inner.set_pointer_capture(captured);
    }

    fn drain_events(&self) -> Vec<SurfaceEvent> {
        self.inner.drain_events()
    }

    fn on_frame_captured(&self, frame: CapturedFrame) {
        self.inner.on_frame_captured(frame);
    }
}

/// Interactive Wayland window host implementing [`vk_os_pal::WindowHost`] and producing a
/// [`WaylandSurfaceAdapter`] / [`vk_present::SurfaceHost`].
///
/// On Linux, dynamically loads `libwayland-client.so.0`, connects to the active Wayland
/// compositor, binds `wl_compositor`, `xdg_wm_base`, and `wl_seat` (forwarding `wl_keyboard`
/// and `wl_pointer` input), and pumps events non-blockingly. When `headless = true`,
/// `WAYLAND_DISPLAY` is unset, or a compositor cannot be reached, falls back transparently to
/// [`WaylandSurfaceAdapter::new_headless`].
pub struct WaylandWindow {
    adapter: WaylandSurfaceAdapter,
    close_requested: bool,
    keepalive_token: Arc<()>,
    // Declared last so `adapter` drops before `LiveWaylandClient` tears down Wayland handles.
    #[cfg(target_os = "linux")]
    live: Option<Arc<Mutex<LiveWaylandClient>>>,
}

impl WaylandWindow {
    /// Opens an interactive Wayland window or falls back cleanly to headless mode.
    pub fn open(config: WaylandWindowConfig) -> Self {
        let width = config.width.max(1);
        let height = config.height.max(1);

        #[cfg(target_os = "linux")]
        if !config.headless
            && probe_wayland_runtime().socket_present
            && let Some(client) = LiveWaylandClient::connect(&config)
        {
            let (wl_display, wl_surface) = client.raw_surface_handles();
            let ext = client.extent();
            let live = Arc::new(Mutex::new(client));
            // SAFETY: `wl_display` and `wl_surface` are valid non-null Wayland objects
            // owned by `live`, which stays alive inside `Self::live` (and any `SurfaceHost`
            // built via `build_present_surface_host`) until the last `Arc` drops.
            let mut adapter = unsafe {
                WaylandSurfaceAdapter::from_wayland_raw(
                    wl_display,
                    wl_surface,
                    ext.width.max(1),
                    ext.height.max(1),
                )
            };
            adapter.set_title(&config.title);
            return Self {
                adapter,
                close_requested: false,
                keepalive_token: Arc::new(()),
                live: Some(live),
            };
        }

        let _ = probe_wayland_runtime();
        let mut adapter = WaylandSurfaceAdapter::new_headless(width, height);
        adapter.set_title(&config.title);
        Self {
            adapter,
            close_requested: false,
            keepalive_token: Arc::new(()),
            #[cfg(target_os = "linux")]
            live: None,
        }
    }

    /// Creates a headless window without attempting any compositor connection.
    pub fn new_headless(width: u32, height: u32) -> Self {
        Self::open(WaylandWindowConfig {
            width,
            height,
            headless: true,
            ..WaylandWindowConfig::default()
        })
    }

    /// Returns `true` when operating in headless fallback mode (no live Wayland compositor).
    #[inline]
    pub fn is_headless(&self) -> bool {
        self.adapter.is_headless()
    }

    /// Returns `true` once the compositor has sent `xdg_toplevel.close` (or a synthetic close).
    #[inline]
    pub const fn close_requested(&self) -> bool {
        self.close_requested
    }

    /// Returns a shared reference to the underlying [`WaylandSurfaceAdapter`].
    #[inline]
    pub const fn surface_adapter(&self) -> &WaylandSurfaceAdapter {
        &self.adapter
    }

    /// Returns the strong reference count keeping this window's native surface backend alive
    /// (incremented for every live [`SurfaceHost`] created via [`Self::build_present_surface_host`]).
    #[inline]
    pub fn surface_keepalive_refs(&self) -> usize {
        #[cfg(target_os = "linux")]
        if let Some(ref client) = self.live {
            return Arc::strong_count(client);
        }
        Arc::strong_count(&self.keepalive_token)
    }

    /// Enqueues a synthetic [`WindowEvent`] (useful for deterministic headless/CI testing).
    pub fn push_synthetic_event(&mut self, event: WindowEvent) {
        if matches!(event, WindowEvent::CloseRequested) {
            self.close_requested = true;
        }
        self.adapter.push_event(event);
    }

    /// Constructs a [`vk_present::SurfaceHost`] (`WaylandSurfaceHost` on Linux when a live
    /// compositor connection is active, otherwise `HeadlessSurfaceHost`), retaining an `Arc`
    /// keepalive to the underlying Wayland client so dropping [`WaylandWindow`] early can
    /// never invalidate `wl_display` / `wl_surface`.
    pub fn build_present_surface_host(&self) -> Result<Arc<dyn SurfaceHost>, PalError> {
        let ext = self.extent();
        #[cfg(target_os = "linux")]
        if let (DisplaySurfaceKind::Wayland { display, surface }, Some(client)) =
            (self.adapter.surface_kind(), self.live.as_ref())
        {
            // SAFETY: `display` and `surface` are live non-null Wayland objects kept alive by
            // `Arc::clone(client)` inside `LiveWaylandSurfaceHost` until after `inner` drops.
            let inner = unsafe {
                vk_present::WaylandSurfaceHost::from_raw_parts(
                    display,
                    surface,
                    SurfaceExtent::new(ext.width.max(1), ext.height.max(1)),
                )
            }
            .map_err(|_| PalError::InvalidArgument {
                detail: "failed to construct WaylandSurfaceHost from live Wayland handles",
            })?;
            return Ok(Arc::new(LiveWaylandSurfaceHost {
                inner,
                keepalive: Arc::clone(client),
            }));
        }
        Ok(Arc::new(KeepAliveSurfaceHost::new(
            vk_present::HeadlessSurfaceHost::new(ext.width.max(1), ext.height.max(1)),
            Arc::clone(&self.keepalive_token),
        )))
    }

    /// Returns the raw `(wl_display, wl_surface)` pointers when connected to a live compositor.
    pub fn raw_wayland_handles(&self) -> Option<(*mut c_void, *mut c_void)> {
        match self.adapter.surface_kind() {
            DisplaySurfaceKind::Wayland { display, surface } => Some((display, surface)),
            _ => None,
        }
    }
}

impl WindowHost for WaylandWindow {
    fn surface_kind(&self) -> DisplaySurfaceKind {
        self.adapter.surface_kind()
    }

    fn required_vulkan_instance_extensions(&self) -> &'static [&'static CStr] {
        if self.is_headless() {
            &[]
        } else {
            WAYLAND_VK_INSTANCE_EXTENSIONS
        }
    }

    fn extent(&self) -> WindowExtent {
        #[cfg(target_os = "linux")]
        if let Some(ref client) = self.live {
            return client.lock().extent();
        }
        self.adapter.extent()
    }

    fn poll_events(&mut self, out: &mut Vec<WindowEvent>) {
        let start = out.len();
        #[cfg(target_os = "linux")]
        if let Some(ref client) = self.live {
            client.lock().pump_events(out);
        }
        self.adapter.poll_events(out);
        if out[start..]
            .iter()
            .any(|ev| matches!(ev, WindowEvent::CloseRequested))
        {
            self.close_requested = true;
        }
    }

    fn set_title(&mut self, title: &str) {
        self.adapter.set_title(title);
        #[cfg(target_os = "linux")]
        if let Some(ref client) = self.live {
            client.lock().set_title(title);
        }
    }

    fn configure_hdr(
        &mut self,
        enabled: bool,
        metadata: Option<HdrMetadata>,
    ) -> Result<(), PalError> {
        self.adapter.configure_hdr(enabled, metadata)
    }

    fn set_tearing(&mut self, allow_tearing: bool) -> Result<(), PalError> {
        self.adapter.set_tearing(allow_tearing)
    }

    fn set_relative_pointer(&mut self, locked: bool) -> Result<(), PalError> {
        self.adapter.set_relative_pointer(locked)
    }

    fn set_idle_inhibit(&mut self, inhibit: bool) -> Result<(), PalError> {
        self.adapter.set_idle_inhibit(inhibit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_window_handles_title_events_and_surface_host() {
        let mut win = WaylandWindow::new_headless(1280, 720);
        assert!(win.is_headless());
        assert!(win.raw_wayland_handles().is_none());
        assert!(win.required_vulkan_instance_extensions().is_empty());
        assert_eq!(win.extent(), WindowExtent { width: 1280, height: 720 });
        assert_eq!(win.surface_keepalive_refs(), 1);
        win.set_title("Leonida Test");
        win.push_synthetic_event(WindowEvent::Key {
            scancode: 30,
            pressed: true,
        });
        win.push_synthetic_event(WindowEvent::CloseRequested);
        assert!(win.close_requested());
        let mut events = Vec::new();
        win.poll_events(&mut events);
        assert_eq!(events.len(), 2);
        let host = win.build_present_surface_host().unwrap();
        assert_eq!(win.surface_keepalive_refs(), 2);
        assert!(host.is_headless());
        drop(win);
        // SurfaceHost remains valid even after WaylandWindow drops.
        assert_eq!(host.client_extent(), SurfaceExtent::new(1280, 720));
    }
}

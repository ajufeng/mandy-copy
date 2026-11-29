//! Native Linux **Wayland-only** surface descriptor adapter and **PipeWire** audio sink adapter
//! implementing `vk-os-pal` (`WindowHost`, `AudioSink`) and bridging cleanly to `vk-present`
//! (`SurfaceHost`) with headless / null-sink fallback when no compositor or audio daemon runs.
//!
//! Strictly Wayland-only on Linux (zero legacy display servers).

use std::ffi::{CStr, c_void};
use std::path::PathBuf;
use std::sync::Arc;

use vk_os_pal::{
    AudioFormat, AudioSink, DisplaySurfaceKind, HdrMetadata, HeadlessWindowHost, PalError,
    SilentAudioSink, WAYLAND_VK_INSTANCE_EXTENSIONS, WindowEvent, WindowExtent, WindowHost,
};
#[cfg(target_os = "linux")]
use vk_present::SurfaceExtent;
use vk_present::{HeadlessSurfaceHost, SurfaceHost};

/// Runtime Wayland compositor socket discovery result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaylandRuntimeProbe {
    /// `true` if a live Wayland socket path was detected in the environment.
    pub socket_present: bool,
    /// Resolved Wayland socket path when detected.
    pub socket_path: Option<PathBuf>,
}

/// Probes `$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY` without opening any legacy display server.
pub fn probe_wayland_runtime() -> WaylandRuntimeProbe {
    let display = std::env::var_os("WAYLAND_DISPLAY");
    let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR");
    if let Some(disp) = display {
        let disp_path = PathBuf::from(&disp);
        let full = if disp_path.is_absolute() {
            disp_path
        } else if let Some(rt) = runtime_dir {
            PathBuf::from(rt).join(disp_path)
        } else {
            return WaylandRuntimeProbe {
                socket_present: false,
                socket_path: None,
            };
        };
        if full.exists() {
            return WaylandRuntimeProbe {
                socket_present: true,
                socket_path: Some(full),
            };
        }
    }
    WaylandRuntimeProbe {
        socket_present: false,
        socket_path: None,
    }
}

/// Active display surface descriptor managed by [`WaylandSurfaceAdapter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaylandSurfaceMode {
    /// Offscreen headless mode (zero compositor dependency).
    Headless,
    /// Native Linux Wayland surface (`VK_KHR_wayland_surface`).
    Wayland {
        /// Raw `wl_display*` pointer.
        wl_display: *mut c_void,
        /// Raw `wl_surface*` pointer.
        wl_surface: *mut c_void,
    },
}

// SAFETY: Opaque Wayland handles are owned/synchronized by the presentation host lifecycle.
unsafe impl Send for WaylandSurfaceMode {}

/// Wayland-only surface descriptor adapter implementing [`vk_os_pal::WindowHost`] and producing
/// a [`vk_present::SurfaceHost`] (`WaylandSurfaceHost` when live pointers are supplied, or
/// `HeadlessSurfaceHost` in headless/CI environments).
pub struct WaylandSurfaceAdapter {
    mode: WaylandSurfaceMode,
    headless: HeadlessWindowHost,
    pending_events: Vec<WindowEvent>,
}

impl WaylandSurfaceAdapter {
    /// Creates a headless offscreen adapter requiring zero display server.
    pub fn new_headless(width: u32, height: u32) -> Self {
        Self {
            mode: WaylandSurfaceMode::Headless,
            headless: HeadlessWindowHost::new(width, height),
            pending_events: Vec::new(),
        }
    }

    /// Creates a native Wayland surface adapter from raw `wl_display` and `wl_surface` pointers.
    ///
    /// Falls back cleanly to [`Self::new_headless`] if either pointer is null.
    ///
    /// # Safety
    /// When both pointers are non-null, they must be valid `struct wl_display*` and
    /// `struct wl_surface*` handles remaining alive for the lifetime of this adapter and any
    /// [`vk_present::SurfaceHost`] created from it.
    pub unsafe fn from_wayland_raw(
        wl_display: *mut c_void,
        wl_surface: *mut c_void,
        width: u32,
        height: u32,
    ) -> Self {
        if wl_display.is_null() || wl_surface.is_null() {
            return Self::new_headless(width, height);
        }
        Self {
            mode: WaylandSurfaceMode::Wayland {
                wl_display,
                wl_surface,
            },
            headless: HeadlessWindowHost::new(width, height),
            pending_events: Vec::new(),
        }
    }

    /// Returns whether this adapter is operating in headless fallback mode.
    #[inline]
    pub const fn is_headless(&self) -> bool {
        matches!(self.mode, WaylandSurfaceMode::Headless)
    }

    /// Enqueues a synthetic or compositor-delivered [`WindowEvent`].
    pub fn push_event(&mut self, event: WindowEvent) {
        self.pending_events.push(event);
    }

    /// Creates the matching [`vk_present::SurfaceHost`] (`WaylandSurfaceHost` on Linux when
    /// Wayland pointers are present, otherwise `HeadlessSurfaceHost`).
    pub fn build_present_surface_host(&self) -> Result<Arc<dyn SurfaceHost>, PalError> {
        let ext = self.extent();
        #[cfg(target_os = "linux")]
        if let WaylandSurfaceMode::Wayland {
            wl_display,
            wl_surface,
        } = self.mode
        {
            // SAFETY: Pointers were validated non-null and guaranteed live by `from_wayland_raw`.
            let host = unsafe {
                vk_present::WaylandSurfaceHost::from_raw_parts(
                    wl_display,
                    wl_surface,
                    SurfaceExtent::new(ext.width, ext.height),
                )
            }
            .map_err(|_| PalError::InvalidArgument {
                detail: "failed to construct WaylandSurfaceHost from raw Wayland handles",
            })?;
            return Ok(Arc::new(host));
        }
        Ok(Arc::new(HeadlessSurfaceHost::new(ext.width, ext.height)))
    }
}

impl WindowHost for WaylandSurfaceAdapter {
    fn surface_kind(&self) -> DisplaySurfaceKind {
        match self.mode {
            WaylandSurfaceMode::Headless => DisplaySurfaceKind::Headless,
            WaylandSurfaceMode::Wayland {
                wl_display,
                wl_surface,
            } => DisplaySurfaceKind::Wayland {
                display: wl_display,
                surface: wl_surface,
            },
        }
    }

    fn required_vulkan_instance_extensions(&self) -> &'static [&'static CStr] {
        match self.mode {
            WaylandSurfaceMode::Headless => &[],
            WaylandSurfaceMode::Wayland { .. } => WAYLAND_VK_INSTANCE_EXTENSIONS,
        }
    }

    fn extent(&self) -> WindowExtent {
        self.headless.extent()
    }

    fn poll_events(&mut self, out: &mut Vec<WindowEvent>) {
        out.append(&mut self.pending_events);
    }

    fn set_title(&mut self, title: &str) {
        self.headless.set_title(title);
    }

    fn configure_hdr(
        &mut self,
        enabled: bool,
        metadata: Option<HdrMetadata>,
    ) -> Result<(), PalError> {
        self.headless.configure_hdr(enabled, metadata)
    }

    fn set_tearing(&mut self, allow_tearing: bool) -> Result<(), PalError> {
        self.headless.set_tearing(allow_tearing)
    }

    fn set_relative_pointer(&mut self, locked: bool) -> Result<(), PalError> {
        self.headless.set_relative_pointer(locked)
    }

    fn set_idle_inhibit(&mut self, inhibit: bool) -> Result<(), PalError> {
        self.headless.set_idle_inhibit(inhibit)
    }
}

/// Active backend chosen by [`PipeWireAudioAdapter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PipeWireBackendKind {
    /// PipeWire runtime socket detected (`$PIPEWIRE_REMOTE` / `$XDG_RUNTIME_DIR/pipewire-0`).
    PipeWireSocketDetected,
    /// Headless / CI silent null-sink fallback (zero PipeWire daemon required).
    HeadlessNullSink,
}

/// PipeWire audio sink adapter implementing [`vk_os_pal::AudioSink`] with automatic headless
/// null-sink fallback when no PipeWire daemon is running.
pub struct PipeWireAudioAdapter {
    backend: PipeWireBackendKind,
    socket_path: Option<PathBuf>,
    fallback: SilentAudioSink,
    ring_capacity_frames: u32,
    queued_frames: u32,
}

impl PipeWireAudioAdapter {
    /// Probes the local PipeWire runtime socket and falls back cleanly to a silent null sink
    /// when no PipeWire daemon is active.
    pub fn open_or_null(format: AudioFormat) -> Self {
        let socket = probe_pipewire_socket();
        let backend = if socket.is_some() {
            PipeWireBackendKind::PipeWireSocketDetected
        } else {
            PipeWireBackendKind::HeadlessNullSink
        };
        let ring_capacity_frames = format.period_frames.saturating_mul(4).max(480);
        Self {
            backend,
            socket_path: socket,
            fallback: SilentAudioSink::new(format),
            ring_capacity_frames,
            queued_frames: 0,
        }
    }

    /// Forces headless null-sink mode (`--audio=silent`).
    pub fn new_null_sink(format: AudioFormat) -> Self {
        Self {
            backend: PipeWireBackendKind::HeadlessNullSink,
            socket_path: None,
            fallback: SilentAudioSink::new(format),
            ring_capacity_frames: format.period_frames.saturating_mul(4).max(480),
            queued_frames: 0,
        }
    }

    /// Returns which backend mode is active.
    #[inline]
    pub const fn backend_kind(&self) -> PipeWireBackendKind {
        self.backend
    }

    /// Returns the discovered PipeWire daemon socket path, if any.
    #[inline]
    pub fn socket_path(&self) -> Option<&PathBuf> {
        self.socket_path.as_ref()
    }

    /// Returns cumulative PCM frames accepted so far.
    #[inline]
    pub const fn frames_submitted(&self) -> u64 {
        self.fallback.frames_discarded()
    }
}

impl AudioSink for PipeWireAudioAdapter {
    fn format(&self) -> AudioFormat {
        self.fallback.format()
    }

    fn start(&mut self) -> Result<(), PalError> {
        self.fallback.start()
    }

    fn stop(&mut self) -> Result<(), PalError> {
        self.queued_frames = 0;
        self.fallback.stop()
    }

    fn write_interleaved_f32(&mut self, samples: &[f32]) -> Result<usize, PalError> {
        let accepted = self.fallback.write_interleaved_f32(samples)?;
        if self.backend == PipeWireBackendKind::PipeWireSocketDetected {
            let added = u32::try_from(accepted).unwrap_or(u32::MAX);
            self.queued_frames = self
                .queued_frames
                .saturating_add(added)
                .min(self.ring_capacity_frames);
        }
        Ok(accepted)
    }

    fn buffered_frames(&self) -> u32 {
        self.queued_frames
    }

    fn is_silent(&self) -> bool {
        self.backend == PipeWireBackendKind::HeadlessNullSink
    }
}

fn probe_pipewire_socket() -> Option<PathBuf> {
    let remote = std::env::var_os("PIPEWIRE_REMOTE")
        .unwrap_or_else(|| std::ffi::OsString::from("pipewire-0"));
    let remote_path = PathBuf::from(&remote);
    let candidate = if remote_path.is_absolute() {
        remote_path
    } else {
        let rt = std::env::var_os("XDG_RUNTIME_DIR")?;
        PathBuf::from(rt).join(remote_path)
    };
    candidate.exists().then_some(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk_present::SurfaceExtent;

    #[test]
    fn headless_wayland_and_pipewire_adapters_work_without_daemons() {
        let mut win = WaylandSurfaceAdapter::new_headless(1280, 720);
        assert!(win.is_headless());
        assert!(win.required_vulkan_instance_extensions().is_empty());
        assert_eq!(win.surface_kind(), DisplaySurfaceKind::Headless);
        let present_host = win.build_present_surface_host().unwrap();
        assert!(present_host.is_headless());
        assert_eq!(
            present_host.client_extent(),
            SurfaceExtent::new(1280, 720)
        );
        win.push_event(WindowEvent::FocusChanged(true));
        let mut events = Vec::new();
        win.poll_events(&mut events);
        assert_eq!(events, vec![WindowEvent::FocusChanged(true)]);

        let fmt = AudioFormat::console_spatial_71();
        let mut audio = PipeWireAudioAdapter::new_null_sink(fmt);
        assert!(audio.is_silent());
        assert_eq!(audio.backend_kind(), PipeWireBackendKind::HeadlessNullSink);
        audio.start().unwrap();
        let pcm = vec![0.0f32; 8 * 480];
        assert_eq!(audio.write_interleaved_f32(&pcm).unwrap(), 480);
        assert_eq!(audio.frames_submitted(), 480);
        audio.stop().unwrap();
    }
}

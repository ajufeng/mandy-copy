//! Interactive presentation, input (`GameInput`/`XInput`), and audio wiring for `leonida-vk run`
//! and `leonida-vk self-test`.
//!
//! - On Linux: native Wayland (`WaylandWindow`), `evdev` (`EvdevGamepadManager`), and PipeWire
//!   (`PipeWireAudioSink`) with clean headless/silent fallbacks.
//! - On Windows: native DPI-aware Win32 (`Win32WindowHost` + `vk-present::Win32SurfaceHost`),
//!   dynamic XInput/RawInput (`Win32InputSource`), and shared-mode event-driven WASAPI
//!   (`WasapiAudioSink`) with clean headless/silent fallbacks.

use std::ffi::c_void;
use std::ptr;
#[cfg(any(target_os = "linux", windows))]
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use vk_linux_hle::gameinput_abi::{XINPUT_GAMEPAD_A, XInputState, XInputVibration};
use vk_linux_hle::gameinput_evdev::{
    ABS_X, ABS_Z, BTN_SOUTH, EV_ABS, EV_KEY, EV_SYN, XInputGetState, XInputSetState,
};
use vk_linux_hle::xaudio2::{
    WAVE_FORMAT_PCM, WaveFormatEx, XAUDIO2_DEFAULT_CHANNELS, XAUDIO2_DEFAULT_SAMPLERATE,
    XAudio2Buffer, XAudio2Create,
};
#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(windows, target_arch = "x86_64")
))]
use vk_linux_hle::{FpsTitlePoller, HostMediaConfig, HostMediaRuntime, HostMediaStatsSnapshot};
use vk_linux_hle::{
    ERROR_SUCCESS, EvdevInputEvent, HleHostState, PipeWireSinkMode, S_OK, WaylandWindow,
};
#[cfg(any(target_os = "linux", windows))]
use vk_os_pal::{AudioSink, PalMutex};
#[cfg(windows)]
use vk_os_pal::{
    RawXInputGamepad, WasapiAudioSink, WasapiSinkMode, Win32InputSource, Win32WindowConfig,
    Win32WindowHost, decode_xinput_gamepad, encode_xinput_vibration,
};
use vk_os_pal::{AudioFormat, InputSource, WindowEvent, WindowExtent, WindowHost};
#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), windows))]
use vk_present::SurfaceExtent;
#[cfg(any(target_os = "linux", windows))]
use vk_present::SurfaceHost;

/// Default interactive surface width in physical pixels.
pub const DEFAULT_WINDOW_WIDTH: u32 = 1280;
/// Default interactive surface height in physical pixels.
pub const DEFAULT_WINDOW_HEIGHT: u32 = 720;
/// Default interactive window title.
pub const DEFAULT_WINDOW_TITLE: &str = "Leonida";

/// Interactive presentation, input, and audio options resolved from `leonida-vk run` flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InteractiveConfig {
    /// Opt-in interactive Wayland presentation window (`--window`).
    pub window: bool,
    /// Force headless offscreen presentation (`--headless`).
    pub headless: bool,
    /// Surface width in physical pixels.
    pub width: u32,
    /// Surface height in physical pixels.
    pub height: u32,
    /// Window title string.
    pub title: String,
    /// Force silent SPSC audio ring fallback (`--no-audio`).
    pub no_audio: bool,
}

impl Default for InteractiveConfig {
    fn default() -> Self {
        Self {
            window: false,
            headless: true,
            width: DEFAULT_WINDOW_WIDTH,
            height: DEFAULT_WINDOW_HEIGHT,
            title: DEFAULT_WINDOW_TITLE.to_owned(),
            no_audio: false,
        }
    }
}

/// Active presentation, audio, and input backend labels reported in `RunReport`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InteractiveBackends {
    /// Active presentation mode: `"wayland"`, `"win32"`, or `"headless"`.
    pub presentation_mode: String,
    /// Active audio backend: `"pipewire"`, `"wasapi"`, or `"silent"`.
    pub audio_backend: String,
    /// Active input backend: `"evdev"`, `"xinput"`, or `"synthetic"`.
    pub input_backend: String,
}

#[cfg(windows)]
fn build_win32_present_surface_host(
    window: &Win32WindowHost,
) -> Result<Arc<dyn SurfaceHost>, String> {
    if let Some(keepalive) = window.keepalive() {
        let ext = keepalive.extent();
        let initial_extent = SurfaceExtent::new(ext.width.max(1), ext.height.max(1));
        // SAFETY: `keepalive` guarantees `hinstance` and `hwnd` remain valid until the last
        // `Arc<Win32WindowKeepalive>` drops, and `KeepAliveSurfaceHost` holds `keepalive` strictly
        // after `inner` in field drop order.
        let inner = Arc::new(
            unsafe {
                vk_present::Win32SurfaceHost::from_raw_parts(
                    keepalive.hinstance(),
                    keepalive.hwnd(),
                    initial_extent,
                )
            }
            .map_err(|e| format!("failed to construct Win32SurfaceHost: {e}"))?,
        );
        let resize_weak = Arc::downgrade(&inner);
        let focus_weak = Arc::downgrade(&inner);
        window.set_surface_callbacks(
            Some(Arc::new(move |new_ext| {
                if let Some(host) = resize_weak.upgrade() {
                    host.notify_resize(SurfaceExtent::new(new_ext.width, new_ext.height));
                }
            })),
            Some(Arc::new(move |focused| {
                if let Some(host) = focus_weak.upgrade() {
                    host.notify_focus(focused);
                }
            })),
        );
        Ok(Arc::new(vk_linux_hle::KeepAliveSurfaceHost::new(
            inner, keepalive,
        )))
    } else {
        let ext = window.extent();
        Ok(Arc::new(vk_present::HeadlessSurfaceHost::new(
            ext.width.max(1),
            ext.height.max(1),
        )))
    }
}

/// Interactive presentation, input, and audio session owner (Wayland/evdev/PipeWire on Linux;
/// Win32/XInput/WASAPI on Windows).
pub struct InteractiveSession {
    // Field order enforces strict zero-UAF teardown:
    // 1. `media_runtime` stops & joins background pump + XAudio2 threads first.
    // 2. `surface_host` drops strictly BEFORE `window` so native surface handles stay valid.
    #[cfg(any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(windows, target_arch = "x86_64")
    ))]
    media_runtime: Option<HostMediaRuntime>,
    #[cfg(any(target_os = "linux", windows))]
    surface_host: Option<Arc<dyn SurfaceHost>>,
    #[cfg(target_os = "linux")]
    window: Arc<PalMutex<WaylandWindow>>,
    #[cfg(windows)]
    window: Arc<PalMutex<Win32WindowHost>>,
    #[cfg(any(target_os = "linux", windows))]
    initial_events: Vec<WindowEvent>,
    #[cfg(any(target_os = "linux", windows))]
    no_audio: bool,
    #[cfg(any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(windows, target_arch = "x86_64")
    ))]
    base_title: String,
    #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), windows))]
    surface_extent: SurfaceExtent,
    presentation_mode: &'static str,
}

impl InteractiveSession {
    /// Opens the Wayland presentation host (falling back cleanly to headless when `--headless`,
    /// when `--window` was not requested, or when no Wayland compositor is reachable).
    #[cfg(target_os = "linux")]
    pub fn open(cfg: &InteractiveConfig) -> Result<Self, String> {
        use vk_linux_hle::WaylandWindowConfig;

        let width = cfg.width.max(1);
        let height = cfg.height.max(1);
        let wl_cfg = WaylandWindowConfig {
            title: cfg.title.clone(),
            app_id: "leonida-vk".to_owned(),
            width,
            height,
            headless: cfg.headless || !cfg.window,
        };
        let mut window = WaylandWindow::open(wl_cfg);
        let surface_host = window
            .build_present_surface_host()
            .map_err(|e| format!("failed to construct presentation SurfaceHost: {e}"))?;
        let presentation_mode = if window.is_headless() || surface_host.is_headless() {
            "headless"
        } else {
            "wayland"
        };
        #[cfg(target_arch = "x86_64")]
        let surface_extent = surface_host.client_extent();

        let mut initial_events = Vec::new();
        window.poll_events(&mut initial_events);

        Ok(Self {
            #[cfg(target_arch = "x86_64")]
            media_runtime: None,
            surface_host: Some(surface_host),
            window: Arc::new(PalMutex::new(window)),
            initial_events,
            no_audio: cfg.no_audio,
            #[cfg(target_arch = "x86_64")]
            base_title: cfg.title.clone(),
            #[cfg(target_arch = "x86_64")]
            surface_extent: SurfaceExtent::new(
                surface_extent.width.max(1),
                surface_extent.height.max(1),
            ),
            presentation_mode,
        })
    }

    /// Opens the Win32 presentation host on Windows (falling back cleanly to headless when
    /// `--headless`, when `--window` was not requested, or when no desktop session is available).
    #[cfg(windows)]
    pub fn open(cfg: &InteractiveConfig) -> Result<Self, String> {
        let width = cfg.width.max(1);
        let height = cfg.height.max(1);
        let win_cfg = Win32WindowConfig {
            title: cfg.title.clone(),
            width,
            height,
            headless: cfg.headless || !cfg.window,
        };
        let mut window = Win32WindowHost::open(win_cfg);
        let surface_host = build_win32_present_surface_host(&window)?;
        let presentation_mode = if window.is_headless() || surface_host.is_headless() {
            "headless"
        } else {
            "win32"
        };
        let surface_extent = surface_host.client_extent();
        let mut initial_events = Vec::new();
        window.poll_events(&mut initial_events);

        Ok(Self {
            #[cfg(target_arch = "x86_64")]
            media_runtime: None,
            surface_host: Some(surface_host),
            window: Arc::new(PalMutex::new(window)),
            initial_events,
            no_audio: cfg.no_audio,
            #[cfg(target_arch = "x86_64")]
            base_title: cfg.title.clone(),
            surface_extent: SurfaceExtent::new(
                surface_extent.width.max(1),
                surface_extent.height.max(1),
            ),
            presentation_mode,
        })
    }

    /// Portable fallback stub for targets that are neither Linux nor Windows.
    #[cfg(not(any(target_os = "linux", windows)))]
    pub fn open(_cfg: &InteractiveConfig) -> Result<Self, String> {
        Ok(Self {
            presentation_mode: "headless",
        })
    }

    /// Returns `true` if this session is running in headless offscreen presentation mode.
    #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), windows))]
    #[inline]
    pub fn is_headless(&self) -> bool {
        self.presentation_mode == "headless"
    }

    /// Returns the active presentation surface extent in physical pixels.
    #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), windows))]
    #[inline]
    pub fn surface_extent(&self) -> SurfaceExtent {
        self.surface_extent
    }

    /// Transfers the live presentation [`SurfaceHost`] to [`vk_hle_bridge::VulkanRuntimeHost`]
    /// so `PresentWorker` targets the active surface instead of dropping it.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn take_surface_host(&mut self) -> Result<Arc<dyn SurfaceHost>, String> {
        if let Some(host) = self.surface_host.take() {
            return Ok(host);
        }
        self.window
            .lock()
            .build_present_surface_host()
            .map_err(|e| format!("failed to construct presentation SurfaceHost: {e}"))
    }

    /// Transfers the live Win32 or headless [`SurfaceHost`] for Vulkan presentation on Windows.
    #[cfg(windows)]
    pub fn take_surface_host(&mut self) -> Result<Arc<dyn SurfaceHost>, String> {
        if let Some(host) = self.surface_host.take() {
            return Ok(host);
        }
        let guard = self.window.lock();
        build_win32_present_surface_host(&guard)
    }

    /// Probes standalone audio (`PipeWireAudioSink` / `SilentAudioSink`) and `evdev` input backends
    /// for validate-only runs (when `--execute` is not active), tearing down cleanly before return.
    #[cfg(target_os = "linux")]
    pub fn probe_standalone(&mut self) -> InteractiveBackends {
        use vk_linux_hle::{EvdevGamepadManager, PipeWireAudioSink};

        let mut sink = PipeWireAudioSink::open(AudioFormat::stereo_48khz(), !self.no_audio);
        let audio_backend = match sink.mode() {
            PipeWireSinkMode::LivePipeWire => "pipewire",
            PipeWireSinkMode::LiveWasapi => "wasapi",
            PipeWireSinkMode::SilentRingFallback => "silent",
        };
        let _ = sink.stop();
        drop(sink);

        let mut mgr = EvdevGamepadManager::new();
        let hw_count = mgr.scan_linux_evdev();
        for ev in self.initial_events.drain(..) {
            mgr.apply_window_event(&ev);
        }
        mgr.poll();
        let input_backend = if hw_count > 0 { "evdev" } else { "synthetic" };
        drop(mgr);

        InteractiveBackends {
            presentation_mode: self.presentation_mode.to_owned(),
            audio_backend: audio_backend.to_owned(),
            input_backend: input_backend.to_owned(),
        }
    }

    /// Probes standalone WASAPI (`WasapiAudioSink` / `SilentAudioSink`) and XInput/RawInput
    /// (`Win32InputSource`) backends on Windows, tearing down cleanly before return.
    #[cfg(windows)]
    pub fn probe_standalone(&mut self) -> InteractiveBackends {
        let mut sink = WasapiAudioSink::open(AudioFormat::stereo_48khz(), !self.no_audio);
        let audio_backend = match sink.mode() {
            WasapiSinkMode::LiveWasapi => "wasapi",
            WasapiSinkMode::SilentRingFallback => "silent",
        };
        let _ = sink.stop();
        drop(sink);

        let mut input = Win32InputSource::new();
        for ev in self.initial_events.drain(..) {
            input.apply_window_event(&ev);
        }
        input.poll();
        let input_backend = if input.gamepad_count() > 0 {
            "xinput"
        } else {
            "synthetic"
        };
        drop(input);

        InteractiveBackends {
            presentation_mode: self.presentation_mode.to_owned(),
            audio_backend: audio_backend.to_owned(),
            input_backend: input_backend.to_owned(),
        }
    }

    /// Portable standalone backend probe stub for targets that are neither Linux nor Windows.
    #[cfg(not(any(target_os = "linux", windows)))]
    pub fn probe_standalone(&mut self) -> InteractiveBackends {
        InteractiveBackends {
            presentation_mode: self.presentation_mode.to_owned(),
            audio_backend: "silent".to_owned(),
            input_backend: "synthetic".to_owned(),
        }
    }

    /// Attaches Linux `EvdevGamepadManager` (`GameInput`/`XInput`), Wayland window events, and
    /// `PipeWireAudioSink` (or `SilentAudioSink` when `--no-audio` or PipeWire unavailable) onto
    /// `host_state` for native PE execution.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn attach_to_hle_host(&mut self, host_state: &HleHostState) -> InteractiveBackends {
        host_state.configure_audio_sink(AudioFormat::stereo_48khz(), !self.no_audio);
        let audio_backend = match host_state.audio_sink().lock().mode() {
            PipeWireSinkMode::LivePipeWire => "pipewire",
            PipeWireSinkMode::LiveWasapi => "wasapi",
            PipeWireSinkMode::SilentRingFallback => "silent",
        };

        let hw_count = {
            let mut mgr = host_state.input_manager().lock();
            let attached = mgr.scan_linux_evdev();
            for ev in self.initial_events.drain(..) {
                mgr.apply_window_event(&ev);
            }
            mgr.poll();
            attached
        };
        let input_backend = if hw_count > 0 { "evdev" } else { "synthetic" };

        InteractiveBackends {
            presentation_mode: self.presentation_mode.to_owned(),
            audio_backend: audio_backend.to_owned(),
            input_backend: input_backend.to_owned(),
        }
    }

    /// Starts Wave 6C's live [`HostMediaRuntime`] background threads (Wayland event pump +
    /// `evdev` gamepad polling + continuous 48 kHz `XAudio2` -> PipeWire mixing) while guest code
    /// executes, with optional live FPS window-title updates.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn start_media_runtime_with_fps(
        &mut self,
        host_state: &Arc<HleHostState>,
        fps_poller: Option<FpsTitlePoller>,
    ) {
        let _ = self.stop_media_runtime();
        let runtime = HostMediaRuntime::start_with_fps_title(
            host_state,
            Some(Arc::clone(&self.window)),
            HostMediaConfig::default(),
            self.base_title.clone(),
            fps_poller,
        );
        self.media_runtime = Some(runtime);
    }

    /// Stops and joins the live [`HostMediaRuntime`] background threads immediately, returning
    /// their activity counters (idempotent).
    #[cfg(any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(windows, target_arch = "x86_64")
    ))]
    pub fn stop_media_runtime(&mut self) -> HostMediaStatsSnapshot {
        if let Some(mut runtime) = self.media_runtime.take() {
            runtime.stop();
            runtime.stats()
        } else {
            HostMediaStatsSnapshot::default()
        }
    }

    /// Attaches Windows `WasapiAudioSink` (or silent ring fallback when `--no-audio` or no audio
    /// endpoint is reachable) and `Win32InputSource` (XInput + RawInput window events) onto
    /// `host_state` for native Windows/Wine PE execution.
    #[cfg(all(windows, target_arch = "x86_64"))]
    pub fn attach_to_hle_host(&mut self, host_state: &HleHostState) -> InteractiveBackends {
        host_state.configure_audio_sink(AudioFormat::stereo_48khz(), !self.no_audio);
        let audio_backend = match host_state.audio_sink().lock().mode() {
            PipeWireSinkMode::LiveWasapi => "wasapi",
            PipeWireSinkMode::LivePipeWire => "pipewire",
            PipeWireSinkMode::SilentRingFallback => "silent",
        };

        let mut win32_input = Win32InputSource::new();
        for ev in &self.initial_events {
            win32_input.apply_window_event(ev);
        }
        win32_input.poll();
        let hw_count = win32_input.gamepad_count();
        {
            let mut mgr = host_state.input_manager().lock();
            for ev in self.initial_events.drain(..) {
                mgr.apply_window_event(&ev);
            }
            for slot in 0..vk_os_pal::MAX_XINPUT_CONTROLLERS {
                mgr.sync_external_gamepad_slot(
                    slot,
                    win32_input.gamepad_state(slot),
                    "XInput Controller",
                );
            }
            mgr.poll();
        }
        let input_backend = if hw_count > 0 { "xinput" } else { "synthetic" };

        InteractiveBackends {
            presentation_mode: self.presentation_mode.to_owned(),
            audio_backend: audio_backend.to_owned(),
            input_backend: input_backend.to_owned(),
        }
    }

    /// Starts live [`HostMediaRuntime`] background threads on Windows (Win32 message/FPS pump +
    /// XInput polling + 48 kHz `XAudio2` -> `WasapiAudioSink` mixer).
    #[cfg(all(windows, target_arch = "x86_64"))]
    pub fn start_media_runtime_with_fps(
        &mut self,
        host_state: &Arc<HleHostState>,
        fps_poller: Option<FpsTitlePoller>,
    ) {
        let _ = self.stop_media_runtime();
        let runtime = HostMediaRuntime::start_with_win32_fps_title(
            host_state,
            Some(Arc::clone(&self.window)),
            HostMediaConfig::default(),
            self.base_title.clone(),
            fps_poller,
        );
        self.media_runtime = Some(runtime);
    }

    /// Stops any live [`HostMediaRuntime`], pumps trailing post-execution Win32 window events into
    /// `host_state`'s input manager, mixes remaining `IXAudio2` frames, and stops WASAPI cleanly.
    #[cfg(all(windows, target_arch = "x86_64"))]
    pub fn pump_and_stop(&mut self, host_state: &HleHostState) {
        let _ = self.stop_media_runtime();
        let mut events = Vec::new();
        self.window.lock().poll_events(&mut events);
        {
            let mut mgr = host_state.input_manager().lock();
            for ev in &events {
                mgr.apply_window_event(ev);
            }
            mgr.poll();
        }
        let _ = host_state.mix_xaudio2_frames(256);
        let _ = host_state.audio_sink().lock().stop();
    }

    /// Stops any live [`HostMediaRuntime`], pumps trailing post-execution Wayland window events
    /// into `host_state`'s input manager, mixes any remaining `IXAudio2` frames into the SPSC
    /// audio ring, and stops the audio sink cleanly.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn pump_and_stop(&mut self, host_state: &HleHostState) {
        let _ = self.stop_media_runtime();
        let mut events = Vec::new();
        self.window.lock().poll_events(&mut events);
        {
            let mut mgr = host_state.input_manager().lock();
            for ev in &events {
                mgr.apply_window_event(ev);
            }
            mgr.poll();
        }
        let _ = host_state.mix_xaudio2_frames(256);
        let _ = host_state.audio_sink().lock().stop();
    }
}

/// Structured summary of Wave 5A interactive subsystem self-tests (Wayland headless fallback,
/// `evdev` synthetic input -> `XInput`, and `XAudio2` SPSC audio ring software mixing).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Wave5SelfTestReport {
    /// `true` iff `WaylandWindow::new_headless`, `SurfaceHost`, and synthetic window event bridge passed.
    pub wayland_headless_fallback_ok: bool,
    /// `true` iff `EvdevGamepadManager` synthetic events -> `XInputGetState`/`XInputSetState` passed.
    pub evdev_synthetic_input_ok: bool,
    /// `true` iff `XAudio2Create` -> mastering/source voice -> SPSC ring mix & drain passed.
    pub xaudio2_ring_mix_ok: bool,
    /// Number of stereo `f32` frames mixed and verified from the lock-free SPSC ring.
    pub mixed_frames: usize,
    /// Diagnostic messages for any failed Wave 5A check (empty on pass).
    pub details: Vec<String>,
}

impl Wave5SelfTestReport {
    /// Returns `true` iff all Wave 5A self-test checks passed.
    #[inline]
    pub const fn all_passed(&self) -> bool {
        self.wayland_headless_fallback_ok
            && self.evdev_synthetic_input_ok
            && self.xaudio2_ring_mix_ok
    }
}

/// Executes deterministic headless Wave 5A end-to-end checks for `leonida-vk self-test`.
pub fn run_wave5_self_test() -> Wave5SelfTestReport {
    let mut details = Vec::new();
    let host = HleHostState::new();
    let _guard = host.activate();

    let wayland_headless_fallback_ok = verify_wayland_headless_fallback(&host, &mut details);
    #[cfg(windows)]
    let wayland_headless_fallback_ok =
        wayland_headless_fallback_ok && verify_windows_host_self_test(&mut details);
    let evdev_synthetic_input_ok = verify_evdev_synthetic_input(&host, &mut details);
    let (xaudio2_ring_mix_ok, mixed_frames) = verify_xaudio2_spsc_ring_mix(&host, &mut details);

    Wave5SelfTestReport {
        wayland_headless_fallback_ok,
        evdev_synthetic_input_ok,
        xaudio2_ring_mix_ok,
        mixed_frames,
        details,
    }
}

fn verify_wayland_headless_fallback(host: &HleHostState, details: &mut Vec<String>) -> bool {
    let mut win = WaylandWindow::new_headless(320, 240);
    if !win.is_headless() || win.raw_wayland_handles().is_some() {
        details.push("WaylandWindow::new_headless did not stay in headless mode".to_owned());
        return false;
    }
    if win.extent() != (WindowExtent { width: 320, height: 240 }) {
        details.push("WaylandWindow headless extent mismatch".to_owned());
        return false;
    }
    let surface_host = match win.build_present_surface_host() {
        Ok(s) => s,
        Err(e) => {
            details.push(format!("WaylandWindow::build_present_surface_host failed: {e}"));
            return false;
        }
    };
    if !surface_host.is_headless()
        || surface_host.client_extent().width != 320
        || surface_host.client_extent().height != 240
    {
        details.push("Wayland headless SurfaceHost extent or mode mismatch".to_owned());
        return false;
    }
    drop(surface_host);

    win.push_synthetic_event(WindowEvent::Key {
        scancode: 17,
        pressed: true,
    });
    win.push_synthetic_event(WindowEvent::PointerMotion { dx: 6.0, dy: -3.0 });
    win.push_synthetic_event(WindowEvent::CloseRequested);

    let mut events = Vec::new();
    win.poll_events(&mut events);
    if !win.close_requested() || events.len() != 3 {
        details.push(format!(
            "Wayland headless event pump mismatch (close={}, len={})",
            win.close_requested(),
            events.len()
        ));
        return false;
    }

    let mut mgr = host.input_manager().lock();
    for ev in &events {
        mgr.apply_window_event(ev);
    }
    let key_ok = mgr.pressed_keys().iter().any(|k| k.scan_code == 17);
    let delta = mgr.take_mouse_delta();
    let delta_ok = (delta.0 - 6.0).abs() < 1e-3 && (delta.1 + 3.0).abs() < 1e-3;
    if !key_ok || !delta_ok {
        details.push(format!(
            "Wayland->input bridge mismatch (key_ok={key_ok}, delta={delta:?})"
        ));
        return false;
    }
    true
}

fn verify_evdev_synthetic_input(host: &HleHostState, details: &mut Vec<String>) -> bool {
    {
        let mut mgr = host.input_manager().lock();
        if let Err(e) = mgr.attach_synthetic_gamepad(0, "Leonida SelfTest Pad") {
            details.push(format!("attach_synthetic_gamepad failed: {e}"));
            return false;
        }
        let seq = [
            EvdevInputEvent {
                ev_type: EV_KEY,
                code: BTN_SOUTH,
                value: 1,
            },
            EvdevInputEvent {
                ev_type: EV_ABS,
                code: ABS_X,
                value: 32_767,
            },
            EvdevInputEvent {
                ev_type: EV_ABS,
                code: ABS_Z,
                value: 255,
            },
            EvdevInputEvent {
                ev_type: EV_SYN,
                code: 0,
                value: 0,
            },
        ];
        for ev in seq {
            if let Err(e) = mgr.push_synthetic_event(0, ev) {
                details.push(format!("push_synthetic_event failed: {e}"));
                return false;
            }
        }
    }

    let mut state = XInputState::default();
    // SAFETY: `state` is a valid aligned stack `XInputState` passed to the active HLE shim.
    let rc_get = unsafe { XInputGetState(0, &mut state) };
    if rc_get != ERROR_SUCCESS {
        details.push(format!("XInputGetState returned {rc_get}, expected ERROR_SUCCESS"));
        return false;
    }
    if (state.gamepad.w_buttons & XINPUT_GAMEPAD_A) == 0
        || state.gamepad.b_left_trigger != 255
        || state.gamepad.s_thumb_lx != 32_767
    {
        details.push(format!(
            "XInputGetState state mismatch: buttons={:#x} lt={} lx={}",
            state.gamepad.w_buttons, state.gamepad.b_left_trigger, state.gamepad.s_thumb_lx
        ));
        return false;
    }

    let vib = XInputVibration {
        w_left_motor_speed: 32_768,
        w_right_motor_speed: 65_535,
    };
    // SAFETY: `vib` is a valid aligned stack `XInputVibration` passed to the active HLE shim.
    let rc_set = unsafe { XInputSetState(0, &vib) };
    if rc_set != ERROR_SUCCESS {
        details.push(format!("XInputSetState returned {rc_set}, expected ERROR_SUCCESS"));
        return false;
    }
    let rumble_ok = host
        .input_manager()
        .lock()
        .last_rumble(0)
        .is_some_and(|(low, high, _, _)| (low - 0.5).abs() < 0.02 && (high - 1.0).abs() < 0.02);
    if !rumble_ok {
        details.push("XInputSetState rumble feedback did not propagate to EvdevGamepadManager".to_owned());
        return false;
    }
    true
}

/// RAII guard releasing an `IXAudio2` COM pointer via vtable slot 2 (`IUnknown::Release`).
struct Xa2ReleaseGuard(*mut c_void);
impl Drop for Xa2ReleaseGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was created by `XAudio2Create` with standard `IUnknown` vtable.
            unsafe {
                let vtbl = *(self.0 as *const *const usize);
                let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*vtbl.add(2));
                let _ = release(self.0);
            }
        }
    }
}

/// RAII guard destroying an `IXAudio2MasteringVoice` or `IXAudio2SourceVoice` via slot 18 (`DestroyVoice`).
struct VoiceDestroyGuard(*mut c_void);
impl Drop for VoiceDestroyGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was created by `CreateMasteringVoice`/`CreateSourceVoice` (slot 18 = `DestroyVoice`).
            unsafe {
                let vtbl = *(self.0 as *const *const usize);
                let destroy: unsafe extern "win64" fn(*mut c_void) =
                    std::mem::transmute(*vtbl.add(18));
                destroy(self.0);
            }
        }
    }
}

fn verify_xaudio2_spsc_ring_mix(host: &HleHostState, details: &mut Vec<String>) -> (bool, usize) {
    host.configure_audio_sink(AudioFormat::stereo_48khz(), false);
    if host.audio_sink().lock().mode() != PipeWireSinkMode::SilentRingFallback {
        details.push("XAudio2 self-test sink did not enter SilentRingFallback".to_owned());
        return (false, 0);
    }

    let mut xa2_ptr: *mut c_void = ptr::null_mut();
    // SAFETY: `xa2_ptr` is a valid writable output pointer with an active `HleHostState`.
    let hr_create = unsafe { XAudio2Create(&mut xa2_ptr, 0, 0) };
    if hr_create != S_OK || xa2_ptr.is_null() {
        details.push(format!("XAudio2Create failed with HRESULT {hr_create:#x}"));
        return (false, 0);
    }
    let _xa2_guard = Xa2ReleaseGuard(xa2_ptr);

    // SAFETY: `xa2_ptr` is a live `IXAudio2` COM object returned by `XAudio2Create`.
    let (create_sv, create_mv) = unsafe {
        let vtbl = *(xa2_ptr as *const *const usize);
        let create_sv: unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut c_void,
            *const WaveFormatEx,
            u32,
            f32,
            *mut c_void,
            *const c_void,
            *const c_void,
        ) -> i32 = std::mem::transmute(*vtbl.add(5));
        let create_mv: unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut c_void,
            u32,
            u32,
            u32,
            *const u16,
            *const c_void,
            u32,
        ) -> i32 = std::mem::transmute(*vtbl.add(7));
        (create_sv, create_mv)
    };

    let mut mv_ptr: *mut c_void = ptr::null_mut();
    // SAFETY: Valid `IXAudio2::CreateMasteringVoice` call with default stereo 48 kHz format.
    let hr_mv = unsafe {
        create_mv(
            xa2_ptr,
            &mut mv_ptr,
            XAUDIO2_DEFAULT_CHANNELS,
            XAUDIO2_DEFAULT_SAMPLERATE,
            0,
            ptr::null(),
            ptr::null(),
            0,
        )
    };
    if hr_mv != S_OK || mv_ptr.is_null() {
        details.push(format!("CreateMasteringVoice failed with HRESULT {hr_mv:#x}"));
        return (false, 0);
    }
    let _mv_guard = VoiceDestroyGuard(mv_ptr);

    let fmt = WaveFormatEx {
        w_format_tag: WAVE_FORMAT_PCM,
        n_channels: 2,
        n_samples_per_sec: 48_000,
        n_avg_bytes_per_sec: 48_000 * 4,
        n_block_align: 4,
        w_bits_per_sample: 16,
        cb_size: 0,
    };
    let mut sv_ptr: *mut c_void = ptr::null_mut();
    // SAFETY: `fmt` is a valid `WaveFormatEx` and `sv_ptr` is a writable output pointer.
    let hr_sv = unsafe {
        create_sv(
            xa2_ptr,
            &mut sv_ptr,
            &fmt,
            0,
            2.0,
            ptr::null_mut(),
            ptr::null(),
            ptr::null(),
        )
    };
    if hr_sv != S_OK || sv_ptr.is_null() {
        details.push(format!("CreateSourceVoice failed with HRESULT {hr_sv:#x}"));
        return (false, 0);
    }
    let _sv_guard = VoiceDestroyGuard(sv_ptr);

    let mut pcm_bytes = Vec::with_capacity(64 * 4);
    for _ in 0..64 {
        pcm_bytes.extend_from_slice(&16_384i16.to_le_bytes()); // +0.5 L
        pcm_bytes.extend_from_slice(&(-16_384i16).to_le_bytes()); // -0.5 R
    }
    let buf = XAudio2Buffer {
        audio_bytes: pcm_bytes.len() as u32,
        p_audio_data: pcm_bytes.as_ptr(),
        ..XAudio2Buffer::default()
    };

    // SAFETY: `sv_ptr` is a live `IXAudio2SourceVoice` (slot 19 = `Start`, slot 21 = `SubmitSourceBuffer`).
    let (hr_sub, hr_start) = unsafe {
        let sv_vtbl = *(sv_ptr as *const *const usize);
        let sv_start: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32 =
            std::mem::transmute(*sv_vtbl.add(19));
        let sv_submit: unsafe extern "win64" fn(
            *mut c_void,
            *const XAudio2Buffer,
            *const c_void,
        ) -> i32 = std::mem::transmute(*sv_vtbl.add(21));
        (sv_submit(sv_ptr, &buf, ptr::null()), sv_start(sv_ptr, 0, 0))
    };
    if hr_sub != S_OK || hr_start != S_OK {
        details.push(format!(
            "SourceVoice submit/start failed (submit={hr_sub:#x}, start={hr_start:#x})"
        ));
        return (false, 0);
    }

    let mixed_frames = host.mix_xaudio2_frames(64);
    let mut drained = vec![0.0f32; 128];
    let (popped, silent_frames) = {
        let sink = host.audio_sink().lock();
        (sink.drain_ring(&mut drained), sink.silent_frames_accepted())
    };
    if mixed_frames != 64 || popped != 128 || silent_frames < 64 {
        details.push(format!(
            "XAudio2 ring mix count mismatch (mixed={mixed_frames}, popped={popped}, silent={silent_frames})"
        ));
        return (false, mixed_frames);
    }
    for f in 0..64 {
        let l = drained[f * 2];
        let r = drained[f * 2 + 1];
        if (l - 0.5).abs() > 1e-3 || (r + 0.5).abs() > 1e-3 {
            details.push(format!(
                "XAudio2 mixed PCM mismatch at frame {f}: got ({l}, {r}), expected (0.5, -0.5)"
            ));
            return (false, mixed_frames);
        }
    }
    (true, mixed_frames)
}

#[cfg(windows)]
fn verify_windows_host_self_test(details: &mut Vec<String>) -> bool {
    // 1. Verify headless `Win32WindowHost` + `InteractiveSession` surface & event bridge.
    let cfg = InteractiveConfig {
        window: false,
        headless: true,
        width: 320,
        height: 240,
        title: "Leonida SelfTest".to_owned(),
        no_audio: true,
    };
    let mut session = match InteractiveSession::open(&cfg) {
        Ok(s) => s,
        Err(e) => {
            details.push(format!("Win32 InteractiveSession::open failed: {e}"));
            return false;
        }
    };
    if !session.is_headless()
        || session.surface_extent().width != 320
        || session.surface_extent().height != 240
    {
        details.push("Win32 InteractiveSession headless state/extent mismatch".to_owned());
        return false;
    }
    let surface_host = match session.take_surface_host() {
        Ok(s) => s,
        Err(e) => {
            details.push(format!("Win32 InteractiveSession::take_surface_host failed: {e}"));
            return false;
        }
    };
    if !surface_host.is_headless() {
        details.push("Win32 headless SurfaceHost reported non-headless".to_owned());
        return false;
    }
    drop(surface_host);
    let backends = session.probe_standalone();
    if backends.presentation_mode != "headless" || backends.audio_backend != "silent" {
        details.push(format!("Win32 headless probe mismatch: {backends:?}"));
        return false;
    }
    drop(session);

    // 2. Verify `Win32WindowHost` synthetic events -> `Win32InputSource` + XInput decode/rumble.
    let mut win = Win32WindowHost::new_headless(320, 240);
    win.push_synthetic_event(WindowEvent::Key {
        scancode: 17,
        pressed: true,
    });
    win.push_synthetic_event(WindowEvent::PointerMotion { dx: 6.0, dy: -3.0 });
    win.push_synthetic_event(WindowEvent::PointerButton {
        button: 0,
        pressed: true,
    });
    win.push_synthetic_event(WindowEvent::MouseWheel { dx: 0.0, dy: 1.0 });
    win.push_synthetic_event(WindowEvent::CloseRequested);
    let mut events = Vec::new();
    win.poll_events(&mut events);
    if !win.close_requested() || events.len() != 5 {
        details.push(format!(
            "Win32WindowHost headless event pump mismatch (close={}, len={})",
            win.close_requested(),
            events.len()
        ));
        return false;
    }

    let mut input = Win32InputSource::new();
    for ev in &events {
        input.apply_window_event(ev);
    }
    input.poll();
    let delta = input.take_mouse_delta();
    if !input.pressed_keys().contains(&17)
        || (input.mouse_state().buttons & 1) == 0
        || (input.mouse_state().wheel_y - 1.0).abs() > 1e-3
        || (delta.0 - 6.0).abs() > 1e-3
        || (delta.1 + 3.0).abs() > 1e-3
    {
        details.push("Win32InputSource window event bridge mismatch".to_owned());
        return false;
    }
    let decoded = decode_xinput_gamepad(
        &RawXInputGamepad {
            w_buttons: 0x1000, // A
            b_left_trigger: 255,
            b_right_trigger: 0,
            s_thumb_lx: 32_767,
            s_thumb_ly: -32_768,
            s_thumb_rx: 0,
            s_thumb_ry: 0,
        },
        42,
    );
    if !decoded.buttons.contains(vk_os_pal::GamepadButtons::A)
        || (decoded.left_trigger - 1.0).abs() > 1e-3
        || (decoded.left_thumbstick_x - 1.0).abs() > 1e-3
        || (decoded.left_thumbstick_y + 1.0).abs() > 1e-3
    {
        details.push("Win32InputSource XInput gamepad decode mismatch".to_owned());
        return false;
    }
    let vib = encode_xinput_vibration(0.5, 1.0);
    if vib.w_left_motor_speed < 32_000 || vib.w_right_motor_speed != 65_535 {
        details.push("Win32InputSource XInput vibration encode mismatch".to_owned());
        return false;
    }
    if input.set_gamepad_rumble(0, 0.5, 1.0, 0.0, 0.0).is_err()
        || input.last_rumble(0).is_none()
    {
        details.push("Win32InputSource set_gamepad_rumble failed".to_owned());
        return false;
    }

    // 3. Verify `WasapiAudioSink` silent fallback ring mix/drain + live probe teardown.
    let mut silent_sink = WasapiAudioSink::new_silent(AudioFormat::stereo_48khz());
    if silent_sink.mode() != WasapiSinkMode::SilentRingFallback || !silent_sink.is_silent() {
        details.push("WasapiAudioSink::new_silent did not enter SilentRingFallback".to_owned());
        return false;
    }
    if silent_sink.start().is_err() {
        details.push("WasapiAudioSink silent start failed".to_owned());
        return false;
    }
    let mut pcm = Vec::with_capacity(64 * 2);
    for _ in 0..64 {
        pcm.push(0.5);
        pcm.push(-0.5);
    }
    let accepted = match silent_sink.write_interleaved_f32(&pcm) {
        Ok(n) => n,
        Err(e) => {
            details.push(format!("WasapiAudioSink write failed: {e}"));
            return false;
        }
    };
    let mut drained = vec![0.0f32; 128];
    let popped = silent_sink.drain_ring(&mut drained);
    let _ = silent_sink.stop();
    if accepted != 64
        || popped != 128
        || silent_sink.silent_frames_accepted() != 64
        || (drained[0] - 0.5).abs() > 1e-4
        || (drained[1] + 0.5).abs() > 1e-4
    {
        details.push(format!(
            "WasapiAudioSink silent ring mismatch (accepted={accepted}, popped={popped})"
        ));
        return false;
    }

    // Best-effort live WASAPI open/start/write/stop/drop (succeeds cleanly whether a live
    // render endpoint is present or falls back to silent in headless Wine/CI).
    let mut live_probe = WasapiAudioSink::open(AudioFormat::stereo_48khz(), true);
    let _ = live_probe.start();
    let _ = live_probe.write_interleaved_f32(&vec![0.0f32; 128]);
    let _ = live_probe.stop();
    drop(live_probe);

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave5_self_test_passes_cleanly_headless() {
        let report = run_wave5_self_test();
        assert!(report.all_passed(), "details: {:?}", report.details);
        assert!(report.wayland_headless_fallback_ok);
        assert!(report.evdev_synthetic_input_ok);
        assert!(report.xaudio2_ring_mix_ok);
        assert_eq!(report.mixed_frames, 64);
    }

    #[test]
    fn interactive_session_headless_no_audio_reports_clean_backends() {
        let cfg = InteractiveConfig {
            window: false,
            headless: true,
            width: 800,
            height: 600,
            title: "Test".to_owned(),
            no_audio: true,
        };
        let mut session = InteractiveSession::open(&cfg).expect("open headless session");
        let backends = session.probe_standalone();
        assert_eq!(backends.presentation_mode, "headless");
        assert_eq!(backends.audio_backend, "silent");
        assert!(
            matches!(
                backends.input_backend.as_str(),
                "evdev" | "xinput" | "synthetic"
            ),
            "unexpected input_backend: {}",
            backends.input_backend
        );
    }
}

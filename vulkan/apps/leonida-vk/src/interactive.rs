//! Wave 5A interactive Linux Wayland presentation, `evdev` input (`GameInput`/`XInput`), and
//! PipeWire / `SilentAudioSink` audio wiring for `leonida-vk run` and `leonida-vk self-test`.
//!
//! Strictly Wayland-only on Linux (zero legacy display servers) with clean portable stubs for
//! non-Linux targets (`x86_64-pc-windows-gnu`).

use std::ffi::c_void;
use std::ptr;
#[cfg(target_os = "linux")]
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
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use vk_linux_hle::{FpsTitlePoller, HostMediaConfig, HostMediaRuntime, HostMediaStatsSnapshot};
use vk_linux_hle::{
    ERROR_SUCCESS, EvdevInputEvent, HleHostState, PipeWireSinkMode, S_OK, WaylandWindow,
};
#[cfg(target_os = "linux")]
use vk_os_pal::{AudioSink, PalMutex};
use vk_os_pal::{AudioFormat, InputSource, WindowEvent, WindowExtent, WindowHost};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use vk_present::SurfaceExtent;
#[cfg(target_os = "linux")]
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
    /// Active presentation mode: `"wayland"` or `"headless"`.
    pub presentation_mode: String,
    /// Active audio backend: `"pipewire"` or `"silent"`.
    pub audio_backend: String,
    /// Active input backend: `"evdev"` or `"synthetic"`.
    pub input_backend: String,
}

/// Linux interactive Wayland + `evdev` + PipeWire session owner (clean stub on non-Linux).
pub struct InteractiveSession {
    // Field order enforces strict zero-UAF teardown:
    // 1. `media_runtime` stops & joins background Wayland/evdev + XAudio2 threads first.
    // 2. `surface_host` drops strictly BEFORE `window` so Wayland handles stay valid.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    media_runtime: Option<HostMediaRuntime>,
    #[cfg(target_os = "linux")]
    surface_host: Option<Arc<dyn SurfaceHost>>,
    #[cfg(target_os = "linux")]
    window: Arc<PalMutex<WaylandWindow>>,
    #[cfg(target_os = "linux")]
    initial_events: Vec<WindowEvent>,
    #[cfg(target_os = "linux")]
    no_audio: bool,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    base_title: String,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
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

    /// Portable non-Linux stub always reporting headless presentation and silent/synthetic backends.
    #[cfg(not(target_os = "linux"))]
    pub fn open(_cfg: &InteractiveConfig) -> Result<Self, String> {
        Ok(Self {
            presentation_mode: "headless",
        })
    }

    /// Returns `true` if this session is running in headless offscreen presentation mode.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[inline]
    pub fn is_headless(&self) -> bool {
        self.presentation_mode == "headless"
    }

    /// Returns the active presentation surface extent in physical pixels.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[inline]
    pub fn surface_extent(&self) -> SurfaceExtent {
        self.surface_extent
    }

    /// Transfers the live presentation [`SurfaceHost`] to [`vk_hle_bridge::VulkanRuntimeHost`]
    /// so `PresentWorker` targets the active Wayland surface instead of dropping it.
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

    /// Probes standalone audio (`PipeWireAudioSink` / `SilentAudioSink`) and `evdev` input backends
    /// for validate-only runs (when `--execute` is not active), tearing down cleanly before return.
    #[cfg(target_os = "linux")]
    pub fn probe_standalone(&mut self) -> InteractiveBackends {
        use vk_linux_hle::{EvdevGamepadManager, PipeWireAudioSink};

        let mut sink = PipeWireAudioSink::open(AudioFormat::stereo_48khz(), !self.no_audio);
        let audio_backend = match sink.mode() {
            PipeWireSinkMode::LivePipeWire => "pipewire",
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

    /// Portable non-Linux standalone backend probe stub.
    #[cfg(not(target_os = "linux"))]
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
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn stop_media_runtime(&mut self) -> HostMediaStatsSnapshot {
        if let Some(mut runtime) = self.media_runtime.take() {
            runtime.stop();
            runtime.stats()
        } else {
            HostMediaStatsSnapshot::default()
        }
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
            backends.input_backend == "evdev" || backends.input_backend == "synthetic",
            "unexpected input_backend: {}",
            backends.input_backend
        );
    }
}

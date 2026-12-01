//! Live RAII background media runtime ([`HostMediaRuntime`]) pumping [`WaylandWindow`] events,
//! `evdev` gamepads ([`crate::EvdevGamepadManager`]), and real-time 48 kHz `XAudio2` software
//! mixing into [`crate::PipeWireAudioSink`] while guest Win64 code runs.
//!
//! Uses a shared `(Mutex<bool>, Condvar)` shutdown signal so [`HostMediaRuntime::stop`] /
//! [`Drop::drop`] wakes and joins both background threads immediately without waiting for any
//! polling timeout, and holds only `Weak<HleHostState>` so live threads never retain a strong
//! cycle blocking `HleHostState::drop`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use vk_linux_loader::GuestThreadContext;
use vk_os_pal::{AudioSink, InputSource, WindowHost};

use crate::host_state::{HleHostState, current_tid_u32};
use crate::wayland_window::WaylandWindow;

/// Lock-free polling callback returning `(generation, FpsSnapshot)` for dynamic window title updates.
pub type FpsTitlePoller =
    Arc<dyn Fn() -> Option<(u64, vk_present::FpsSnapshot)> + Send + Sync>;

/// Configuration for [`HostMediaRuntime`] background threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostMediaConfig {
    /// Stereo frames mixed per `XAudio2` quantum (default `256` frames ≈ 5.33 ms @ 48 kHz).
    pub audio_quantum_frames: usize,
    /// Target interval between audio mixer ticks (default `5 ms`).
    pub audio_tick_interval: Duration,
    /// Target interval between Wayland + `evdev` input pump ticks (default `8 ms` / 125 Hz).
    pub input_poll_interval: Duration,
    /// Spawn the background `XAudio2` mixer thread.
    pub enable_audio_thread: bool,
    /// Spawn the background Wayland + `evdev` input pump thread.
    pub enable_input_thread: bool,
}

impl Default for HostMediaConfig {
    fn default() -> Self {
        Self {
            audio_quantum_frames: 256,
            audio_tick_interval: Duration::from_millis(5),
            input_poll_interval: Duration::from_millis(8),
            enable_audio_thread: true,
            enable_input_thread: true,
        }
    }
}

/// Snapshot of live [`HostMediaRuntime`] background thread activity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostMediaStatsSnapshot {
    pub audio_ticks: u64,
    pub mixed_frames_total: u64,
    pub input_ticks: u64,
    pub window_events_pumped: u64,
}

struct MediaShared {
    stop_lock: Mutex<bool>,
    stop_cv: Condvar,
    audio_ticks: AtomicU64,
    mixed_frames_total: AtomicU64,
    input_ticks: AtomicU64,
    window_events_pumped: AtomicU64,
}

impl MediaShared {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            stop_lock: Mutex::new(false),
            stop_cv: Condvar::new(),
            audio_ticks: AtomicU64::new(0),
            mixed_frames_total: AtomicU64::new(0),
            input_ticks: AtomicU64::new(0),
            window_events_pumped: AtomicU64::new(0),
        })
    }

    fn wait_until_or_stop(&self, deadline: Instant) -> bool {
        let mut stopped = self.stop_lock.lock();
        while !*stopped {
            if Instant::now() >= deadline {
                return false;
            }
            let _ = self.stop_cv.wait_until(&mut stopped, deadline);
        }
        true
    }

    fn wait_interval_or_stop(&self, interval: Duration) -> bool {
        let mut stopped = self.stop_lock.lock();
        if *stopped {
            return true;
        }
        let _ = self.stop_cv.wait_for(&mut stopped, interval);
        *stopped
    }

    fn signal_stop(&self) {
        let mut stopped = self.stop_lock.lock();
        *stopped = true;
        self.stop_cv.notify_all();
    }
}

/// RAII background media runtime driving live `WaylandWindow` + `EvdevGamepadManager` pumping
/// and 48 kHz `XAudio2` -> PipeWire SPSC ring mixing concurrently with guest Win64 execution.
pub struct HostMediaRuntime {
    shared: Arc<MediaShared>,
    audio_thread: Option<JoinHandle<()>>,
    input_thread: Option<JoinHandle<()>>,
}

impl HostMediaRuntime {
    /// Starts background audio mixer and/or Wayland+evdev pump threads attached weakly to `host`.
    pub fn start(
        host: &Arc<HleHostState>,
        window: Option<Arc<Mutex<WaylandWindow>>>,
        config: HostMediaConfig,
    ) -> Self {
        Self::start_with_fps_title(host, window, config, String::new(), None)
    }

    /// Starts background media threads with an optional lock-free FPS poller that updates the
    /// Wayland window title dynamically (`<base_title> — <fps> FPS (<ms> ms)`) on the pump thread.
    pub fn start_with_fps_title(
        host: &Arc<HleHostState>,
        window: Option<Arc<Mutex<WaylandWindow>>>,
        config: HostMediaConfig,
        base_title: String,
        fps_poller: Option<FpsTitlePoller>,
    ) -> Self {
        let shared = MediaShared::new();
        let host_weak = Arc::downgrade(host);

        let audio_thread = if config.enable_audio_thread {
            let s = Arc::clone(&shared);
            let hw = Weak::clone(&host_weak);
            let quantum = config.audio_quantum_frames.max(1);
            let interval = config.audio_tick_interval.max(Duration::from_millis(1));
            thread::Builder::new()
                .name("leonida-xaudio2-mixer".to_string())
                .spawn(move || run_audio_mixer_loop(hw, s, quantum, interval))
                .ok()
        } else {
            None
        };

        let input_thread = if config.enable_input_thread {
            let s = Arc::clone(&shared);
            let hw = host_weak;
            let interval = config.input_poll_interval.max(Duration::from_millis(1));
            thread::Builder::new()
                .name("leonida-media-pump".to_string())
                .spawn(move || {
                    run_input_pump_loop(hw, window, s, interval, base_title, fps_poller)
                })
                .ok()
        } else {
            None
        };

        Self {
            shared,
            audio_thread,
            input_thread,
        }
    }

    /// Starts background audio mixer and Win32 window + XInput pump threads attached weakly to
    /// `host`, updating the Win32 window title dynamically with FPS/frame-time telemetry.
    #[cfg(windows)]
    pub fn start_with_win32_fps_title(
        host: &Arc<HleHostState>,
        window: Option<Arc<Mutex<vk_os_pal::Win32WindowHost>>>,
        config: HostMediaConfig,
        base_title: String,
        fps_poller: Option<FpsTitlePoller>,
    ) -> Self {
        let shared = MediaShared::new();
        let host_weak = Arc::downgrade(host);

        let audio_thread = if config.enable_audio_thread {
            let s = Arc::clone(&shared);
            let hw = Weak::clone(&host_weak);
            let quantum = config.audio_quantum_frames.max(1);
            let interval = config.audio_tick_interval.max(Duration::from_millis(1));
            thread::Builder::new()
                .name("leonida-xaudio2-mixer".to_string())
                .spawn(move || run_audio_mixer_loop(hw, s, quantum, interval))
                .ok()
        } else {
            None
        };

        let input_thread = if config.enable_input_thread {
            let s = Arc::clone(&shared);
            let hw = host_weak;
            let interval = config.input_poll_interval.max(Duration::from_millis(1));
            thread::Builder::new()
                .name("leonida-win32-media-pump".to_string())
                .spawn(move || {
                    run_win32_input_pump_loop(hw, window, s, interval, base_title, fps_poller)
                })
                .ok()
        } else {
            None
        };

        Self {
            shared,
            audio_thread,
            input_thread,
        }
    }

    /// Returns a consistent snapshot of audio/input tick & frame counters.
    pub fn stats(&self) -> HostMediaStatsSnapshot {
        HostMediaStatsSnapshot {
            audio_ticks: self.shared.audio_ticks.load(Ordering::Acquire),
            mixed_frames_total: self.shared.mixed_frames_total.load(Ordering::Acquire),
            input_ticks: self.shared.input_ticks.load(Ordering::Acquire),
            window_events_pumped: self.shared.window_events_pumped.load(Ordering::Acquire),
        }
    }

    /// Stops and joins both background threads immediately (idempotent; also called on `Drop`).
    pub fn stop(&mut self) {
        self.shared.signal_stop();
        if let Some(h) = self.audio_thread.take()
            && h.thread().id() != thread::current().id()
        {
            let _ = h.join();
        }
        if let Some(h) = self.input_thread.take()
            && h.thread().id() != thread::current().id()
        {
            let _ = h.join();
        }
    }
}

impl Drop for HostMediaRuntime {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_audio_mixer_loop(
    host_weak: Weak<HleHostState>,
    shared: Arc<MediaShared>,
    quantum_frames: usize,
    interval: Duration,
) {
    // Activate weak `HleHostState` and install a persistent guest `TEB`/`GS:` on the mixer thread
    // so guest `extern "win64"` `IXAudio2VoiceCallback` handlers can safely call Win32 shims
    // (`SetEvent`, `SubmitSourceBuffer`, etc.) and access `GS:` TEB/TLS without SIGSEGV.
    let _hle_guard = HleHostState::activate_weak(Weak::clone(&host_weak));
    let (image_base, pid, tls_templates) = match host_weak.upgrade() {
        Some(host) => (
            host.modules.lock().main_module_handle() as u64,
            u64::from(std::process::id()),
            host.static_tls_templates.lock().clone(),
        ),
        None => return,
    };
    let tid = u64::from(current_tid_u32());
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let mut guest_ctx =
        GuestThreadContext::new_with_tls_modules(image_base, pid, tid, &tls_templates);
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _guest_ctx =
        GuestThreadContext::new_with_tls_modules(image_base, pid, tid, &tls_templates);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let _gs_guard = vk_os_pal::ScopedGuestGs::enter(guest_ctx.teb_mut()).ok();

    let mut next_tick = Instant::now() + interval;
    loop {
        let Some(host) = host_weak.upgrade() else {
            break;
        };
        let backpressure = {
            let sink = host.audio_sink().lock();
            if sink.mode().is_live() {
                let cap_frames =
                    ((u64::from(sink.format().sample_rate_hz.max(8_000)) * 110) / 1_000) as u32;
                sink.buffered_frames() >= cap_frames
            } else {
                false
            }
        };
        let mixed = if backpressure {
            0
        } else {
            host.mix_xaudio2_frames(quantum_frames)
        };
        shared.audio_ticks.fetch_add(1, Ordering::Release);
        if mixed > 0 {
            shared
                .mixed_frames_total
                .fetch_add(mixed as u64, Ordering::Release);
        }
        drop(host);
        if shared.wait_until_or_stop(next_tick) {
            break;
        }
        let now = Instant::now();
        next_tick = if next_tick + interval < now {
            now + interval
        } else {
            next_tick + interval
        };
    }
}

fn run_input_pump_loop(
    host_weak: Weak<HleHostState>,
    window: Option<Arc<Mutex<WaylandWindow>>>,
    shared: Arc<MediaShared>,
    interval: Duration,
    base_title: String,
    fps_poller: Option<FpsTitlePoller>,
) {
    let mut events = Vec::new();
    let mut title_buf = String::with_capacity(base_title.len() + 32);
    let mut last_fps_gen = 0u64;
    loop {
        let Some(host) = host_weak.upgrade() else {
            break;
        };
        events.clear();
        if let Some(ref win_arc) = window {
            let mut win = win_arc.lock();
            win.poll_events(&mut events);
            if let Some(ref poll_fps) = fps_poller
                && let Some((generation, snap)) = poll_fps()
                && generation != last_fps_gen
            {
                last_fps_gen = generation;
                let prefix = if base_title.is_empty() {
                    "Leonida"
                } else {
                    base_title.as_str()
                };
                vk_present::format_window_title(prefix, snap, &mut title_buf);
                win.set_title(&title_buf);
            }
        }
        let pumped = events.len() as u64;
        {
            let mut mgr = host.input_manager().lock();
            for ev in &events {
                mgr.apply_window_event(ev);
            }
            mgr.poll();
        }
        shared.input_ticks.fetch_add(1, Ordering::Release);
        if pumped > 0 {
            shared
                .window_events_pumped
                .fetch_add(pumped, Ordering::Release);
        }
        drop(host);
        if shared.wait_interval_or_stop(interval) {
            break;
        }
    }
}

#[cfg(windows)]
fn run_win32_input_pump_loop(
    host_weak: Weak<HleHostState>,
    window: Option<Arc<Mutex<vk_os_pal::Win32WindowHost>>>,
    shared: Arc<MediaShared>,
    interval: Duration,
    base_title: String,
    fps_poller: Option<FpsTitlePoller>,
) {
    let mut events = Vec::new();
    let mut title_buf = String::with_capacity(base_title.len() + 32);
    let mut last_fps_gen = 0u64;
    let mut win32_input = vk_os_pal::Win32InputSource::new();
    loop {
        let Some(host) = host_weak.upgrade() else {
            break;
        };
        events.clear();
        if let Some(ref win_arc) = window {
            let mut win = win_arc.lock();
            win.poll_events(&mut events);
            if let Some(ref poll_fps) = fps_poller
                && let Some((generation, snap)) = poll_fps()
                && generation != last_fps_gen
            {
                last_fps_gen = generation;
                let prefix = if base_title.is_empty() {
                    "Leonida"
                } else {
                    base_title.as_str()
                };
                vk_present::format_window_title(prefix, snap, &mut title_buf);
                win.set_title(&title_buf);
            }
        }
        let pumped = events.len() as u64;
        for ev in &events {
            win32_input.apply_window_event(ev);
            match *ev {
                vk_os_pal::WindowEvent::CloseRequested => {
                    for win in host.ext.lock().ntuser_windows.values_mut() {
                        win.closed = true;
                    }
                }
                vk_os_pal::WindowEvent::Resized(ext) if ext.width > 0 && ext.height > 0 => {
                    let (w, h) = (ext.width as i32, ext.height as i32);
                    let mut st = host.ext.lock();
                    st.ntuser_display_extent = Some((w, h));
                    for win in st.ntuser_windows.values_mut() {
                        win.width = w;
                        win.height = h;
                    }
                }
                _ => {}
            }
        }
        win32_input.poll();
        {
            let mut mgr = host.input_manager().lock();
            for ev in &events {
                mgr.apply_window_event(ev);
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
        shared.input_ticks.fetch_add(1, Ordering::Release);
        if pumped > 0 {
            shared
                .window_events_pumped
                .fetch_add(pumped, Ordering::Release);
        }
        drop(host);
        if shared.wait_interval_or_stop(interval) {
            break;
        }
    }
}

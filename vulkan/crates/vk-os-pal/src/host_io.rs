//! Wayland-only Window/Input & PipeWire/WASAPI Audio Host Traits.
//!
//! Strictly platform-agnostic interfaces implemented by the native Linux Wayland/PipeWire host
//! and the Windows Win32/WASAPI host — supporting headless mode with zero display server
//! dependencies and interactive mode with native Wayland explicit sync, tearing control, HDR10,
//! relative pointer lock, idle inhibit, and 7.1 spatial audio.

use std::ffi::{CStr, c_void};

use crate::error::PalError;

/// Vulkan instance extensions required for Wayland presentation on Linux.
pub const WAYLAND_VK_INSTANCE_EXTENSIONS: &[&CStr] =
    &[c"VK_KHR_surface", c"VK_KHR_wayland_surface"];

/// Vulkan instance extensions required for Win32 presentation on Windows.
pub const WIN32_VK_INSTANCE_EXTENSIONS: &[&CStr] = &[c"VK_KHR_surface", c"VK_KHR_win32_surface"];

/// Native display surface handle exposed to `vk-present`.
///
/// On Linux, only native Wayland (`wl_display`, `wl_surface`) and headless modes exist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplaySurfaceKind {
    /// Offscreen headless rendering requiring zero display server.
    Headless,
    /// Native Linux Wayland surface (`VK_KHR_wayland_surface`).
    Wayland {
        /// Raw `wl_display*` pointer.
        display: *mut c_void,
        /// Raw `wl_surface*` pointer.
        surface: *mut c_void,
    },
    /// Native Windows Win32 surface (`VK_KHR_win32_surface`).
    Win32 {
        /// Raw `HINSTANCE` handle.
        hinstance: *mut c_void,
        /// Raw `HWND` handle.
        hwnd: *mut c_void,
    },
}

// SAFETY: Display surface pointers are OS handles synchronized by the owning `WindowHost` /
// Vulkan presentation layer.
unsafe impl Send for DisplaySurfaceKind {}

impl DisplaySurfaceKind {
    /// Returns the required Vulkan instance surface extensions for this surface kind.
    #[inline]
    pub const fn required_vulkan_extensions(self) -> &'static [&'static CStr] {
        match self {
            Self::Headless => &[],
            Self::Wayland { .. } => WAYLAND_VK_INSTANCE_EXTENSIONS,
            Self::Win32 { .. } => WIN32_VK_INSTANCE_EXTENSIONS,
        }
    }
}

/// Client-area pixel dimensions of a host presentation window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WindowExtent {
    /// Width in physical pixels.
    pub width: u32,
    /// Height in physical pixels.
    pub height: u32,
}

/// HDR10 (`ST2084` PQ + `BT.2020`) mastering metadata for Wayland `wp_color_management_v1` /
/// `VK_EXT_swapchain_colorspace`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrMetadata {
    /// Maximum mastering display luminance in nits (e.g., `1000.0`).
    pub max_luminance_nits: f32,
    /// Minimum mastering display luminance in nits (e.g., `0.001`).
    pub min_luminance_nits: f32,
    /// Maximum content light level (`MaxCLL`) in nits.
    pub max_content_light_level: f32,
    /// Maximum frame-average light level (`MaxFALL`) in nits.
    pub max_frame_average_light_level: f32,
}

impl Default for HdrMetadata {
    fn default() -> Self {
        Self {
            max_luminance_nits: 1000.0,
            min_luminance_nits: 0.001,
            max_content_light_level: 1000.0,
            max_frame_average_light_level: 400.0,
        }
    }
}

/// Host window events pumped on the presentation / message-loop thread.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowEvent {
    /// Window client area resized to new physical pixel dimensions.
    Resized(WindowExtent),
    /// Window gained (`true`) or lost (`false`) input focus.
    FocusChanged(bool),
    /// User or compositor requested window close.
    CloseRequested,
    /// Keyboard scancode press (`pressed = true`) or release (`pressed = false`).
    Key {
        /// Platform-independent USB HID usage / scancode.
        scancode: u32,
        /// `true` on key down, `false` on key up.
        pressed: bool,
    },
    /// Unaccelerated relative pointer motion delta (Wayland `zwp_relative_pointer_v1` / Win32 raw input).
    PointerMotion {
        /// Horizontal delta in device counts.
        dx: f32,
        /// Vertical delta in device counts.
        dy: f32,
    },
    /// Pointer button transition (`0` = left, `1` = right, `2` = middle).
    PointerButton {
        /// Button index.
        button: u8,
        /// `true` on press, `false` on release.
        pressed: bool,
    },
    /// Vertical/horizontal scroll wheel delta.
    MouseWheel {
        /// Horizontal scroll delta.
        dx: f32,
        /// Vertical scroll delta.
        dy: f32,
    },
}

/// Platform-agnostic window & presentation surface host trait.
///
/// Backed by native Wayland (`VK_KHR_wayland_surface`, `linux-drm-syncobj-v1`,
/// `wp_tearing_control_v1`, `wp_color_management_v1`, `zwp_relative_pointer_v1`,
/// `zwp_idle_inhibit_manager_v1`) on Linux, Win32 on Windows, or [`HeadlessWindowHost`] in CI.
pub trait WindowHost: Send {
    /// Returns the native surface handle for Vulkan swapchain creation.
    fn surface_kind(&self) -> DisplaySurfaceKind;

    /// Returns the Vulkan instance extensions needed by this window host.
    fn required_vulkan_instance_extensions(&self) -> &'static [&'static CStr] {
        self.surface_kind().required_vulkan_extensions()
    }

    /// Returns the current physical pixel extent of the presentation surface.
    fn extent(&self) -> WindowExtent;

    /// Drains pending OS/compositor events into `out`.
    fn poll_events(&mut self, out: &mut Vec<WindowEvent>);

    /// Updates the window title (no-op in headless mode).
    fn set_title(&mut self, title: &str);

    /// Enables or disables HDR10 (`ST2084` / `BT.2020`) surface color management.
    fn configure_hdr(&mut self, enabled: bool, metadata: Option<HdrMetadata>)
        -> Result<(), PalError>;

    /// Enables or disables compositor tearing (`wp_tearing_control_v1` / immediate present).
    fn set_tearing(&mut self, allow_tearing: bool) -> Result<(), PalError>;

    /// Locks/unlocks the pointer for unaccelerated relative camera motion.
    fn set_relative_pointer(&mut self, locked: bool) -> Result<(), PalError>;

    /// Acquires or releases display screen-blank inhibition (`zwp_idle_inhibit_manager_v1`).
    fn set_idle_inhibit(&mut self, inhibit: bool) -> Result<(), PalError>;
}

/// PCM audio sample representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AudioSampleFormat {
    /// 32-bit IEEE 754 floating-point PCM in `[-1.0, 1.0]`.
    F32,
    /// Signed 16-bit integer PCM.
    I16,
}

/// Speaker channel layout matching PipeWire / WASAPI spatial beds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChannelLayout {
    /// Single mono channel.
    Mono,
    /// 2.0 stereo (`FL, FR`).
    Stereo,
    /// 5.1 surround (`FL, FR, FC, LFE, RL, RR`).
    Surround51,
    /// 7.1 console spatial static bed (`FL, FR, FC, LFE, RL, RR, SL, SR`).
    Surround71,
}

impl ChannelLayout {
    /// Returns the channel count for this layout.
    #[inline]
    pub const fn channel_count(self) -> u16 {
        match self {
            Self::Mono => 1,
            Self::Stereo => 2,
            Self::Surround51 => 6,
            Self::Surround71 => 8,
        }
    }
}

/// Audio stream configuration negotiated with PipeWire (Linux) or WASAPI (Windows).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AudioFormat {
    /// Sample rate in Hertz (e.g., `48_000`).
    pub sample_rate_hz: u32,
    /// Number of interleaved channels (matches `layout.channel_count()`).
    pub channels: u16,
    /// Sample encoding format.
    pub sample_format: AudioSampleFormat,
    /// Channel speaker mapping.
    pub layout: ChannelLayout,
    /// Frames per pacing quantum (e.g., `480` = 10 ms at 48 kHz).
    pub period_frames: u32,
}

impl AudioFormat {
    /// Default console spatial audio stream format: 48 kHz, 7.1 (8 channels), `f32`, 10 ms period.
    #[inline]
    pub const fn console_spatial_71() -> Self {
        Self {
            sample_rate_hz: 48_000,
            channels: 8,
            sample_format: AudioSampleFormat::F32,
            layout: ChannelLayout::Surround71,
            period_frames: 480,
        }
    }

    /// Standard 48 kHz stereo `f32` format with a 10 ms period.
    #[inline]
    pub const fn stereo_48khz() -> Self {
        Self {
            sample_rate_hz: 48_000,
            channels: 2,
            sample_format: AudioSampleFormat::F32,
            layout: ChannelLayout::Stereo,
            period_frames: 480,
        }
    }
}

/// Platform-agnostic audio output sink (PipeWire on Linux, WASAPI on Windows, or silent sink).
pub trait AudioSink: Send {
    /// Returns the negotiated [`AudioFormat`].
    fn format(&self) -> AudioFormat;

    /// Starts audio stream playback / callback pacing.
    fn start(&mut self) -> Result<(), PalError>;

    /// Stops audio stream playback.
    fn stop(&mut self) -> Result<(), PalError>;

    /// Submits interleaved `f32` PCM samples to the output ring buffer.
    ///
    /// Returns the number of complete multi-channel frames accepted.
    fn write_interleaved_f32(&mut self, samples: &[f32]) -> Result<usize, PalError>;

    /// Returns the number of queued frames currently buffered ahead of the audio clock.
    fn buffered_frames(&self) -> u32;

    /// Returns `true` if this sink discards audio silently (`--audio=silent` / headless mode).
    fn is_silent(&self) -> bool {
        false
    }
}

/// Standardized gamepad button bitmask (matches console `GameInput` button layout).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GamepadButtons(pub u32);

impl GamepadButtons {
    /// Menu / Start button.
    pub const MENU: u32 = 1 << 0;
    /// View / Back / Select button.
    pub const VIEW: u32 = 1 << 1;
    /// Face A / Cross.
    pub const A: u32 = 1 << 2;
    /// Face B / Circle.
    pub const B: u32 = 1 << 3;
    /// Face X / Square.
    pub const X: u32 = 1 << 4;
    /// Face Y / Triangle.
    pub const Y: u32 = 1 << 5;
    /// D-pad Up.
    pub const DPAD_UP: u32 = 1 << 6;
    /// D-pad Down.
    pub const DPAD_DOWN: u32 = 1 << 7;
    /// D-pad Left.
    pub const DPAD_LEFT: u32 = 1 << 8;
    /// D-pad Right.
    pub const DPAD_RIGHT: u32 = 1 << 9;
    /// Left Shoulder (`LB` / `L1`).
    pub const LEFT_SHOULDER: u32 = 1 << 10;
    /// Right Shoulder (`RB` / `R1`).
    pub const RIGHT_SHOULDER: u32 = 1 << 11;
    /// Left Thumbstick click (`L3`).
    pub const LEFT_THUMBSTICK: u32 = 1 << 12;
    /// Right Thumbstick click (`R3`).
    pub const RIGHT_THUMBSTICK: u32 = 1 << 13;

    /// Returns `true` if all bits in `mask` are set.
    #[inline]
    pub const fn contains(self, mask: u32) -> bool {
        (self.0 & mask) == mask
    }
}

/// Snapshot of one connected gamepad's normalized analog and digital inputs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GamepadState {
    /// `true` if the controller is currently connected.
    pub connected: bool,
    /// Digital button bitmask ([`GamepadButtons`]).
    pub buttons: GamepadButtons,
    /// Left analog trigger in `[0.0, 1.0]`.
    pub left_trigger: f32,
    /// Right analog trigger in `[0.0, 1.0]`.
    pub right_trigger: f32,
    /// Left thumbstick X in `[-1.0, 1.0]`.
    pub left_thumbstick_x: f32,
    /// Left thumbstick Y in `[-1.0, 1.0]`.
    pub left_thumbstick_y: f32,
    /// Right thumbstick X in `[-1.0, 1.0]`.
    pub right_thumbstick_x: f32,
    /// Right thumbstick Y in `[-1.0, 1.0]`.
    pub right_thumbstick_y: f32,
    /// Monotonic input reading timestamp in microseconds.
    pub timestamp_us: u64,
}

/// Snapshot of pointer button and accumulated relative motion state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MouseState {
    /// Pressed button bitmask (`bit 0` = left, `bit 1` = right, `bit 2` = middle).
    pub buttons: u8,
    /// Accumulated horizontal relative motion delta.
    pub delta_x: f32,
    /// Accumulated vertical relative motion delta.
    pub delta_y: f32,
    /// Accumulated scroll wheel vertical delta.
    pub wheel_y: f32,
}

/// Platform-agnostic input source (evdev/hidraw + Wayland pointer/keyboard on Linux, GameInput/Win32 on Windows).
pub trait InputSource: Send {
    /// Polls underlying OS input devices and refreshes cached controller/pointer state.
    fn poll(&mut self);

    /// Returns the number of currently connected gamepads.
    fn gamepad_count(&self) -> usize;

    /// Returns the latest normalized [`GamepadState`] for `index`, if connected.
    fn gamepad_state(&self, index: usize) -> Option<GamepadState>;

    /// Updates low/high-frequency body rumble and impulse trigger motors in `[0.0, 1.0]`.
    fn set_gamepad_rumble(
        &mut self,
        index: usize,
        low_freq: f32,
        high_freq: f32,
        left_trigger: f32,
        right_trigger: f32,
    ) -> Result<(), PalError>;

    /// Returns the current [`MouseState`].
    fn mouse_state(&self) -> MouseState;

    /// Returns and clears the accumulated relative mouse delta `(dx, dy)`.
    fn take_mouse_delta(&mut self) -> (f32, f32);
}

// ============================================================================
// Built-in Zero-Dependency Headless / Silent Host Implementations
// ============================================================================

/// Zero-dependency offscreen [`WindowHost`] for headless rendering and CI tests.
#[derive(Debug)]
pub struct HeadlessWindowHost {
    extent: WindowExtent,
    title: String,
    hdr_enabled: bool,
    tearing_allowed: bool,
    relative_pointer: bool,
    idle_inhibited: bool,
}

impl HeadlessWindowHost {
    /// Creates a new headless window host with the given pixel dimensions.
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            extent: WindowExtent { width, height },
            title: String::new(),
            hdr_enabled: false,
            tearing_allowed: false,
            relative_pointer: false,
            idle_inhibited: false,
        }
    }

    /// Returns the current configured window title.
    #[inline]
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Returns whether HDR10 is currently enabled.
    #[inline]
    pub const fn hdr_enabled(&self) -> bool {
        self.hdr_enabled
    }

    /// Returns whether tearing is allowed.
    #[inline]
    pub const fn tearing_allowed(&self) -> bool {
        self.tearing_allowed
    }

    /// Returns whether relative pointer lock is active.
    #[inline]
    pub const fn relative_pointer(&self) -> bool {
        self.relative_pointer
    }

    /// Returns whether display idle inhibition is active.
    #[inline]
    pub const fn idle_inhibited(&self) -> bool {
        self.idle_inhibited
    }
}

impl WindowHost for HeadlessWindowHost {
    fn surface_kind(&self) -> DisplaySurfaceKind {
        DisplaySurfaceKind::Headless
    }

    fn extent(&self) -> WindowExtent {
        self.extent
    }

    fn poll_events(&mut self, _out: &mut Vec<WindowEvent>) {}

    fn set_title(&mut self, title: &str) {
        self.title.clear();
        self.title.push_str(title);
    }

    fn configure_hdr(
        &mut self,
        enabled: bool,
        _metadata: Option<HdrMetadata>,
    ) -> Result<(), PalError> {
        self.hdr_enabled = enabled;
        Ok(())
    }

    fn set_tearing(&mut self, allow_tearing: bool) -> Result<(), PalError> {
        self.tearing_allowed = allow_tearing;
        Ok(())
    }

    fn set_relative_pointer(&mut self, locked: bool) -> Result<(), PalError> {
        self.relative_pointer = locked;
        Ok(())
    }

    fn set_idle_inhibit(&mut self, inhibit: bool) -> Result<(), PalError> {
        self.idle_inhibited = inhibit;
        Ok(())
    }
}

/// Zero-dependency silent [`AudioSink`] discarding submitted PCM frames (`--audio=silent`).
#[derive(Debug)]
pub struct SilentAudioSink {
    format: AudioFormat,
    running: bool,
    frames_discarded: u64,
}

impl SilentAudioSink {
    /// Creates a new silent audio sink advertising `format`.
    #[inline]
    pub const fn new(format: AudioFormat) -> Self {
        Self {
            format,
            running: false,
            frames_discarded: 0,
        }
    }

    /// Returns the cumulative number of frames accepted and silently discarded.
    #[inline]
    pub const fn frames_discarded(&self) -> u64 {
        self.frames_discarded
    }

    /// Returns whether [`AudioSink::start`] has been called.
    #[inline]
    pub const fn is_running(&self) -> bool {
        self.running
    }
}

impl AudioSink for SilentAudioSink {
    fn format(&self) -> AudioFormat {
        self.format
    }

    fn start(&mut self) -> Result<(), PalError> {
        self.running = true;
        Ok(())
    }

    fn stop(&mut self) -> Result<(), PalError> {
        self.running = false;
        Ok(())
    }

    fn write_interleaved_f32(&mut self, samples: &[f32]) -> Result<usize, PalError> {
        let ch = usize::from(self.format.channels.max(1));
        let frames = samples.len() / ch;
        self.frames_discarded = self.frames_discarded.saturating_add(frames as u64);
        Ok(frames)
    }

    fn buffered_frames(&self) -> u32 {
        0
    }

    fn is_silent(&self) -> bool {
        true
    }
}

/// Zero-dependency no-op [`InputSource`] for headless execution and unit tests.
#[derive(Debug, Default)]
pub struct NullInputSource;

impl InputSource for NullInputSource {
    fn poll(&mut self) {}

    fn gamepad_count(&self) -> usize {
        0
    }

    fn gamepad_state(&self, _index: usize) -> Option<GamepadState> {
        None
    }

    fn set_gamepad_rumble(
        &mut self,
        _index: usize,
        _low_freq: f32,
        _high_freq: f32,
        _left_trigger: f32,
        _right_trigger: f32,
    ) -> Result<(), PalError> {
        Ok(())
    }

    fn mouse_state(&self) -> MouseState {
        MouseState::default()
    }

    fn take_mouse_delta(&mut self) -> (f32, f32) {
        (0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_kind_extensions_are_wayland_only_on_linux() {
        assert!(DisplaySurfaceKind::Headless.required_vulkan_extensions().is_empty());
        let wl = DisplaySurfaceKind::Wayland {
            display: std::ptr::null_mut(),
            surface: std::ptr::null_mut(),
        };
        let exts = wl.required_vulkan_extensions();
        assert_eq!(exts, WAYLAND_VK_INSTANCE_EXTENSIONS);
        assert_eq!(exts[1], c"VK_KHR_wayland_surface");
    }

    #[test]
    fn headless_window_and_silent_audio_smoke() {
        let mut win = HeadlessWindowHost::new(1920, 1080);
        assert_eq!(win.extent(), WindowExtent { width: 1920, height: 1080 });
        win.set_title("Leonida");
        assert_eq!(win.title(), "Leonida");
        win.configure_hdr(true, Some(HdrMetadata::default())).unwrap();
        win.set_tearing(true).unwrap();
        win.set_relative_pointer(true).unwrap();
        win.set_idle_inhibit(true).unwrap();
        assert!(win.hdr_enabled() && win.tearing_allowed() && win.relative_pointer() && win.idle_inhibited());

        let fmt = AudioFormat::console_spatial_71();
        assert_eq!(fmt.channels, 8);
        assert_eq!(fmt.layout.channel_count(), 8);
        let mut sink = SilentAudioSink::new(fmt);
        assert!(sink.is_silent());
        sink.start().unwrap();
        let samples = vec![0.0f32; 8 * 480];
        assert_eq!(sink.write_interleaved_f32(&samples).unwrap(), 480);
        assert_eq!(sink.frames_discarded(), 480);
        sink.stop().unwrap();
    }
}

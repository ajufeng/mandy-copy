//! Native Series X aspect selection and window fitting.
//! `LEONIDA_ASPECT_RATIO` selects native output. `LEONIDA_ASPECT` and
//! `LEONIDA_PRESENT_SCALE` control window shape and fitting.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU8, Ordering};

static NATIVE_OUTPUT: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();

/// Keeps the top-level window in the native output's shape by default.
pub fn set_native_output(output: (u32, u32)) {
    let _ = NATIVE_OUTPUT.set(output);
}

pub const NATIVE_ASPECT_ENV: &str = "LEONIDA_ASPECT_RATIO";
pub const HUD_POSITION_ENV: &str = "LEONIDA_HUD_POSITION";

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NativeAspect {
    Auto,
    Standard,
    Wide,
    Superwide,
}

impl NativeAspect {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "" | "16:9" => Some(Self::Standard),
            "21:9" => Some(Self::Wide),
            "32:9" => Some(Self::Superwide),
            value if value.eq_ignore_ascii_case("auto") => Some(Self::Auto),
            _ => None,
        }
    }

    pub fn output(self) -> Option<(u32, u32)> {
        #[cfg(windows)]
        {
            let current = display_mode(u32::MAX).or_else(screen);
            let selected = self.output_for(current, (0..).map_while(display_mode));
            if self == Self::Auto
                && let (Some(monitor), Some(preset)) = (current, selected)
                && monitor != preset
            {
                tracing::warn!(
                    ?monitor,
                    ?preset,
                    "Match monitor selected a supported Series X output preset"
                );
            }
            selected
        }
        #[cfg(not(windows))]
        self.output_for(None, [])
    }

    fn output_for(
        self,
        current: Option<(u32, u32)>,
        modes: impl IntoIterator<Item = (u32, u32)>,
    ) -> Option<(u32, u32)> {
        match if self == Self::Auto {
            current.and_then(Self::classify)?
        } else {
            self
        } {
            Self::Wide => Some((3440, 1440)),
            Self::Superwide => {
                let height = current.into_iter().chain(modes)
                    .filter(|&size| Self::classify(size) == Some(Self::Superwide))
                    .map(|(_, height)| height)
                    .max();
                Some(if height.is_some_and(|height| height < 1440) {
                    (3840, 1080)
                } else {
                    (5120, 1440)
                })
            }
            Self::Auto | Self::Standard => None,
        }
    }

    fn classify((width, height): (u32, u32)) -> Option<Self> {
        let (w, h) = (u64::from(width), u64::from(height));
        if height >= 1080 && w * 9 == h * 32 {
            Some(Self::Superwide)
        } else if width >= 2560 && height >= 1080 && (w * 27).abs_diff(h * 64) * 100 <= h * 64 * 2 {
            Some(Self::Wide)
        } else {
            None
        }
    }
}

#[cfg(windows)]
fn display_mode(index: u32) -> Option<(u32, u32)> {
    use windows::Win32::Graphics::Gdi::{DEVMODEW, ENUM_DISPLAY_SETTINGS_MODE, EnumDisplaySettingsW};
    use windows::core::PCWSTR;

    let mut mode = DEVMODEW { dmSize: size_of::<DEVMODEW>() as u16, ..Default::default() };
    // SAFETY: a null name selects the desktop display, and mode is initialized.
    let found = unsafe { EnumDisplaySettingsW(PCWSTR::null(), ENUM_DISPLAY_SETTINGS_MODE(index), &mut mode) }.as_bool();
    found.then_some((mode.dmPelsWidth, mode.dmPelsHeight))
}

pub fn hud_position() -> &'static str {
    let value = std::env::var(HUD_POSITION_ENV).ok();
    let legacy_off = std::env::var_os("LEONIDA_ULTRAWIDE_HUD").is_some_and(|v| v == "0");
    hud_position_for(value.as_deref(), legacy_off)
}

pub(crate) fn hud_at_edges() -> bool {
    let value = std::env::var(HUD_POSITION_ENV).ok();
    hud_position_for(value.as_deref(), false) == "edges"
}

fn hud_position_for(value: Option<&str>, legacy_off: bool) -> &'static str {
    let value = value.map(str::trim).unwrap_or_default();
    if legacy_off || value.eq_ignore_ascii_case("off") {
        "off"
    } else if value.eq_ignore_ascii_case("center") || value.eq_ignore_ascii_case("centered") {
        "center"
    } else {
        "edges"
    }
}

/// What `LEONIDA_ASPECT` can say.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Asked {
    /// Width over height.
    Ratio(f64),
    /// The primary monitor's shape.
    Auto,
}

/// `LEONIDA_ASPECT`'s text: `W:H` (or `WxH`, `W/H`), a decimal, or `auto`; a shape from 1 to 4 wide per high.
/// `off`, `none` and nothing are no shape.
pub fn parse(text: &str) -> Option<Asked> {
    let text = text.trim();
    if text.eq_ignore_ascii_case("auto") {
        return Some(Asked::Auto);
    }
    let ratio = match text.split_once([':', 'x', 'X', '/']) {
        Some((w, h)) => {
            let (w, h): (f64, f64) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
            if h <= 0.0 {
                return None;
            }
            w / h
        }
        None => text.parse().ok()?,
    };
    (ratio.is_finite() && (1.0..=4.0).contains(&ratio)).then_some(Asked::Ratio(ratio))
}

/// The shape `LEONIDA_ASPECT` asks for as width over height, `auto` taken from `screen` (the primary monitor's
/// size, if known).
pub fn resolve(asked: Option<Asked>, screen: Option<(u32, u32)>) -> Option<f64> {
    match asked? {
        Asked::Ratio(r) => Some(r),
        Asked::Auto => screen.filter(|&(w, h)| w > 0 && h > 0).map(|(w, h)| f64::from(w) / f64::from(h)),
    }
}

/// The window shape asked for in the environment, if any.
pub fn asked() -> Option<f64> {
    static ASKED: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        let shape = std::env::var("LEONIDA_ASPECT").ok().and_then(|text| {
            let asked = parse(&text);
            if asked.is_none() && !matches!(text.trim().to_ascii_lowercase().as_str(), "" | "off" | "none") {
                tracing::warn!(text, "LEONIDA_ASPECT wants 21:9, 32:9, W:H, a number from 1 to 4, or auto; ignored");
            }
            resolve(asked, screen())
        });
        shape.or_else(|| NATIVE_OUTPUT.get().map(|&(w, h)| f64::from(w) / f64::from(h)))
    })
}

/// The primary monitor's size in pixels.
#[cfg(windows)]
fn screen() -> Option<(u32, u32)> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN};
    // SAFETY: plain queries.
    let (w, h) = unsafe { (GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN)) };
    (w > 0 && h > 0).then_some((w as u32, h as u32))
}

#[cfg(not(windows))]
fn screen() -> Option<(u32, u32)> {
    None
}

/// A window the title asks for as `width` x `height`, in the shape `aspect` at the same height. Unchanged when it
/// has that shape already (within a pixel) or no size.
pub fn widened(width: i32, height: i32, aspect: f64) -> (i32, i32) {
    if width <= 0 || height <= 0 {
        return (width, height);
    }
    let wide = (f64::from(height) * aspect).round() as i32;
    if (wide - width).abs() <= 1 { (width, height) } else { (wide, height) }
}

const UNSET: u8 = 0;
const FIT: u8 = 1;
const STRETCH: u8 = 2;
/// `LEONIDA_PRESENT_SCALE` as last read or set; [`UNSET`] before the first look.
static SCALE: AtomicU8 = AtomicU8::new(UNSET);

/// Whether `LEONIDA_PRESENT_SCALE`'s text means fit, with `shaped` saying whether a window shape was asked for
/// (what an unset or unknown text goes by).
pub fn fit_from(text: Option<&str>, shaped: bool) -> bool {
    match text.map(|t| t.trim().to_ascii_lowercase()).as_deref() {
        Some("fit") => true,
        Some("stretch") => false,
        _ => shaped,
    }
}

/// Whether the picture keeps its shape in a window of another one.
pub fn fit() -> bool {
    match SCALE.load(Ordering::Relaxed) {
        FIT => true,
        STRETCH => false,
        _ => {
            let text = std::env::var("LEONIDA_PRESENT_SCALE").ok();
            let fit = fit_from(text.as_deref(), asked().is_some());
            SCALE.store(if fit { FIT } else { STRETCH }, Ordering::Relaxed);
            fit
        }
    }
}

/// The F1 menu changed `LEONIDA_PRESENT_SCALE` (the variable is set already).
pub fn changed() {
    SCALE.store(UNSET, Ordering::Relaxed);
}

/// Where a picture goes in a frame of a window's shape: the frame's size, and the picture's top left corner in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub left: u32,
    pub top: u32,
}

impl Frame {
    /// A frame that is the picture.
    pub const fn whole(width: u32, height: u32) -> Self {
        Frame { width, height, left: 0, top: 0 }
    }

    /// Whether the picture fills it.
    pub const fn is_whole(&self, picture: (u32, u32)) -> bool {
        self.width == picture.0 && self.height == picture.1
    }
}

/// The largest side of a frame: Direct3D 12's limit for a texture.
const MOST: u32 = 16384;

/// The frame for a `picture` shown in a window whose client area is `window`: the window's shape at the
/// picture's height (a wider window: bars at the sides) or at its width (a narrower one: bars above and below),
/// the picture in the middle. A window of the picture's shape within one part in a hundred, or of no size (a
/// minimised one), gives the picture itself. Sides are even, so the picture sits on whole pixels.
pub fn frame(picture: (u32, u32), window: (u32, u32)) -> Frame {
    let (w, h) = picture;
    if w == 0 || h == 0 || window.0 == 0 || window.1 == 0 {
        return Frame::whole(w, h);
    }
    let shape = f64::from(w) / f64::from(h);
    let wanted = f64::from(window.0) / f64::from(window.1);
    if (wanted / shape - 1.0).abs() < 0.01 {
        return Frame::whole(w, h);
    }
    // To the even number at or above, so that the bars are equal.
    let even = |v: f64| ((v.round().min(f64::from(MOST)) as u32) + 1) & !1;
    if wanted > shape {
        let width = even(f64::from(h) * wanted).max(w);
        Frame { width, height: h, left: (width - w) / 2, top: 0 }
    } else {
        let height = even(f64::from(w) / wanted).max(h);
        Frame { width: w, height, left: 0, top: (height - h) / 2 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_aspect_accepts_blank_and_case_insensitive_auto() {
        assert!(NativeAspect::parse("  ") == Some(NativeAspect::Standard));
        assert!(NativeAspect::parse(" AUTO ") == Some(NativeAspect::Auto));
        assert!(NativeAspect::parse("21x9").is_none());
    }

    #[test]
    fn native_aspect_uses_the_desktop_and_reported_modes() {
        let standard = Some((2560, 1440));
        let low_wide = Some((3840, 1080));
        assert_eq!(NativeAspect::Auto.output_for(standard, [(5120, 1440)]), None);
        for desktop in [(2560, 1080), (3440, 1440), (3840, 1600), (5120, 2160)] {
            assert_eq!(
                NativeAspect::Auto.output_for(Some(desktop), []),
                Some((3440, 1440)),
                "{desktop:?}"
            );
        }
        assert_eq!(NativeAspect::Auto.output_for(low_wide, []), Some((3840, 1080)));
        assert_eq!(NativeAspect::Superwide.output_for(low_wide, [(5120, 1440)]), Some((5120, 1440)));
        assert_eq!(NativeAspect::Superwide.output_for(standard, [(3840, 1080)]), Some((3840, 1080)));
        assert_eq!(NativeAspect::Standard.output_for(low_wide, [(5120, 1440)]), None);
    }

    #[test]
    fn ultrawide_hud_defaults_to_edges_and_can_disable_correction() {
        assert_eq!(hud_position_for(None, false), "edges");
        assert_eq!(hud_position_for(Some("center"), false), "center");
        assert_eq!(hud_position_for(Some(" OFF "), false), "off");
        assert_eq!(hud_position_for(Some("Centered"), false), "center");
        assert_eq!(hud_position_for(Some("edges"), true), "off");
    }

    #[test]
    fn shapes_read_as_ratios_decimals_and_auto() {
        assert_eq!(parse("21:9"), Some(Asked::Ratio(21.0 / 9.0)));
        assert_eq!(parse(" 32:9 "), Some(Asked::Ratio(32.0 / 9.0)));
        assert_eq!(parse("16:9"), Some(Asked::Ratio(16.0 / 9.0)));
        assert_eq!(parse("3440x1440"), Some(Asked::Ratio(3440.0 / 1440.0)));
        assert_eq!(parse("43/18"), Some(Asked::Ratio(43.0 / 18.0)));
        assert_eq!(parse("2.37"), Some(Asked::Ratio(2.37)));
        assert_eq!(parse("AUTO"), Some(Asked::Auto));
        for wrong in ["", "off", "none", "9:21", "0.5", "5", "21:0", "wide", "21:", ":9", "nan", "inf"] {
            assert_eq!(parse(wrong), None, "{wrong:?}");
        }
    }

    #[test]
    fn auto_is_the_screens_shape() {
        assert_eq!(resolve(Some(Asked::Auto), Some((3440, 1440))), Some(3440.0 / 1440.0));
        assert_eq!(resolve(Some(Asked::Auto), None), None);
        assert_eq!(resolve(Some(Asked::Auto), Some((0, 1440))), None);
        assert_eq!(resolve(Some(Asked::Ratio(2.0)), None), Some(2.0));
        assert_eq!(resolve(None, Some((3440, 1440))), None);
    }

    #[test]
    fn a_window_is_widened_at_its_height() {
        // The title's 3840x2160 window, 21:9 and 32:9.
        assert_eq!(widened(3840, 2160, 21.0 / 9.0), (5040, 2160));
        assert_eq!(widened(3840, 2160, 32.0 / 9.0), (7680, 2160));
        assert_eq!(widened(3840, 2160, 16.0 / 9.0), (3840, 2160));
        assert_eq!(widened(1920, 1080, 3440.0 / 1440.0), (2580, 1080));
        // CW_USEDEFAULT and the like stay.
        assert_eq!(widened(i32::MIN, i32::MIN, 2.0), (i32::MIN, i32::MIN));
        assert_eq!(widened(0, 0, 2.0), (0, 0));
    }

    #[test]
    fn fit_is_the_default_only_with_a_shape() {
        assert!(fit_from(Some("fit"), false));
        assert!(fit_from(Some(" FIT "), false));
        assert!(!fit_from(Some("stretch"), true));
        assert!(fit_from(None, true));
        assert!(!fit_from(None, false));
        assert!(fit_from(Some(""), true));
        assert!(!fit_from(Some("other"), false));
    }

    #[test]
    fn a_window_of_the_pictures_shape_gets_the_picture() {
        let picture = (3840, 2160);
        for window in [(3840, 2160), (2560, 1440), (1920, 1080), (1280, 720), (1920, 1090), (0, 0), (0, 1080), (1920, 0)] {
            assert_eq!(frame(picture, window), Frame::whole(3840, 2160), "{window:?}");
            assert!(frame(picture, window).is_whole(picture));
        }
        assert_eq!(frame((0, 0), (1920, 1080)), Frame::whole(0, 0));
    }

    #[test]
    fn a_wider_window_gets_bars_at_the_sides() {
        // 21:9 exactly, a 3440x1440 monitor, 32:9.
        assert_eq!(frame((3840, 2160), (2520, 1080)), Frame { width: 5040, height: 2160, left: 600, top: 0 });
        assert_eq!(frame((3840, 2160), (3440, 1440)), Frame { width: 5160, height: 2160, left: 660, top: 0 });
        assert_eq!(frame((3840, 2160), (5120, 1440)), Frame { width: 7680, height: 2160, left: 1920, top: 0 });
        // Series S' 1920x1080 picture.
        assert_eq!(frame((1920, 1080), (3440, 1440)), Frame { width: 2580, height: 1080, left: 330, top: 0 });
    }

    #[test]
    fn a_narrower_window_gets_bars_above_and_below() {
        // 16:10 and 4:3.
        assert_eq!(frame((3840, 2160), (1920, 1200)), Frame { width: 3840, height: 2400, left: 0, top: 120 });
        assert_eq!(frame((3840, 2160), (1600, 1200)), Frame { width: 3840, height: 2880, left: 0, top: 360 });
    }

    #[test]
    fn frames_have_even_sides_hold_the_picture_and_stay_within_the_limit() {
        for picture in [(3840u32, 2160u32), (2560, 1440), (1920, 1080)] {
            for window in [(1001u32, 333u32), (333, 1001), (3439, 1441), (10000, 10), (10, 10000), (1717, 911)] {
                let f = frame(picture, window);
                assert!(f.width.is_multiple_of(2) && f.height.is_multiple_of(2), "{picture:?} in {window:?}: {f:?}");
                assert!(f.width <= MOST && f.height <= MOST, "{f:?}");
                assert!(f.left + picture.0 <= f.width && f.top + picture.1 <= f.height, "{f:?}");
                // One side is the picture's, and the bars are equal.
                assert!(f.width == picture.0 || f.height == picture.1, "{f:?}");
                assert_eq!((f.width - picture.0, f.height - picture.1), (2 * f.left, 2 * f.top), "{f:?}");
            }
        }
    }
}

//! Leonida: the Series S profile's output at 2560x1440 or 3840x2160 instead of its own 1920x1080
//! (`LEONIDA_SERIES_S_OUTPUT=1440|2160`), with DLSS only. Off by default.
//!
//! After Darner (TrustNo1/Darner, GPL-3.0-or-later) commits f3080a5, d55c9fd, cb07682 by Jesper-Andersson
//! (`apps/darner/src/native_1440p.rs`, `heap_budget.rs`, `crates/darner-gpu/src/streamline/plan.rs`
//! `Mode::for_series_s_output`), built on their #301. What their runs found, kept here as the rules:
//! - the title's output size comes from its video settings (Series S' preset: 1920x1080); the loader writes the
//!   asked size into them each time they are stored, and grows the Series S UI pool to fit two targets of that size
//!   (`hooks.rs`, `series_s_output_patches`);
//! - the scene is held to 1280x720 at most, which the Series S title has room for: DLSS performance (1/2) at
//!   2560x1440, ultra performance (1/3) at 3840x2160 ([`scene_scale`]);
//! - at 3840x2160 the title stopped at its own pool check on the title screen with the Series S budgets: there it
//!   gets the other consoles' render-target pool (2199 MB) and 64 KiB-page heap (710 MB), `hooks.rs`'
//!   `SERIES_S_LARGER`;
//! - without DLSS the scene is the output's size, and the Series S title stops at boot with a scene of 1080 lines or
//!   more: that combination is refused and the game's 1920x1080 stays ([`plan`]);
//! - their one 3840x2160 run peaked at 5.6 GB of video memory.
//!
//! This file only decides; nothing here touches the image. Not run in game here yet.

use std::sync::OnceLock;

/// The switch: `1440` (2560x1440) or `2160` (3840x2160); unset, empty, `0` or `1080` keep the game's 1920x1080.
pub const ENV: &str = "LEONIDA_SERIES_S_OUTPUT";

/// The largest scene the Series S title has room for, as Darner measured it (`Mode::for_series_s_output`).
pub const MOST_SCENE: (u32, u32) = (1280, 720);

/// DLSS's scene scales, largest first: quality (2/3), balanced (0.6), performance (1/2), ultra performance (1/3).
/// Each is one of the constants the title's FidelityFX scale load can be pointed at (`hooks.rs`' `FSR_SCALES`).
pub const DLSS_SCALES: [f32; 4] = [2.0 / 3.0, 0.6, 0.5, 1.0 / 3.0];

/// A larger Series S output that applies: its size and the scene scale it is drawn at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Output {
    pub width: u32,
    pub height: u32,
    /// Of the output's size; the scene is at most [`MOST_SCENE`].
    pub scale: f32,
}

impl Output {
    /// The scene's size at this output and scale.
    pub fn scene(&self) -> (u32, u32) {
        let at = |v: u32| (v as f32 * self.scale).round() as u32;
        (at(self.width), at(self.height))
    }
}

/// What [`ENV`] comes to for one start.
#[derive(Clone, Debug, PartialEq)]
pub enum Plan {
    /// Not asked for: the game's 1920x1080.
    Off,
    /// Applied, if the image's places hold what is expected (`hooks.rs`).
    On(Output),
    /// Asked for but left out; the game's 1920x1080 stays. Why, in a sentence.
    Refused(String),
}

/// The output size `text` asks for: `Ok(None)` for the game's own.
fn parse(text: &str) -> Result<Option<(u32, u32)>, ()> {
    match text.trim() {
        "" | "0" | "1080" => Ok(None),
        "1440" => Ok(Some((2560, 1440))),
        "2160" => Ok(Some((3840, 2160))),
        _ => Err(()),
    }
}

/// Whether a scene at `scale` of `output` fits [`MOST_SCENE`].
fn fits(output: (u32, u32), scale: f32) -> bool {
    let at = |v: u32| (v as f32 * scale).round() as u32;
    at(output.0) <= MOST_SCENE.0 && at(output.1) <= MOST_SCENE.1
}

/// The scene scale at `output`: `asked` (`LEONIDA_RENDER_SCALE`) when it is one of [`DLSS_SCALES`] and its scene
/// fits [`MOST_SCENE`]; otherwise the largest of them whose scene fits, and ultra performance's 1/3 where none does.
/// Darner's `Mode::for_series_s_output`, by scale: performance at 2560x1440, ultra performance at 3840x2160.
pub fn scene_scale(output: (u32, u32), asked: Option<&str>) -> f32 {
    let asked = asked
        .and_then(|t| t.trim().parse::<f32>().ok())
        .and_then(|a| DLSS_SCALES.into_iter().find(|s| (s - a).abs() < 1e-3));
    if let Some(scale) = asked.filter(|&s| fits(output, s)) {
        return scale;
    }
    DLSS_SCALES
        .into_iter()
        .find(|&s| fits(output, s))
        .unwrap_or(1.0 / 3.0)
}

/// What [`ENV`]'s value `asked` comes to: on the Series S profile only (`series_s`), with the title's upscale made by
/// DLSS (`dlss`: `LEONIDA_UPSCALE=dlss` in a build with DLSS) and not by the title's own upscaler (`own_upscaler`,
/// `LEONIDA_OWN_UPSCALER`, which DLSS never sees), at the scale [`scene_scale`] holds `render_scale`
/// (`LEONIDA_RENDER_SCALE`) to.
pub fn plan(
    asked: Option<&str>,
    series_s: bool,
    dlss: bool,
    own_upscaler: bool,
    render_scale: Option<&str>,
) -> Plan {
    let Some(text) = asked else { return Plan::Off };
    let (width, height) = match parse(text) {
        Ok(None) => return Plan::Off,
        Ok(Some(size)) => size,
        Err(()) => {
            return Plan::Refused(format!(
                "{ENV}={} wants 1440 or 2160; the game's 1920x1080 stays",
                text.trim()
            ));
        }
    };
    if !series_s {
        return Plan::Refused(format!(
            "{ENV} is for the Series S profile (Series X has LEONIDA_OUTPUT); nothing changed"
        ));
    }
    if !dlss || own_upscaler {
        return Plan::Refused(format!(
            "{ENV}={height} needs DLSS (LEONIDA_UPSCALE=dlss, a build with DLSS, not LEONIDA_OWN_UPSCALER): without it \
             the scene is the output's size and the Series S title stops at boot with a scene of 1080 lines or more; \
             the game's 1920x1080 stays"
        ));
    }
    Plan::On(Output {
        width,
        height,
        scale: scene_scale((width, height), render_scale),
    })
}

static ASKED: OnceLock<Output> = OnceLock::new();

/// Hands a [`Plan::On`] output to the loader's patches; before the title's image is mapped.
pub fn ask(output: Output) {
    let _ = ASKED.set(output);
}

/// The output [`ask`] was given, if any.
pub(crate) fn asked() -> Option<Output> {
    ASKED.get().copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_unless_a_larger_size_is_asked_for() {
        for off in [None, Some(""), Some("0"), Some(" 1080 ")] {
            assert_eq!(plan(off, true, true, false, None), Plan::Off, "{off:?}");
        }
        assert!(matches!(
            plan(Some("4k"), true, true, false, None),
            Plan::Refused(_)
        ));
        assert!(matches!(
            plan(Some("2560x1440"), true, true, false, None),
            Plan::Refused(_)
        ));
    }

    #[test]
    fn the_sizes_and_their_scenes_held_to_1280x720() {
        let Plan::On(o) = plan(Some("1440"), true, true, false, None) else {
            panic!()
        };
        assert_eq!((o.width, o.height, o.scene()), (2560, 1440, (1280, 720)));
        assert_eq!(o.scale, 0.5);
        let Plan::On(o) = plan(Some(" 2160 "), true, true, false, None) else {
            panic!()
        };
        assert_eq!((o.width, o.height, o.scene()), (3840, 2160, (1280, 720)));
        assert_eq!(o.scale, 1.0 / 3.0);
    }

    #[test]
    fn an_asked_scale_is_kept_only_when_its_scene_fits() {
        // Quality (Series S' own 2/3) and balanced do not fit at 1440 lines: performance.
        assert_eq!(scene_scale((2560, 1440), Some("0.6667")), 0.5);
        assert_eq!(scene_scale((2560, 1440), Some("0.6")), 0.5);
        // Ultra performance fits: kept.
        assert_eq!(scene_scale((2560, 1440), Some("0.3333")), 1.0 / 3.0);
        // At 2160 lines only ultra performance fits.
        for asked in [
            None,
            Some("0.6667"),
            Some("0.6"),
            Some("0.5"),
            Some("0.3333"),
        ] {
            assert_eq!(scene_scale((3840, 2160), asked), 1.0 / 3.0, "{asked:?}");
        }
        // A scale that is not one of DLSS's (no FidelityFX constant to load) is not taken.
        assert_eq!(scene_scale((2560, 1440), Some("0.45")), 0.5);
        assert_eq!(scene_scale((2560, 1440), Some("half")), 0.5);
        for output in [(2560, 1440), (3840, 2160)] {
            for asked in [
                None,
                Some("1"),
                Some("0.75"),
                Some("0.6667"),
                Some("0.5"),
                Some("0.3333"),
            ] {
                assert!(
                    fits(output, scene_scale(output, asked)),
                    "{output:?} {asked:?}"
                );
            }
        }
    }

    #[test]
    fn refused_without_dlss_with_the_own_upscaler_and_off_series_s() {
        for (series_s, dlss, own) in [
            (true, false, false),
            (true, true, true),
            (false, true, false),
        ] {
            for size in ["1440", "2160"] {
                let p = plan(Some(size), series_s, dlss, own, None);
                assert!(
                    matches!(&p, Plan::Refused(why) if why.contains(ENV)),
                    "{series_s} {dlss} {own}: {p:?}"
                );
            }
        }
        let Plan::Refused(why) = plan(Some("1440"), true, false, false, None) else {
            panic!()
        };
        assert!(
            why.contains("1920x1080 stays") && why.contains("DLSS"),
            "{why}"
        );
        // Nothing asked: nothing refused either.
        assert_eq!(plan(None, false, false, true, None), Plan::Off);
    }
}

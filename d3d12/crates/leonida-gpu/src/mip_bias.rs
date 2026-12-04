//! `LEONIDA_MIP_BIAS`: a texture LOD bias added to the samplers the title makes (`CreateSamplerX`, the console samplers
//! of [`crate::sampler::console`]), off by default. Unset, empty or `0`: the title's own bias, the descriptor untouched.
//!
//! Ported from the Darner fork (tyr0nsur/Darner, GPL-3.0-or-later as this tree, commit `1b45773`, its `mip_bias.rs`),
//! fitted to this tree's DLSS (`crate::dlss`, which hands over the render and output widths of its last upscale) and
//! with the on switch `1` this tree's other switches have.
//!
//! - `1` or `auto`: NVIDIA's advice for DLSS (Programming Guide 3.5, `DlssMipLevelBias = NativeBias +
//!   log2(render width / display width) - 1.0`): the title's bias plus `log2(ratio) - 1`, only while DLSS upscales
//!   (else nothing). At 720 lines to 1080, 1440, 2160: -1.585, -2.0, -2.585.
//! - `auto-soft`: `log2(ratio)` only (the guide's bound when `auto` flickers): -0.585, -1.0, -1.585.
//! - any other number (`-1.5`, `0.5`): that offset, with or without DLSS.
//!
//! The offset is added to the title's own bias and the sum clamped to the D3D12 range. Kept as the title made them:
//! comparison samplers, minimum and maximum reduction samplers, samplers whose LOD range is flat (no mip filter, or
//! `min_lod >= max_lod`) and point samplers (point minification and magnification, not anisotropic).
//!
//! The value is read at each sampler made, and a sampler's descriptor is written once: one made before the first
//! DLSS upscale (the ratio is not known yet) or at another scale keeps its bias until the title makes it again. Static
//! samplers of root signatures are not touched. One INFO line says the mode; once, after 30 s or 256 samplers, a second
//! gives the histogram of the title's own biases and how many were changed or kept, and why.
//!
//! Not played: nothing here says what it does to the picture (see `docs/findings.md`).

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// Samplers seen after which the summary is logged (or [`SUMMARY_AFTER`]).
const SUMMARY_SAMPLERS: u64 = 256;
const SUMMARY_AFTER: Duration = Duration::from_secs(30);
/// The most an offset can be (the D3D12 range's size).
const MAX_OFFSET: f32 = 16.0;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Off,
    Auto,
    AutoSoft,
    Offset(f32),
}

/// The mode a value names; anything unreadable is off.
fn parse(value: &str) -> Mode {
    let value = value.trim();
    if value == "1" || value.eq_ignore_ascii_case("auto") {
        return Mode::Auto;
    }
    if value.eq_ignore_ascii_case("auto-soft") {
        return Mode::AutoSoft;
    }
    match value.parse::<f32>() {
        Ok(v) if v.is_finite() && v != 0.0 => Mode::Offset(v.clamp(-MAX_OFFSET, MAX_OFFSET)),
        _ => Mode::Off,
    }
}

/// The mode now: the switch as it was at the start; in the diagnostics build, one named in `LEONIDA_AB` follows the
/// phase (on: the switch's own mode, `auto` where it is off).
fn mode() -> Mode {
    static ASKED: OnceLock<Mode> = OnceLock::new();
    let asked =
        *ASKED.get_or_init(|| std::env::var("LEONIDA_MIP_BIAS").map_or(Mode::Off, |v| parse(&v)));
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("LEONIDA_MIP_BIAS") {
        return match (on, asked) {
            (false, _) => Mode::Off,
            (true, Mode::Off) => Mode::Auto,
            (true, asked) => asked,
        };
    }
    asked
}

/// The render width over the output width of the last DLSS upscale, as bits (0: none yet).
static RENDER_RATIO: AtomicU32 = AtomicU32::new(0);

/// A DLSS upscale was recorded from a render `render` pixels wide to an output `output` wide (`crate::dlss`).
#[cfg_attr(not(feature = "dlss"), allow(dead_code))]
pub(crate) fn note_upscale(render: u32, output: u32) {
    if render > 0 && output > 0 {
        RENDER_RATIO.store((render as f32 / output as f32).to_bits(), Relaxed);
    }
}

/// The scene's width over the display's while DLSS upscales (that of its last upscale); `None` before one.
fn render_ratio() -> Option<f32> {
    let ratio = f32::from_bits(RENDER_RATIO.load(Relaxed));
    (ratio > 0.0).then_some(ratio)
}

fn describe(mode: Mode) -> String {
    match mode {
        Mode::Off => "off, the title's own bias".into(),
        Mode::Auto => "auto, log2(render/display) - 1 with DLSS, else 0".into(),
        Mode::AutoSoft => "auto-soft, log2(render/display) with DLSS, else 0".into(),
        Mode::Offset(v) => format!("offset {v:+.3}"),
    }
}

/// The offset to add for `mode`, given the scene's width over the display's (`None`: no DLSS upscale yet). Always
/// finite.
fn offset(mode: Mode, ratio: Option<f32>) -> f32 {
    let log = |ratio: Option<f32>| ratio.filter(|r| r.is_finite() && *r > 0.0).map(f32::log2);
    let v = match mode {
        Mode::Off => 0.0,
        Mode::Auto => log(ratio).map_or(0.0, |l| l - 1.0),
        Mode::AutoSoft => log(ratio).unwrap_or(0.0),
        Mode::Offset(v) => v,
    };
    if v.is_finite() {
        v.clamp(-MAX_OFFSET, MAX_OFFSET)
    } else {
        0.0
    }
}

/// What became of one sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Changed,
    /// The offset was 0 or the sum clamped back to the same bias.
    Same,
    Comparison,
    Reduction,
    FlatLod,
    Point,
}

/// `desc` with `offset` added to its bias, or as it was when it is one of the kinds kept.
fn apply(mut desc: D3D12_SAMPLER_DESC, offset: f32) -> (D3D12_SAMPLER_DESC, Verdict) {
    let filter = desc.Filter.0;
    let reduction = (filter >> 7) & 3;
    let verdict = if reduction == 1 || desc.ComparisonFunc != D3D12_COMPARISON_FUNC_NEVER {
        Verdict::Comparison
    } else if reduction != 0 {
        Verdict::Reduction
    } else if desc.MinLOD >= desc.MaxLOD {
        Verdict::FlatLod
    } else if filter & 0x40 == 0 && filter & 0x14 == 0 {
        // Neither minification nor magnification is linear, and it is not anisotropic.
        Verdict::Point
    } else {
        let bias = if desc.MipLODBias.is_nan() {
            0.0
        } else {
            desc.MipLODBias
        };
        let new = (bias + offset).clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
        if new == desc.MipLODBias {
            Verdict::Same
        } else {
            desc.MipLODBias = new;
            Verdict::Changed
        }
    };
    (desc, verdict)
}

/// Bucket edges of the title's own biases (upper bounds, the last open).
const EDGES: [f32; 6] = [-1.0, -0.5, -0.01, 0.01, 0.5, 1.0];
const LABELS: [&str; 7] = ["<-1", "-1..-0.5", "-0.5..0", "0", "0..0.5", "0.5..1", ">1"];

#[derive(Default)]
struct Stats {
    first: Option<Instant>,
    announced: bool,
    summarised: bool,
    total: u64,
    buckets: [u64; 7],
    changed: u64,
    same: u64,
    kept: [u64; 4],
}

impl Stats {
    fn add(&mut self, own: f32, verdict: Verdict) {
        self.total += 1;
        let own = if own.is_nan() { 0.0 } else { own };
        self.buckets[EDGES.iter().position(|&e| own < e).unwrap_or(EDGES.len())] += 1;
        match verdict {
            Verdict::Changed => self.changed += 1,
            Verdict::Same => self.same += 1,
            Verdict::Comparison => self.kept[0] += 1,
            Verdict::Reduction => self.kept[1] += 1,
            Verdict::FlatLod => self.kept[2] += 1,
            Verdict::Point => self.kept[3] += 1,
        }
    }

    fn summary(&self) -> String {
        let hist = LABELS
            .iter()
            .zip(self.buckets)
            .map(|(l, n)| format!("{l}: {n}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "LEONIDA_MIP_BIAS: {} samplers; the title's own biases {hist}; changed {}, unchanged by the sum {}, kept: comparison {}, min/max {}, flat LOD range {}, point {}",
            self.total,
            self.changed,
            self.same,
            self.kept[0],
            self.kept[1],
            self.kept[2],
            self.kept[3]
        )
    }
}

fn stats() -> &'static Mutex<Stats> {
    static STATS: OnceLock<Mutex<Stats>> = OnceLock::new();
    STATS.get_or_init(Mutex::default)
}

/// The sampler the title made, with the switch's offset on its bias. Off (the default): `desc` as it came, at the
/// cost of one `OnceLock` read.
pub(crate) fn adjust(desc: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    let mode = mode();
    if mode == Mode::Off {
        return desc;
    }
    adjust_with(mode, render_ratio(), desc, stats())
}

/// [`adjust`] for a mode that is on, with its ratio and its statistics. Once the summary is logged nothing more is
/// counted (the 30 s are looked at when a sampler is made, not by a timer).
fn adjust_with(
    mode: Mode,
    ratio: Option<f32>,
    desc: D3D12_SAMPLER_DESC,
    stats: &Mutex<Stats>,
) -> D3D12_SAMPLER_DESC {
    let (out, verdict) = apply(desc, offset(mode, ratio));
    let mut stats = stats.lock().unwrap_or_else(|e| e.into_inner());
    if stats.summarised {
        return out;
    }
    let first = *stats.first.get_or_insert_with(Instant::now);
    if !stats.announced {
        stats.announced = true;
        tracing::info!(
            "LEONIDA_MIP_BIAS: {}; offset now {:+.3} (render/display {})",
            describe(mode),
            offset(mode, ratio),
            ratio.map_or("n/a, no DLSS upscale yet".to_string(), |r| format!(
                "{r:.3}"
            ))
        );
    }
    stats.add(desc.MipLODBias, verdict);
    if !stats.summarised && (stats.total >= SUMMARY_SAMPLERS || first.elapsed() >= SUMMARY_AFTER) {
        stats.summarised = true;
        tracing::info!("{}", stats.summary());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(words: impl FnOnce(&mut [u32; 27])) -> D3D12_SAMPLER_DESC {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear
        w[2] = 1;
        w[3] = 2; // linear mips
        w[10] = 1000.0f32.to_bits();
        words(&mut w);
        crate::sampler::console(&w, true)
    }

    #[test]
    fn the_switch_parses() {
        assert_eq!(parse(""), Mode::Off);
        assert_eq!(parse("0"), Mode::Off);
        assert_eq!(parse("nonsense"), Mode::Off);
        assert_eq!(parse("NaN"), Mode::Off);
        assert_eq!(parse("inf"), Mode::Off);
        assert_eq!(parse("1"), Mode::Auto);
        assert_eq!(parse(" auto "), Mode::Auto);
        assert_eq!(parse("AUTO-SOFT"), Mode::AutoSoft);
        assert_eq!(parse("-1.5"), Mode::Offset(-1.5));
        assert_eq!(parse("0.5"), Mode::Offset(0.5));
        // `1` alone is the on switch; a +1 offset is `1.0`.
        assert_eq!(parse("1.0"), Mode::Offset(1.0));
        assert_eq!(parse("-99"), Mode::Offset(-MAX_OFFSET));
    }

    #[test]
    fn the_offsets_follow_the_guide() {
        let close = |a: f32, b: f32| (a - b).abs() < 1e-3;
        let r = |render: f32, display: f32| Some(render / display);
        assert!(close(offset(Mode::Auto, r(720.0, 1080.0)), -1.585));
        assert!(close(offset(Mode::Auto, r(720.0, 1440.0)), -2.0));
        assert!(close(offset(Mode::Auto, r(720.0, 2160.0)), -2.585));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 1080.0)), -0.585));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 1440.0)), -1.0));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 2160.0)), -1.585));
        // Native resolution: log2(1) - 1.
        assert!(close(offset(Mode::Auto, Some(1.0)), -1.0));
        // Without a DLSS upscale, or an unusable ratio: nothing.
        for ratio in [
            None,
            Some(0.0),
            Some(-1.0),
            Some(f32::NAN),
            Some(f32::INFINITY),
        ] {
            assert_eq!(offset(Mode::Auto, ratio), 0.0, "{ratio:?}");
            assert_eq!(offset(Mode::AutoSoft, ratio), 0.0, "{ratio:?}");
        }
        assert_eq!(offset(Mode::Offset(0.5), None), 0.5);
        assert_eq!(offset(Mode::Offset(f32::NAN), None), 0.0);
        assert_eq!(offset(Mode::Off, r(720.0, 1080.0)), 0.0);
    }

    #[test]
    fn the_offset_adds_to_the_titles_bias_and_clamps() {
        let own = desc(|w| w[11] = (-0.5f32).to_bits());
        let (d, v) = apply(own, -1.5);
        assert_eq!((d.MipLODBias, v), (-2.0, Verdict::Changed));
        // Everything else is as it was.
        let mut back = d;
        back.MipLODBias = own.MipLODBias;
        assert_eq!(format!("{back:?}"), format!("{own:?}"));
        let (d, _) = apply(own, -100.0);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
        let (d, _) = apply(own, 100.0);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        let (d, v) = apply(own, 0.0);
        assert_eq!((d.MipLODBias, v), (-0.5, Verdict::Same));
        // A bias already at the end the offset pushes towards stays.
        let at_min = desc(|w| w[11] = (-16.0f32).to_bits());
        assert_eq!(apply(at_min, -1.0).1, Verdict::Same);
    }

    #[test]
    fn the_kinds_kept_keep_the_titles_bias() {
        let bias = 0.25f32.to_bits();
        let kept = |d: D3D12_SAMPLER_DESC, why: Verdict| {
            let (out, v) = apply(d, -2.0);
            assert_eq!(v, why);
            assert_eq!(out.MipLODBias, 0.25);
        };
        kept(desc(|w| (w[11], w[16]) = (bias, 4)), Verdict::Comparison);
        kept(desc(|w| (w[11], w[5]) = (bias, 1)), Verdict::Reduction);
        kept(desc(|w| (w[11], w[5]) = (bias, 2)), Verdict::Reduction);
        kept(desc(|w| (w[11], w[3]) = (bias, 0)), Verdict::FlatLod);
        kept(
            desc(|w| (w[11], w[9], w[10]) = (bias, 3.0f32.to_bits(), 3.0f32.to_bits())),
            Verdict::FlatLod,
        );
        kept(desc(|w| (w[11], w[1], w[2]) = (bias, 0, 0)), Verdict::Point);
        // Point magnification alone, or anisotropic, are biased.
        assert_eq!(
            apply(desc(|w| (w[11], w[1], w[2]) = (bias, 0, 1)), -2.0).1,
            Verdict::Changed
        );
        assert_eq!(
            apply(desc(|w| (w[11], w[1], w[2], w[13]) = (bias, 3, 3, 8)), -2.0).1,
            Verdict::Changed
        );
    }

    /// Off (the default) hands the description back as it came.
    #[test]
    fn unset_leaves_the_descriptor_alone() {
        if mode() != Mode::Off {
            return; // the environment sets it
        }
        for d in [
            desc(|w| w[11] = (-0.75f32).to_bits()),
            desc(|w| w[16] = 4),
            desc(|w| w[3] = 0),
        ] {
            assert_eq!(format!("{:?}", adjust(d)), format!("{d:?}"));
        }
        assert_eq!(stats().lock().unwrap_or_else(|e| e.into_inner()).total, 0);
    }

    /// A mode that is on: the offset is added, the first sampler announces, the summary comes once after 256
    /// samplers and counting stops with it.
    #[test]
    fn a_mode_that_is_on_changes_counts_and_stops_counting() {
        let stats = Mutex::default();
        let own = desc(|w| w[11] = (-0.5f32).to_bits());
        assert_eq!(
            adjust_with(Mode::Auto, Some(0.5), own, &stats).MipLODBias,
            -2.5
        );
        // No DLSS upscale yet: the title's bias, counted as unchanged by the sum.
        assert_eq!(adjust_with(Mode::Auto, None, own, &stats).MipLODBias, -0.5);
        for _ in 2..SUMMARY_SAMPLERS {
            adjust_with(Mode::Offset(-1.0), None, own, &stats);
        }
        {
            let s = stats.lock().unwrap();
            assert!(s.announced && s.summarised);
            assert_eq!(
                (s.total, s.changed, s.same),
                (SUMMARY_SAMPLERS, SUMMARY_SAMPLERS - 1, 1)
            );
        }
        adjust_with(Mode::Offset(-1.0), None, own, &stats);
        assert_eq!(stats.lock().unwrap().total, SUMMARY_SAMPLERS);
    }

    #[test]
    fn an_upscale_sets_the_ratio() {
        // (Only this test writes it.)
        note_upscale(0, 1920);
        note_upscale(1280, 0);
        note_upscale(1280, 2560);
        assert_eq!(render_ratio(), Some(0.5));
        assert!((offset(Mode::Auto, render_ratio()) + 2.0).abs() < 1e-3);
    }

    #[test]
    fn the_histogram_buckets_the_titles_biases() {
        let mut s = Stats::default();
        for (own, v) in [
            (-2.0, Verdict::Changed),
            (-1.0, Verdict::Changed),
            (0.0, Verdict::Same),
            (0.0, Verdict::Point),
            (0.4, Verdict::Comparison),
            (7.0, Verdict::Reduction),
            (f32::NAN, Verdict::FlatLod),
        ] {
            s.add(own, v);
        }
        assert_eq!(s.buckets, [1, 1, 0, 3, 1, 0, 1]);
        assert_eq!(
            (s.total, s.changed, s.same, s.kept),
            (7, 2, 1, [1, 1, 1, 1])
        );
        assert!(s.summary().contains("7 samplers"));
    }
}

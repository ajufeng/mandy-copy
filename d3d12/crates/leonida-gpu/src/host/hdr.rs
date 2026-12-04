//! Leonida: HDR10 output, off by default (`LEONIDA_HDR=1`).
//!
//! With it on and Windows HDR on for the display, the title is told HDR is enabled
//! (`XDisplayTryEnableHdrMode` in leonida-hle's `display.rs`, with the display's luminance from
//! `IDXGIOutput6::GetDesc1`); it then tone-maps itself and presents its scene as an HDR10 plane (colour
//! space 12, PQ and BT.2020) under an SDR interface plane (colour space 0). Nothing here tone-maps: the swap chain
//! is tagged with the scene's colour space (`SetColorSpace1`), the composer (`crate::compose`) lays the SDR
//! interface over the PQ scene at paper white (`LEONIDA_HDR_PAPER_WHITE`), and the F1 and F3 text is written in
//! PQ at paper white too. With the switch off, or the display not in HDR, nothing of this runs: the title is told
//! SDR as before, and on a display without HDR one log line says why.
//!
//! Ported from TrustNo1/Darner (GPL-3.0-or-later), `crates/darner-gpu/src/host/hdr.rs`: CodeFloe PR #174 by
//! Robbie Groenewoudt (dutchmega), merged as 0256f5786 by trustno1-coder, and 45faf75ff (trustno1-coder: a card
//! with no display of its own asks the displays of every card). Adapted to this tree: the plane order and format
//! choice are pure functions with tests, the switch names are `LEONIDA_*`, and Darner's F1 display probe
//! (`DisplayConfigGetDeviceInfo`) is left out.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

/// `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`: HDR10 (PQ, BT.2020).
pub(crate) const SPACE_PQ: u32 = 12;
/// `DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709`: scRGB (linear, BT.709).
pub(crate) const SPACE_SCRGB: u32 = 1;

/// Whether HDR output is asked for (`LEONIDA_HDR=1`; off by default). Read once.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("LEONIDA_HDR"))
}

/// The swap chain shows an HDR colour space now (PQ or scRGB).
static ACTIVE: AtomicBool = AtomicBool::new(false);

pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// The colour space of the scene plane the title presented last (`u32::MAX`: none read).
static PLANE_SPACE: AtomicU32 = AtomicU32::new(u32::MAX);

pub(crate) fn set_plane_color_space(space: Option<u32>) {
    PLANE_SPACE.store(space.unwrap_or(u32::MAX), Ordering::Relaxed);
}

/// The colour space of the scene plane presented last, if the title gave one.
pub(crate) fn scene_color_space() -> Option<u32> {
    Some(PLANE_SPACE.load(Ordering::Relaxed)).filter(|&c| c != u32::MAX)
}

/// Whether a plane's colour space is an HDR one (PQ or scRGB).
pub(crate) fn is_hdr_space(space: Option<u32>) -> bool {
    matches!(space, Some(SPACE_PQ | SPACE_SCRGB))
}

/// Paper white from `LEONIDA_HDR_PAPER_WHITE`: nits, 80 to 500, 150 when unset or not a number.
fn paper_white_from(value: Option<&str>) -> f32 {
    value
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(150.0)
        .clamp(80.0, 500.0)
}

/// How bright SDR content (the title's interface plane, the F1 and F3 text) is shown on an HDR output, in nits
/// (`LEONIDA_HDR_PAPER_WHITE`, 80 to 500, default 150).
pub(crate) fn paper_white() -> f32 {
    static NITS: OnceLock<f32> = OnceLock::new();
    *NITS.get_or_init(|| paper_white_from(std::env::var("LEONIDA_HDR_PAPER_WHITE").ok().as_deref()))
}

/// The peak the title is told, from `LEONIDA_HDR_MAX_NITS` (200 to 10000); none when unset or not a number.
fn max_nits_from(value: Option<&str>) -> Option<f32> {
    value
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|n| n.clamp(200.0, 10_000.0))
}

/// What DXGI says of a display: its colour space and luminance (`DXGI_OUTPUT_DESC1`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Display {
    color_space: u32,
    min: f32,
    max: f32,
    max_full: f32,
}

/// The luminance `[min, max, max_full_frame]` the title is told for `display`, or why it renders SDR: only a
/// display Windows shows in HDR (PQ, BT.2020) gets HDR. Values DXGI leaves at zero or nonsense get stand-ins
/// (0.001, 1000, the peak); `max_override` (`LEONIDA_HDR_MAX_NITS`) sets the peak and caps the full-frame value.
fn luminance(display: Display, max_override: Option<f32>) -> Result<[f32; 3], &'static str> {
    if display.color_space != SPACE_PQ {
        return Err("Windows HDR is off for this display (or it cannot do HDR)");
    }
    let min = if display.min > 0.0 && display.min.is_finite() { display.min } else { 0.001 };
    let mut max = if display.max > 100.0 && display.max.is_finite() { display.max } else { 1000.0 };
    let mut max_full = if display.max_full > 100.0 && display.max_full.is_finite() { display.max_full } else { max };
    if let Some(n) = max_override {
        max = n;
        max_full = max_full.min(n);
    }
    Ok([min, max, max_full])
}

/// The display's luminance `[min, max, max_full_frame]` in nits when `LEONIDA_HDR=1` and Windows shows the
/// display in HDR; `None` otherwise (the title renders SDR). Asked once: with the switch off, never.
pub(crate) fn display_info() -> Option<[f32; 3]> {
    static INFO: OnceLock<Option<[f32; 3]>> = OnceLock::new();
    *INFO.get_or_init(|| {
        if !enabled() {
            return None;
        }
        let Some(output) = display() else {
            tracing::warn!("HDR (LEONIDA_HDR=1): no display could be asked about HDR; SDR output");
            return None;
        };
        match luminance(output, max_nits_from(std::env::var("LEONIDA_HDR_MAX_NITS").ok().as_deref())) {
            Ok(info) => {
                tracing::info!(
                    min_nits = info[0],
                    max_nits = info[1],
                    max_full_frame_nits = info[2],
                    display_max_nits = output.max,
                    paper_white = paper_white(),
                    "HDR (LEONIDA_HDR=1): Windows HDR is on for the display; the title renders HDR10"
                );
                Some(info)
            }
            Err(why) => {
                tracing::warn!(
                    color_space = output.color_space,
                    max_nits = output.max,
                    "HDR (LEONIDA_HDR=1): {why}; SDR output. Turn on HDR in Windows (Settings > Display) to use it"
                );
                None
            }
        }
    })
}

/// Which display to go by: the first of our own card's, else (the monitor on the processor's graphics, or a
/// laptop's hybrid graphics) the first in HDR of every card's, else the first. `own` and `hdr` per display.
fn pick_display(displays: &[(bool, bool)]) -> Option<usize> {
    displays
        .iter()
        .position(|&(own, _)| own)
        .or_else(|| displays.iter().position(|&(_, hdr)| hdr))
        .or((!displays.is_empty()).then_some(0))
}

/// The display to go by ([`pick_display`]), from every card's outputs.
fn display() -> Option<Display> {
    let own = super::host()
        .and_then(|h| h.adapter.as_ref())
        // SAFETY: a live adapter.
        .and_then(|a| unsafe { a.GetDesc1() }.ok())
        .map(|d| (d.AdapterLuid.LowPart, d.AdapterLuid.HighPart));
    // SAFETY: plain DXGI queries on objects made here.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let mut found = Vec::new();
        for a in 0.. {
            let Ok(adapter) = factory.EnumAdapters1(a) else { break };
            let luid = adapter.GetDesc1().ok().map(|d| (d.AdapterLuid.LowPart, d.AdapterLuid.HighPart));
            for o in 0.. {
                let Ok(output) = adapter.EnumOutputs(o) else { break };
                let Some(d) = output.cast::<IDXGIOutput6>().ok().and_then(|o| o.GetDesc1().ok()) else { continue };
                found.push((
                    own.is_some() && luid == own,
                    Display {
                        color_space: d.ColorSpace.0 as u32,
                        min: d.MinLuminance,
                        max: d.MaxLuminance,
                        max_full: d.MaxFullFrameLuminance,
                    },
                ));
            }
        }
        let flags: Vec<(bool, bool)> = found.iter().map(|(own, d)| (*own, d.color_space == SPACE_PQ)).collect();
        let at = pick_display(&flags)?;
        if own.is_some() && !found[at].0 {
            tracing::info!(displays = found.len(), "HDR: the card we draw on has no display of its own; asked the displays of every card");
        }
        Some(found[at].1)
    }
}

/// The plane indices shown as `[scene, interface]` from the two planes' colour spaces. With HDR on the title
/// passes its interface first (SDR) and the HDR scene second; the scene goes under the interface.
pub(crate) fn plane_order(spaces: [Option<u32>; 2]) -> [usize; 2] {
    if is_hdr_space(spaces[1]) && !is_hdr_space(spaces[0]) { [1, 0] } else { [0, 1] }
}

/// The format two planes are composed into when the scene plane is in an HDR colour space and the display is in
/// HDR: HDR10 for PQ, half floats for scRGB. `None`: as without HDR (`planes_format` in host.rs).
pub(crate) fn planes_format(hdr_display: bool, scene_space: Option<u32>) -> Option<DXGI_FORMAT> {
    if !hdr_display {
        return None;
    }
    match scene_space {
        Some(SPACE_PQ) => Some(DXGI_FORMAT_R10G10B10A2_UNORM),
        Some(SPACE_SCRGB) => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        _ => None,
    }
}

/// The colour space for a swap chain of `format` showing a plane in `plane_space`: HDR10 or scRGB only on a
/// display in HDR (`hdr_display`); an untagged 10-bit or float buffer counts as the scene's, an SDR-tagged
/// plane (0) never does.
fn target_color_space(hdr_display: bool, format: DXGI_FORMAT, plane_space: Option<u32>) -> DXGI_COLOR_SPACE_TYPE {
    if !hdr_display {
        return DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    }
    let untagged_hdr = |f: DXGI_FORMAT| format == f && plane_space != Some(0) && plane_space.is_none_or(|c| !is_hdr_space(Some(c)));
    if plane_space == Some(SPACE_PQ) && format == DXGI_FORMAT_R10G10B10A2_UNORM
        || untagged_hdr(DXGI_FORMAT_R10G10B10A2_UNORM)
    {
        DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
    } else if plane_space == Some(SPACE_SCRGB) && format == DXGI_FORMAT_R16G16B16A16_FLOAT
        || untagged_hdr(DXGI_FORMAT_R16G16B16A16_FLOAT)
    {
        DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709
    } else {
        DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
    }
}

/// The colour space a new (or rebuilt) swap chain is in: SDR, and no HDR shown until one is set on it.
pub(super) fn new_swap_chain() -> DXGI_COLOR_SPACE_TYPE {
    ACTIVE.store(false, Ordering::Relaxed);
    DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709
}

/// Sets the colour space of `swap_chain` (of `format`, now in `current`) for the scene plane presented last,
/// when it differs. Only called with `LEONIDA_HDR=1`.
pub(super) fn show_color_space(swap_chain: &IDXGISwapChain3, current: &mut DXGI_COLOR_SPACE_TYPE, format: DXGI_FORMAT, frame: u64) {
    let plane = scene_color_space();
    let want = target_color_space(display_info().is_some(), format, plane);
    if *current == want {
        return;
    }
    static SEEN: AtomicU64 = AtomicU64::new(u64::MAX);
    let key = (u64::from(format.0 as u32) << 32) | u64::from(plane.unwrap_or(u32::MAX));
    if SEEN.swap(key, Ordering::Relaxed) != key {
        tracing::info!(format = format.0, plane_color_space = ?plane, "HDR: the scene plane's colour space");
    }
    // SAFETY: our live swap chain.
    let support = unsafe { swap_chain.CheckColorSpaceSupport(want) }.unwrap_or(0);
    // SAFETY: as above.
    match unsafe { swap_chain.SetColorSpace1(want) } {
        Ok(()) => {
            ACTIVE.store(
                want == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 || want == DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
                Ordering::Relaxed,
            );
            tracing::info!(color_space = want.0, format = format.0, support, frame, "HDR: swap chain colour space set");
            *current = want;
        }
        Err(e) => {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(error = %e, color_space = want.0, format = format.0, support, frame,
                    "HDR: the swap chain refused the colour space (asked again at each present, said once)");
            }
        }
    }
}

// SMPTE ST 2084 (PQ), its constants as the standard gives them.
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;

/// Linear BT.709 to linear BT.2020 (ITU-R BT.2087), rows applied to the column (r, g, b). The composer's shader
/// carries the same seven digits (`the_shaders_carry_the_same_numbers`).
pub(crate) const P709_TO_P2020: [[f64; 3]; 3] = [
    [0.6274039, 0.3292830, 0.0433131],
    [0.0690973, 0.9195404, 0.0113623],
    [0.0163914, 0.0880133, 0.8955953],
];

/// The PQ signal (0 to 1) for `nits` (0 to 10000): ST 2084's inverse EOTF. NaN counts as 0.
pub(crate) fn pq_encode(nits: f64) -> f64 {
    let y = if nits.is_finite() { nits.clamp(0.0, 10_000.0) / 10_000.0 } else { 0.0 };
    let p = y.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p)).powf(PQ_M2)
}

/// An 8-bit SDR colour (gamma 2.2, BT.709) as an R10G10B10A2 word on an HDR10 output: BT.2020 in PQ, its white
/// at `white` nits.
pub(crate) fn pq_word(rgb: [u8; 3], white: f32) -> u32 {
    let linear = rgb.map(|c| (f64::from(c) / 255.0).powf(2.2));
    let [r, g, b] = P709_TO_P2020.map(|row| {
        let l = row[0] * linear[0] + row[1] * linear[1] + row[2] * linear[2];
        (pq_encode(l * f64::from(white)) * 1023.0).round() as u32
    });
    r | g << 10 | b << 20 | 3 << 30
}

/// The bytes of a white R10G10B10A2 pixel on an HDR10 output: PQ at paper white (a full code would be 10000 nits).
pub(crate) fn pq_white() -> &'static [u8] {
    static WHITE: OnceLock<[u8; 4]> = OnceLock::new();
    WHITE.get_or_init(|| pq_word([255; 3], paper_white()).to_le_bytes())
}

/// The HLSL of the PQ curve and the gamut matrix, for the shaders that write an HDR10 buffer.
pub(crate) const HLSL: &str = r#"
// SMPTE ST 2084 (PQ) and linear BT.709 to BT.2020 (crate::host::hdr).
static const float PQ_M1 = 0.1593017578125, PQ_M2 = 78.84375;
static const float PQ_C1 = 0.8359375, PQ_C2 = 18.8515625, PQ_C3 = 18.6875;
static const float3x3 BT709_TO_BT2020 = {
    0.6274039, 0.3292830, 0.0433131,
    0.0690973, 0.9195404, 0.0113623,
    0.0163914, 0.0880133, 0.8955953,
};
// A PQ signal to linear light as a fraction of 10000 nits, and back.
float3 pq_to_linear(float3 n) {
    float3 p = pow(saturate(n), 1.0 / PQ_M2);
    return pow(max(p - PQ_C1, 0) / (PQ_C2 - PQ_C3 * p), 1.0 / PQ_M1);
}
float3 linear_to_pq(float3 l) {
    float3 p = pow(saturate(l), PQ_M1);
    return pow((PQ_C1 + PQ_C2 * p) / (1 + PQ_C3 * p), PQ_M2);
}
// An SDR colour (gamma 2.2, BT.709, 0 to 1) as linear BT.2020 at `white` nits, a fraction of 10000.
float3 sdr_to_linear2020(float3 c, float white) {
    return mul(BT709_TO_BT2020, pow(saturate(c), 2.2)) * (white / 10000.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_ends_order_and_bad_input() {
        assert!(pq_encode(0.0) < 1e-5);
        assert!((pq_encode(10_000.0) - 1.0).abs() < 1e-9);
        let mut last = -1.0;
        for n in [0.0, 0.1, 1.0, 80.0, 203.0, 1000.0, 4000.0, 10_000.0] {
            let v = pq_encode(n);
            assert!(v > last, "{n} nits");
            last = v;
        }
        assert_eq!(pq_encode(f64::NAN), pq_encode(0.0));
        assert_eq!(pq_encode(-5.0), pq_encode(0.0));
        assert_eq!(pq_encode(20_000.0), pq_encode(10_000.0));
    }

    /// ST 2084's reference values: nits and the full-range 10-bit code.
    #[test]
    fn pq_matches_st_2084() {
        for (nits, code) in [(80.0, 497), (100.0, 520), (203.0, 594), (400.0, 668), (1000.0, 769), (10_000.0, 1023)] {
            assert_eq!((pq_encode(nits) * 1023.0).round() as u32, code, "{nits} nits");
        }
        assert!((pq_encode(100.0) - 0.508078).abs() < 2e-6);
        assert!((pq_encode(1000.0) - 0.751827).abs() < 2e-6);
    }

    #[test]
    fn text_white_is_paper_white_and_black_is_black() {
        let white = pq_word([255, 255, 255], 203.0);
        assert_eq!(white >> 30, 3);
        for channel in [white & 1023, (white >> 10) & 1023, (white >> 20) & 1023] {
            assert_eq!(channel, 594);
        }
        assert_eq!(pq_word([0, 0, 0], 203.0), 3 << 30);
    }

    const XY_709: [[f64; 2]; 3] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]];
    const XY_2020: [[f64; 2]; 3] = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]];
    const XY_D65: [f64; 2] = [0.3127, 0.3290];
    type M3 = [[f64; 3]; 3];

    fn product(a: &M3, b: &M3) -> M3 {
        std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
    }

    fn inverse(m: &M3) -> M3 {
        let [[a, b, c], [d, e, f], [g, h, i]] = *m;
        let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
        [
            [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
        ]
    }

    /// Linear RGB of these primaries to CIE XYZ, D65 white at Y = 1.
    fn rgb_to_xyz(primaries: &[[f64; 2]; 3]) -> M3 {
        let xyz = |[x, y]: [f64; 2]| [x / y, 1.0, (1.0 - x - y) / y];
        let columns = primaries.map(xyz);
        let unscaled: M3 = std::array::from_fn(|r| std::array::from_fn(|c| columns[c][r]));
        let white = xyz(XY_D65);
        let inv = inverse(&unscaled);
        let scale: [f64; 3] = std::array::from_fn(|r| (0..3).map(|c| inv[r][c] * white[c]).sum());
        std::array::from_fn(|r| std::array::from_fn(|c| unscaled[r][c] * scale[c]))
    }

    #[test]
    fn the_gamut_matrix_follows_from_the_primaries() {
        let derived = product(&inverse(&rgb_to_xyz(&XY_2020)), &rgb_to_xyz(&XY_709));
        for r in 0..3 {
            for c in 0..3 {
                assert!((derived[r][c] - P709_TO_P2020[r][c]).abs() < 5e-7, "[{r}][{c}]");
            }
            assert!((P709_TO_P2020[r].iter().sum::<f64>() - 1.0).abs() < 1e-6, "white stays white");
        }
    }

    /// The HLSL carries the matrix's seven digits and the curve's constants.
    #[test]
    fn the_shaders_carry_the_same_numbers() {
        for row in P709_TO_P2020.map(|row| row.map(|v| format!("{v:.7}")).join(", ")) {
            assert!(HLSL.contains(row.as_str()), "lost the matrix row {row}");
        }
        for (name, value) in [("PQ_M1", PQ_M1), ("PQ_M2", PQ_M2), ("PQ_C1", PQ_C1), ("PQ_C2", PQ_C2), ("PQ_C3", PQ_C3)] {
            assert!(HLSL.contains(&format!("{name} = {value}")), "lost {name} = {value}");
        }
    }

    #[test]
    fn paper_white_is_clamped_and_defaults_to_150() {
        assert_eq!(paper_white_from(None), 150.0);
        assert_eq!(paper_white_from(Some("")), 150.0);
        assert_eq!(paper_white_from(Some("bright")), 150.0);
        assert_eq!(paper_white_from(Some("NaN")), 150.0);
        assert_eq!(paper_white_from(Some(" 203 ")), 203.0);
        assert_eq!(paper_white_from(Some("10")), 80.0);
        assert_eq!(paper_white_from(Some("4000")), 500.0);
        assert_eq!(paper_white_from(Some("inf")), 150.0);
    }

    #[test]
    fn max_nits_override_is_clamped() {
        assert_eq!(max_nits_from(None), None);
        assert_eq!(max_nits_from(Some("x")), None);
        assert_eq!(max_nits_from(Some("600")), Some(600.0));
        assert_eq!(max_nits_from(Some("50")), Some(200.0));
        assert_eq!(max_nits_from(Some("99999")), Some(10_000.0));
    }

    const HDR_DISPLAY: Display = Display { color_space: SPACE_PQ, min: 0.05, max: 1000.0, max_full: 600.0 };

    /// A display Windows shows in SDR (this PC's laptop panel: G22 P709, 270 nits) falls back to SDR.
    #[test]
    fn a_display_without_windows_hdr_falls_back_to_sdr() {
        let laptop = Display { color_space: 0, min: 0.5, max: 270.0, max_full: 270.0 };
        assert!(luminance(laptop, None).is_err());
        assert!(luminance(laptop, Some(1000.0)).is_err(), "the override does not turn HDR on");
        // Colour management on an SDR display (G22, BT.2020) is not HDR either.
        assert!(luminance(Display { color_space: 3, ..laptop }, None).is_err());
    }

    #[test]
    fn a_display_in_hdr_tells_its_luminance() {
        assert_eq!(luminance(HDR_DISPLAY, None), Ok([0.05, 1000.0, 600.0]));
        assert_eq!(luminance(HDR_DISPLAY, Some(400.0)), Ok([0.05, 400.0, 400.0]));
        assert_eq!(luminance(HDR_DISPLAY, Some(1500.0)), Ok([0.05, 1500.0, 600.0]));
        // DXGI's zeros get stand-ins.
        let blank = Display { color_space: SPACE_PQ, min: 0.0, max: 0.0, max_full: f32::NAN };
        assert_eq!(luminance(blank, None), Ok([0.001, 1000.0, 1000.0]));
    }

    #[test]
    fn our_cards_display_first_then_one_in_hdr_then_the_first() {
        assert_eq!(pick_display(&[(false, true), (true, false)]), Some(1));
        assert_eq!(pick_display(&[(false, false), (false, true), (false, true)]), Some(1));
        assert_eq!(pick_display(&[(false, false), (false, false)]), Some(0));
        assert_eq!(pick_display(&[]), None);
    }

    #[test]
    fn the_hdr_scene_goes_under_the_sdr_interface() {
        assert_eq!(plane_order([Some(0), Some(SPACE_PQ)]), [1, 0]);
        assert_eq!(plane_order([None, Some(SPACE_SCRGB)]), [1, 0]);
        assert_eq!(plane_order([Some(SPACE_PQ), Some(0)]), [0, 1]);
        assert_eq!(plane_order([Some(0), Some(0)]), [0, 1]);
        assert_eq!(plane_order([None, None]), [0, 1]);
        assert_eq!(plane_order([Some(SPACE_PQ), Some(SPACE_PQ)]), [0, 1]);
    }

    #[test]
    fn the_composed_format_follows_the_scene_on_an_hdr_display_only() {
        assert_eq!(planes_format(true, Some(SPACE_PQ)), Some(DXGI_FORMAT_R10G10B10A2_UNORM));
        assert_eq!(planes_format(true, Some(SPACE_SCRGB)), Some(DXGI_FORMAT_R16G16B16A16_FLOAT));
        assert_eq!(planes_format(true, Some(0)), None);
        assert_eq!(planes_format(true, None), None);
        assert_eq!(planes_format(false, Some(SPACE_PQ)), None);
    }

    #[test]
    fn the_swap_chain_colour_space_follows_format_and_plane() {
        let (pq, scrgb, sdr) =
            (DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
        let (ten, half, eight) = (DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM);
        // Without an HDR display: SDR whatever the title says.
        for (format, plane) in [(ten, Some(SPACE_PQ)), (half, Some(SPACE_SCRGB)), (ten, None), (eight, None)] {
            assert_eq!(target_color_space(false, format, plane), sdr);
        }
        assert_eq!(target_color_space(true, ten, Some(SPACE_PQ)), pq);
        assert_eq!(target_color_space(true, ten, None), pq, "an untagged HDR10 buffer");
        assert_eq!(target_color_space(true, half, Some(SPACE_SCRGB)), scrgb);
        assert_eq!(target_color_space(true, half, None), scrgb, "an untagged float buffer");
        // An SDR-tagged plane stays SDR in any buffer; 8 bits are never HDR.
        assert_eq!(target_color_space(true, ten, Some(0)), sdr);
        assert_eq!(target_color_space(true, half, Some(0)), sdr);
        assert_eq!(target_color_space(true, eight, Some(SPACE_PQ)), sdr);
        assert_eq!(target_color_space(true, eight, None), sdr);
        // A PQ plane in a float buffer (or scRGB in 10 bits) is not tagged with the other's space.
        assert_eq!(target_color_space(true, half, Some(SPACE_PQ)), sdr);
        assert_eq!(target_color_space(true, ten, Some(SPACE_SCRGB)), sdr);
    }

    #[test]
    fn off_by_default() {
        if std::env::var_os("LEONIDA_HDR").is_none() {
            assert!(!enabled());
            assert_eq!(display_info(), None);
            assert!(!active());
        }
    }
}

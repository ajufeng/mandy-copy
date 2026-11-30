//! What the panel says, as rows of pieces (plain data, no pixels).
//!
//! The frame rate alone is one row: the frames shown a second, large. The
//! simple mode has up to five:
//! - the frames shown a second, large, then finer the frames rendered; with
//!   frame generation at work, the frames shown are the frames rendered
//!   times what Streamline or FSR 3 frame generation reports for each
//!   (`crate::fg::shown_per_frame`, as the `FPS:` line counts them), and the
//!   frames generated a second are computed as the difference:
//!   `120 FPS  60.0 RENDERED +60.0 FG` (where that does not fit, `+60.0`
//!   goes after `FG X2` on the state row);
//! - `RENDER 1280X720 -> OUTPUT 1920X1080`: the render size an upscale call
//!   gave ([`render_step`]), else one estimated from the render scale
//!   (`~`), else `?`; and the picture the title presents;
//! - `UPSCALE DLSS | WINDOW 1280X720`: the upscale at work while upscale
//!   calls come, and the window's client area when it shows the picture at
//!   another size (a row only when it has one of them);
//! - `FG X2 | RT ON`: frame generation (`IDLE`: a generator's swap chain
//!   has the presents and generates nothing), and the layer's ray-tracing
//!   structure builder (the F1 menu's RAY TRACING) ON while its stages ran in
//!   the last [`HOLD`] (without it the title's ray-traced passes have
//!   nothing to hit);
//! - `PANEL CPU 20 US/FRAME | 900 US/PAINT`: what the panel costs on the
//!   presenting thread and on its own, `-` until measured.

use std::time::Duration;

use super::state::Upscaled;
use super::{Mode, Size, layout};

/// A colour of the panel, by what it shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tint {
    /// Values.
    White,
    /// Labels and what is secondary.
    Grey,
    /// The sizes: what the title renders, the picture it presents, the window.
    Render,
    Output,
    Window,
    /// States: off, the ray-tracing builder on, frames generated, generation idle.
    Off,
    On,
    Generating,
    Idle,
}

/// One piece of a row.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Piece {
    /// The large frame rate.
    Big(String),
    Text(String, Tint),
    /// A thin upright bar between groups.
    Bar,
    /// An arrow from one size to the next.
    Arrow,
}

pub(super) type Row = Vec<Piece>;

/// The upscale at work, while upscale calls come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Scaler {
    Dlss,
    /// The layer's plain stretch (`crate::stretch`).
    Stretch,
    /// The title's own FidelityFX upscale, the call passed on to it.
    GameFsr,
}

impl Scaler {
    fn label(self) -> &'static str {
        match self {
            Scaler::Dlss => "DLSS",
            Scaler::Stretch => "STRETCH",
            Scaler::GameFsr => "GAME FSR",
        }
    }
}

/// The upscale at work: `fresh` when an upscale call came lately, `last` how it went.
pub(super) fn scaler(fresh: bool, last: Upscaled) -> Option<Scaler> {
    match (fresh, last) {
        (false, _) | (true, Upscaled::None) => None,
        (true, Upscaled::Dlss) => Some(Scaler::Dlss),
        (true, Upscaled::Stretch) => Some(Scaler::Stretch),
        (true, Upscaled::Left) => Some(Scaler::GameFsr),
    }
}

/// A call or a builder stage this recent still counts: a load, a pause or a
/// long frame does not make a row flicker.
pub(super) const HOLD: Duration = Duration::from_secs(3);

/// Whether something last seen `since` ago (never: `None`) still holds.
pub(super) fn recent(since: Option<Duration>) -> bool {
    since.is_some_and(|since| since < HOLD)
}

/// The render size: as an upscale call gave it, estimated, or not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    Size(Size),
    /// Estimated from the render scale asked for.
    About(Size),
    Unknown,
}

impl Step {
    fn text(self) -> String {
        match self {
            Step::Size(size) => size_text(size),
            Step::About(size) => format!("~{}", size_text(size)),
            Step::Unknown => "?".to_owned(),
        }
    }
}

/// `picture` at `scale`, rounded.
pub(super) fn scaled((w, h): Size, scale: f32) -> Size {
    let side = |v: u32| (v as f32 * scale).round() as u32;
    (side(w), side(h))
}

/// The render scale asked for, read as the loader reads it (`leonida-loader`'s
/// `hooks.rs`, `parse_scale`): 0.2 to 1.
pub(super) fn scale_of(text: Option<&str>) -> Option<f32> {
    let v: f32 = text?.trim().parse().ok()?;
    (0.2..=1.0).contains(&v).then_some(v)
}

/// The render size: the one an upscale call at work gave (`render`); else,
/// with a render scale asked for, the presented picture at that scale,
/// estimated; else not known.
pub(super) fn render_step(
    scaler: Option<Scaler>,
    render: Size,
    scale: Option<f32>,
    picture: Size,
) -> Step {
    let known = |s: Size| s.0 > 0 && s.1 > 0;
    match (scaler, scale) {
        (Some(_), _) if known(render) => Step::Size(render),
        (_, Some(scale)) if known(picture) => Step::About(scaled(picture, scale)),
        _ => Step::Unknown,
    }
}

/// Frame generation as the `FPS:` line (`super::super::menu`) counts it:
/// frames shown per frame rendered (`crate::fg::shown_per_frame`, what
/// Streamline or FSR 3 frame generation reports; 1 without generation), and
/// whether a generator's swap chain has the presents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Fg {
    pub(super) presenting: bool,
    pub(super) shown: u32,
}

impl Fg {
    /// Frames shown per frame rendered, as the `FPS:` line multiplies by.
    fn multiplier(self) -> u32 {
        self.shown.max(1)
    }

    fn generating(self) -> bool {
        self.multiplier() > 1
    }

    fn word(self) -> (String, Tint) {
        match (self.generating(), self.presenting) {
            (true, _) => (format!("X{}", self.shown), Tint::Generating),
            (false, true) => ("IDLE".to_owned(), Tint::Idle),
            (false, false) => ("OFF".to_owned(), Tint::Off),
        }
    }
}

/// What the panel costs, in microseconds of the CPU (`None`: not measured yet).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Cost {
    /// A frame, on the thread that presents.
    pub(super) frame: Option<f64>,
    /// A repaint, on the panel's own thread.
    pub(super) paint: Option<f64>,
}

/// The most the cost row says, so that it keeps to the box.
const COST_MOST: (f64, f64) = (999.0, 9990.0);

/// All a mode of the panel shows.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Facts {
    pub(super) mode: Mode,
    /// Frames rendered a second, in tenths (0: none counted yet).
    pub(super) fps_tenths: u32,
    pub(super) fg: Fg,
    pub(super) ray_tracing: bool,
    pub(super) scaler: Option<Scaler>,
    /// What the title renders at, the picture it presents, and the window's
    /// client area (a zero side: minimised or not known).
    pub(super) render: Step,
    pub(super) output: Size,
    pub(super) window: Size,
    pub(super) cost: Cost,
    /// The dots the box is drawn with (`layout::dots`).
    pub(super) dots: (u32, u32),
}

/// Characters across the simple mode's box: its longest rows at their
/// longest (the cost row, `PANEL CPU 999 US/FRAME | 9990 US/PAINT`).
pub(super) const SIMPLE_COLUMNS: u32 = 38;

/// The widest large rate the frame rate alone's box is made for, so that its
/// width does not change with the figure.
const FPS_WIDEST: &str = "9999 FPS";

/// Characters across the box of `mode`, with these dots (body, large).
pub(super) fn columns(mode: Mode, (d, b): (u32, u32)) -> u32 {
    match mode {
        Mode::Fps => (layout::chars(FPS_WIDEST) * b).div_ceil(d.max(1)),
        Mode::Hidden | Mode::Simple => SIMPLE_COLUMNS,
    }
}

/// The most rows `mode` has.
pub(super) const fn most_rows(mode: Mode) -> usize {
    match mode {
        Mode::Hidden => 0,
        Mode::Fps => 1,
        Mode::Simple => 5,
    }
}

fn text(s: impl Into<String>, tint: Tint) -> Piece {
    Piece::Text(s.into(), tint)
}

/// `1920X1080`, or `?` with a zero side.
pub(super) fn size_text((w, h): Size) -> String {
    if w == 0 || h == 0 {
        "?".to_owned()
    } else {
        format!("{w}X{h}")
    }
}

/// The frame rate: frames shown a second, large; and those rendered, finer.
fn rate_row(fps_tenths: u32, fg: Fg) -> Row {
    if fps_tenths == 0 {
        return vec![Piece::Big("-- FPS".into())];
    }
    let rendered = f64::from(fps_tenths) / 10.0;
    let shown = rendered * f64::from(fg.multiplier());
    let big = Piece::Big(format!("{shown:.0} FPS"));
    match generated(fps_tenths, fg) {
        None => vec![big, text(format!("{rendered:.1} FPS"), Tint::Grey)],
        Some(generated) => vec![
            big,
            text(format!("{rendered:.1}"), Tint::White),
            text("RENDERED", Tint::Grey),
            text(generated, Tint::Generating),
            text("FG", Tint::Grey),
        ],
    }
}

/// The pieces of the rate row before the frames generated.
const RATE_RENDERED: usize = 3;

/// Frames generated a second (`+60.0`), while frame generation generates:
/// those shown less those rendered.
fn generated(fps_tenths: u32, fg: Fg) -> Option<String> {
    let rendered = f64::from(fps_tenths) / 10.0;
    (fps_tenths > 0 && fg.generating())
        .then(|| format!("+{:.1}", rendered * f64::from(fg.multiplier() - 1)))
}

fn sizes_row(render: Step, output: Size) -> Row {
    vec![
        text("RENDER", Tint::Grey),
        text(render.text(), Tint::Render),
        Piece::Arrow,
        text("OUTPUT", Tint::Grey),
        text(size_text(output), Tint::Output),
    ]
}

/// The upscale at work, and the window when it shows the output at another
/// size; none with neither.
fn upscale_row(scaler: Option<Scaler>, output: Size, window: Size) -> Option<Row> {
    let mut row = Vec::new();
    if let Some(scaler) = scaler {
        row.extend([
            text("UPSCALE", Tint::Grey),
            text(scaler.label(), Tint::White),
        ]);
    }
    if window.0 > 0 && window.1 > 0 && window != output {
        if !row.is_empty() {
            row.push(Piece::Bar);
        }
        row.extend([
            text("WINDOW", Tint::Grey),
            text(size_text(window), Tint::Window),
        ]);
    }
    (!row.is_empty()).then_some(row)
}

/// `FG OFF | RT OFF`, the frames generated a second after `FG X2` when the
/// rate row had no room for them.
fn state_row(fg: Fg, ray_tracing: bool, generated: Option<String>) -> Row {
    let (word, tint) = fg.word();
    let rt = if ray_tracing {
        ("ON", Tint::On)
    } else {
        ("OFF", Tint::Off)
    };
    [text("FG", Tint::Grey), text(word, tint)]
        .into_iter()
        .chain(generated.map(|g| text(g, Tint::Generating)))
        .chain([Piece::Bar, text("RT", Tint::Grey), text(rt.0, rt.1)])
        .collect()
}

fn cost_row(cost: Cost) -> Row {
    let figure = |v: Option<f64>, most: f64| {
        v.map_or_else(|| "-".to_owned(), |v| format!("{:.0}", v.min(most)))
    };
    vec![
        text(
            format!("PANEL CPU {} US/FRAME", figure(cost.frame, COST_MOST.0)),
            Tint::Grey,
        ),
        Piece::Bar,
        text(
            format!("{} US/PAINT", figure(cost.paint, COST_MOST.1)),
            Tint::Grey,
        ),
    ]
}

/// The rows `facts.mode` shows (none hidden).
pub(super) fn rows(facts: &Facts) -> Vec<Row> {
    match facts.mode {
        Mode::Hidden => return Vec::new(),
        Mode::Fps => {
            return vec![
                rate_row(facts.fps_tenths, facts.fg)
                    .into_iter()
                    .take(1)
                    .collect(),
            ];
        }
        Mode::Simple => {}
    }
    let mut rate = rate_row(facts.fps_tenths, facts.fg);
    let cut = rate.len() > RATE_RENDERED
        && !layout::rate_fits(&rate, facts.dots, columns(facts.mode, facts.dots));
    let generated = if cut {
        rate.truncate(RATE_RENDERED);
        generated(facts.fps_tenths, facts.fg)
    } else {
        None
    };
    let mut rows = vec![rate, sizes_row(facts.render, facts.output)];
    rows.extend(upscale_row(facts.scaler, facts.output, facts.window));
    rows.push(state_row(facts.fg, facts.ray_tracing, generated));
    rows.push(cost_row(facts.cost));
    rows
}

#[cfg(test)]
pub(super) mod tests;

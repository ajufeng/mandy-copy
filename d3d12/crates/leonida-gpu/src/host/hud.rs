//! Diagnostics: the information panel, a box of figures at the top left, for
//! a run that asks for it (`LEONIDA_PANEL=fps`, `simple` or `cycle`); any
//! other value, or none, leaves F3 to the numbers panel and draws nothing.
//! The numbers panel (`super::panel`), the frame-rate line and the menus
//! then work as they do without this panel, which starts no thread.
//!
//! Its two modes ([`text`]): the frame rate alone, large; and simple, the
//! frame rate with the frames rendered, the sizes the picture goes through,
//! the upscale at work, the window, frame generation, the ray-tracing
//! builder and what the panel costs. `fps` and `simple` start in that mode,
//! `cycle` hidden. F3 then goes hidden, the frame rate alone, simple, the
//! numbers panel (as `LEONIDA_PANEL=1` shows it), hidden.
//!
//! The work is split so that the presenting thread stays light:
//! - the panel's own thread ([`paint`]) gathers the figures twice a second
//!   ([`watch`], from [`state`]), makes the rows and, only when they changed,
//!   paints them ([`layout`], with the trainer menu's painter and dot font)
//!   into an upload buffer whose last copy has run ([`made`]); a new mode is
//!   painted at once if such a buffer is free (else at the next look);
//! - the presenting thread ([`gpu`]) copies a new picture into a texture (at
//!   most twice a second, and once more for a new mode) and draws it in one
//!   blended quad;
//! - hidden, the panel's thread sleeps, and a present loads the mode once
//!   ([`gpu`]), once more while the frame-rate line is on and the F1 menu
//!   closed ([`corner_taken`]) and once more while the trainer menu is open
//!   ([`lines_taken`]); an upscale call and a dispatch of the ray-tracing
//!   builder load it once ([`state`]).

pub(crate) mod gpu;
mod layout;
mod made;
mod paint;
pub(crate) mod state;
mod text;
mod watch;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed, Ordering::SeqCst};

/// Width and height in pixels.
pub(crate) type Size = (u32, u32);

/// What the panel shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Hidden,
    /// The large frame rate alone, in a box its size.
    Fps,
    Simple,
}

impl Mode {
    const ALL: [Mode; 3] = [Mode::Hidden, Mode::Fps, Mode::Simple];

    fn index(self) -> u8 {
        self as u8
    }
}

/// Where F3 stands: a mode of this panel, or the numbers panel shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Turn {
    Panel(Mode),
    Text,
}

/// What F3 turns `now` into; `dead`: the panel's thread is gone, so its modes
/// are passed over.
fn next(now: Turn, dead: bool) -> Turn {
    match (now, dead) {
        (Turn::Text, _) => Turn::Panel(Mode::Hidden),
        (Turn::Panel(Mode::Hidden), false) => Turn::Panel(Mode::Fps),
        (Turn::Panel(Mode::Fps), false) => Turn::Panel(Mode::Simple),
        _ => Turn::Text,
    }
}

/// The mode a value of `LEONIDA_PANEL` starts this panel in; `None`: a value
/// this panel leaves to the numbers panel (unset, empty, `0`, `1`, any other).
fn start_of(value: Option<&str>) -> Option<Mode> {
    match value?.trim().to_ascii_lowercase().as_str() {
        "fps" => Some(Mode::Fps),
        "simple" => Some(Mode::Simple),
        "cycle" => Some(Mode::Hidden),
        _ => None,
    }
}

/// How this run starts the panel (read once).
fn start() -> Option<Mode> {
    static START: OnceLock<Option<Mode>> = OnceLock::new();
    *START.get_or_init(|| start_of(std::env::var("LEONIDA_PANEL").ok().as_deref()))
}

/// Whether this run asked for the panel: F3 is then its cycle's.
pub(crate) fn active() -> bool {
    start().is_some()
}

/// The mode now, as [`Mode::index`] (`u8::MAX`: not read yet); and whether the
/// panel's thread panicked, which keeps it hidden.
static MODE: AtomicU8 = AtomicU8::new(u8::MAX);
static DEAD: AtomicBool = AtomicBool::new(false);

/// The mode now: one atomic load once the start is read.
pub(crate) fn mode() -> Mode {
    match MODE.load(Relaxed) {
        u8::MAX => {
            let first = start().unwrap_or(Mode::Hidden);
            match MODE.compare_exchange(u8::MAX, first.index(), Relaxed, Relaxed) {
                Ok(_) if first != Mode::Hidden => paint::wake(),
                Ok(_) => {}
                Err(now) => return Mode::ALL[usize::from(now)],
            }
            first
        }
        i => Mode::ALL[usize::from(i)],
    }
}

/// Shows `mode` from the next present on (hidden for good once the panel's
/// thread is gone); its thread is woken, and started the first time.
fn set(mode: Mode) {
    MODE.store(mode.index(), SeqCst);
    // (A thread that died meanwhile wins: [`died`] marks it before it hides.)
    if DEAD.load(SeqCst) {
        MODE.store(Mode::Hidden.index(), SeqCst);
    } else if mode != Mode::Hidden {
        paint::wake();
    }
}

/// F3, in a run that asked for the panel: the next step of its cycle.
pub(super) fn cycle() {
    let shown = super::panel::shown();
    let now = if shown.load(Relaxed) {
        Turn::Text
    } else {
        Turn::Panel(mode())
    };
    match next(now, DEAD.load(Relaxed)) {
        Turn::Text => {
            set(Mode::Hidden);
            shown.store(true, Relaxed);
        }
        Turn::Panel(m) => {
            shown.store(false, Relaxed);
            set(m);
        }
    }
}

/// The panel's thread panicked or could not be started: what it painted is
/// never drawn again and the panel stays hidden.
fn died() {
    DEAD.store(true, SeqCst);
    MODE.store(Mode::Hidden.index(), SeqCst);
    paint::forget(&paint::READY, &paint::VERSION);
}

/// Whether the frame-rate line (`super::menu`) keeps out of the top left
/// corner: while this panel or the numbers panel is shown. Atomic loads.
pub(super) fn corner_taken() -> bool {
    corner_of(mode(), super::panel::shown().load(Relaxed))
}

/// [`corner_taken`] with this panel in `mode`, the numbers panel `shown` or not.
fn corner_of(mode: Mode, shown: bool) -> bool {
    mode != Mode::Hidden || shown
}

/// Lines of a swap chain buffer `height` lines high the panel takes from the
/// top (its margin and its tallest box in the mode shown; 0 hidden), for the
/// trainer menu below it. Arithmetic on the mode and the height, no
/// allocation.
pub(super) fn lines_taken(height: u32) -> u32 {
    taken(mode(), height)
}

fn taken(mode: Mode, height: u32) -> u32 {
    if mode == Mode::Hidden {
        return 0;
    }
    let dots = layout::dots(height);
    let (_, h) = layout::size_of(dots, text::most_rows(mode), text::columns(mode, dots));
    layout::MARGIN * dots.0 + h
}

/// The trainer menu's switch (`knobs::PANEL`): on while this panel or the
/// numbers panel is shown.
pub(super) fn knob_on() -> bool {
    super::panel::shown().load(Relaxed) || mode() != Mode::Hidden
}

/// The trainer menu's switch turned: the numbers panel on or off; in a run
/// that asked for this panel, its simple mode instead.
pub(super) fn knob_turn(on: bool) {
    if active() {
        super::panel::shown().store(false, Relaxed);
        set(if on { Mode::Simple } else { Mode::Hidden });
    } else {
        super::panel::shown().store(on, Relaxed);
    }
}

/// The F1 menu changed "STATS PANEL" (it shows or hides the numbers panel):
/// this panel, if the run asked for it, is hidden so the two never overlap.
pub(super) fn menu_switched() {
    if active() {
        set(Mode::Hidden);
    }
}

/// What the F1 menu shows for "STATS PANEL" while the numbers panel is
/// hidden: `LEONIDA_PANEL` as it is when this panel's value, else empty (so
/// that saving writes back no value the player did not pick).
pub(super) fn menu_value() -> String {
    kept_value(std::env::var("LEONIDA_PANEL").ok().as_deref())
}

fn kept_value(value: Option<&str>) -> String {
    match value {
        Some(v) if start_of(Some(v)).is_some() => v.to_owned(),
        _ => String::new(),
    }
}

/// Held by every test that touches the panel's shared state (the mode, the
/// figures published, the newest picture), so that no two run together.
#[cfg(test)]
fn shared() -> std::sync::MutexGuard<'static, ()> {
    static SHARED: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SHARED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests;

//! The panel's own thread (`leonida-info-panel`): neither the thread that
//! submits and presents nor one of the title's. Twice a second while the
//! panel is shown it gathers the figures ([`super::watch`]) and makes the
//! rows; when they, the dots or the buffer's format changed it paints them
//! on the CPU straight into the next free upload buffer ([`super::made`])
//! and says so ([`READY`], [`VERSION`]). A new mode is painted as soon as
//! the thread is woken for it ([`wake`]) if an upload buffer is free (else
//! at the next look). Hidden, it sleeps until shown.
//!
//! If it panics, the panel is hidden for good (`super::died`): what it last
//! painted is forgotten, so no figure stays frozen on the screen.
//!
//! The repository has no point where the layer's own threads are ended
//! before the process exits (the F1 menu's key thread is left the same way):
//! this one holds no lock while it sleeps and is ended with the process.

use std::panic::UnwindSafe;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::Release};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

use leonida_menu::font::Dots;
use leonida_menu::overlay::Painter;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::made::{self, Prepared, UPLOADS};
use super::text::{self, Cost, Row};
use super::watch::Watch;
use super::{Mode, Size, layout, state};

/// How often the figures are looked at, and the shortest time between two
/// paints of one mode while it stays (a new mode is painted when its thread
/// is woken).
pub(super) const EVERY: Duration = Duration::from_millis(500);
/// After what could not be made for a dot size and format, the next try.
const RETRY: Duration = Duration::from_secs(10);
/// How often the cost shown changes (the mean over that span).
const COST_EVERY: Duration = Duration::from_secs(2);

/// The newest picture: what it is drawn with, the upload holding it and the
/// size of its box (all that is copied and drawn).
pub(super) struct Ready {
    pub(super) prepared: Arc<Prepared>,
    pub(super) upload: usize,
    pub(super) size: Size,
}

/// The newest picture (`None`: nothing to draw), and its number, raised once
/// it is in place.
pub(super) static READY: Mutex<Option<Ready>> = Mutex::new(None);
pub(super) static VERSION: AtomicU64 = AtomicU64::new(0);

/// What the presenting thread spent on the panel since the last look:
/// nanoseconds and frames.
static SPENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A present spent `took` on the panel.
pub(super) fn spent(took: Duration) {
    SPENT[0].fetch_add(took.as_nanos() as u64, Relaxed);
    SPENT[1].fetch_add(1, Relaxed);
}

/// No picture any longer, and a new number so that the presenting thread
/// lets the one it has go.
pub(super) fn forget<T>(ready: &Mutex<Option<T>>, version: &AtomicU64) {
    let mut ready = ready.lock().unwrap_or_else(PoisonError::into_inner);
    *ready = None;
    version.fetch_add(1, Release);
}

/// `body`, and `died` if it panicked.
pub(super) fn guarded(body: impl FnOnce() + UnwindSafe, died: impl FnOnce()) {
    if std::panic::catch_unwind(body).is_err() {
        died();
    }
}

/// The panel's thread (started the first time; `None`: it could not be).
fn thread() -> Option<&'static Thread> {
    static THREAD: OnceLock<Option<Thread>> = OnceLock::new();
    THREAD
        .get_or_init(|| {
            let made = std::thread::Builder::new()
                .name("leonida-info-panel".into())
                .spawn(|| {
                    guarded(run, || {
                        tracing::error!(
                            "the information panel's thread panicked: the panel stays hidden"
                        );
                        super::died();
                    });
                });
            started(made, super::died)
        })
        .as_ref()
}

/// The thread `made`; one that could not be started is said once and
/// `died` is called: the panel is hidden for good, as after a panic.
pub(super) fn started<T>(
    made: std::io::Result<JoinHandle<T>>,
    died: impl FnOnce(),
) -> Option<Thread> {
    match made {
        Ok(handle) => Some(handle.thread().clone()),
        Err(e) => {
            tracing::warn!(error = %e, "the information panel's thread was not started: the panel stays hidden");
            died();
            None
        }
    }
}

/// The panel is shown, or the picture's size is told: its thread wakes (it
/// is started the first time).
pub(super) fn wake() {
    if let Some(thread) = thread() {
        thread.unpark();
    }
}

/// How long the thread sleeps before it looks again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Wait {
    /// Until it is woken: the panel is hidden.
    Woken,
    For(Duration),
    Now,
}

/// The wait before the next look in `mode`, given the mode of the last paint
/// and how long ago it was (none yet): a picture of another mode is painted
/// over at once, not at the next look.
pub(super) fn wait(mode: Mode, last: Option<(Mode, Duration)>) -> Wait {
    if mode == Mode::Hidden {
        return Wait::Woken;
    }
    match last {
        Some((painted, since)) if painted == mode && since < EVERY => Wait::For(EVERY - since),
        _ => Wait::Now,
    }
}

/// [`wait`] at `now`, from what was painted last (its mode) and when (none:
/// nothing painted yet, or forgotten).
fn wait_after(mode: Mode, painted: Option<&Painted>, at: Option<Instant>, now: Instant) -> Wait {
    let last = painted
        .zip(at)
        .map(|(p, t)| (p.mode, now.saturating_duration_since(t)));
    wait(mode, last)
}

/// Whether to try making what a `key` (dots, format) needs again, given the
/// last refusal and how long ago it was.
pub(super) fn try_again<K: PartialEq>(refused: Option<(&K, Duration)>, key: &K) -> bool {
    refused.is_none_or(|(was, ago)| was != key || ago >= RETRY)
}

/// What was painted last: the rows, the dots, the buffer's format (a new
/// format needs a new pipeline), the mode and the box's width in characters.
#[derive(Clone, Debug, PartialEq)]
struct Painted {
    rows: Vec<Row>,
    dots: (u32, u32),
    format: DXGI_FORMAT,
    mode: Mode,
    columns: u32,
}

/// The panel's cost as shown: the mean over the last span of [`COST_EVERY`],
/// shown anew once a span and rounded (whole microseconds a frame, tens a
/// repaint), so that the panel is not painted again for its own jitter.
#[derive(Debug)]
pub(super) struct Costs {
    ns: u64,
    frames: u64,
    paint_us: f64,
    paints: u32,
    since: Instant,
    shown: Cost,
}

impl Costs {
    pub(super) fn new(now: Instant) -> Costs {
        Costs {
            ns: 0,
            frames: 0,
            paint_us: 0.0,
            paints: 0,
            since: now,
            shown: Cost::default(),
        }
    }

    pub(super) fn frames(&mut self, ns: u64, frames: u64) {
        (self.ns, self.frames) = (self.ns + ns, self.frames + frames);
    }

    pub(super) fn painted(&mut self, us: f64) {
        (self.paint_us, self.paints) = (self.paint_us + us, self.paints + 1);
    }

    /// The cost shown at `now`: the same within a span; at its end, the means
    /// of the span (a figure with nothing measured stays as it was).
    pub(super) fn shown(&mut self, now: Instant) -> Cost {
        if now.saturating_duration_since(self.since) < COST_EVERY {
            return self.shown;
        }
        if self.frames > 0 {
            self.shown.frame = Some((self.ns as f64 / 1e3 / self.frames as f64).round());
        }
        if self.paints > 0 {
            self.shown.paint = Some((self.paint_us / f64::from(self.paints) / 10.0).round() * 10.0);
        }
        *self = Costs {
            shown: self.shown,
            ..Costs::new(now)
        };
        self.shown
    }
}

/// What the panel's thread keeps from one look to the next.
struct Looks {
    painter: Painter,
    watch: Watch,
    prepared: Option<Arc<Prepared>>,
    /// The dots and format nothing could be made for, and when.
    refused: Option<(((u32, u32), DXGI_FORMAT), Instant)>,
    turn: usize,
    painted: Option<Painted>,
    last_paint: Option<Instant>,
    cost: Costs,
}

fn run() {
    let mut looks = Looks {
        painter: Painter::new(Box::new(Dots)),
        watch: Watch::new(),
        prepared: None,
        refused: None,
        turn: 0,
        painted: None,
        last_paint: None,
        cost: Costs::new(Instant::now()),
    };
    loop {
        let mode = super::mode();
        match wait_after(
            mode,
            looks.painted.as_ref(),
            looks.last_paint,
            Instant::now(),
        ) {
            Wait::Woken => {
                looks.painted = None;
                looks.last_paint = None;
                forget(&READY, &VERSION);
                std::thread::park();
                continue;
            }
            Wait::For(left) => {
                std::thread::park_timeout(left);
                continue;
            }
            Wait::Now => {}
        }
        look(&mut looks, mode);
        // (A wake cuts this short, and `park_timeout` may also return early
        // for no reason: a new mode that could not be painted is looked at
        // again once this wait is over or cut short, never in a spin.)
        std::thread::park_timeout(EVERY);
    }
}

/// One look: the figures, and a paint if what is shown changed.
fn look(looks: &mut Looks, mode: Mode) {
    let began = Instant::now();
    let [ns, frames] = SPENT.each_ref().map(|v| v.swap(0, Relaxed));
    looks.cost.frames(ns, frames);
    let (_, target, format, _) = state::shown();
    if target.1 == 0 || format == 0 {
        return;
    }
    let dots = layout::dots(target.1);
    let facts = looks.watch.facts(mode, looks.cost.shown(began), dots);
    let painted = Painted {
        rows: text::rows(&facts),
        dots,
        format: DXGI_FORMAT(format as i32),
        mode,
        columns: text::columns(mode, dots),
    };
    if looks.painted.as_ref() == Some(&painted) || !paint(looks, &painted) {
        return;
    }
    looks.painted = Some(painted);
    looks.last_paint = Some(Instant::now());
    looks.cost.painted(began.elapsed().as_secs_f64() * 1e6);
}

/// What a picture drawn with these dots in that format needs, made once (a
/// refusal is said once and tried again after [`RETRY`]); made again when
/// the dots or the format change (the one before is retired by the
/// presenting thread once its lists have run).
fn prepared(looks: &mut Looks, dots: (u32, u32), format: DXGI_FORMAT) -> Option<Arc<Prepared>> {
    if let Some(p) = looks.prepared.as_ref().filter(|p| p.fits(dots, format)) {
        return Some(p.clone());
    }
    let key = (dots, format);
    let refused = looks.refused.as_ref().map(|(k, at)| (k, at.elapsed()));
    if !try_again(refused, &key) {
        return None;
    }
    match made::prepare(dots, format) {
        Ok(p) => {
            looks.refused = None;
            looks.prepared = Some(Arc::new(p));
        }
        Err(e) => {
            if looks.refused.as_ref().is_none_or(|(k, _)| *k != key) {
                tracing::warn!(error = %e, dot = dots.0, format = format.0, "information panel: not shown at this size and format");
            }
            looks.refused = Some((key, Instant::now()));
            looks.prepared = None;
        }
    }
    looks.prepared.clone()
}

/// The box of `rows`, `columns` across, with these dots, cut to a texture of
/// `texture`'s size: its size (what is written, copied and drawn) and the
/// painter's layers (`None`: nothing to see).
fn picture(
    painter: &mut Painter,
    rows: &[Row],
    dots: (u32, u32),
    columns: u32,
    texture: Size,
) -> Option<(Size, leonida_menu::paint::Layers)> {
    let painted = painter.paint(&layout::commands(rows, dots, columns), 1.0)?;
    let size = (
        painted.layers.width.min(texture.0),
        painted.layers.height.min(texture.1),
    );
    Some((size, painted.layers))
}

/// Paints the rows into the next upload whose last copy has run (none free:
/// not now), and makes it the newest picture.
fn paint(looks: &mut Looks, painted: &Painted) -> bool {
    let Some(prepared) = prepared(looks, painted.dots, painted.format) else {
        return false;
    };
    let turn = (looks.turn + 1) % UPLOADS;
    if !prepared.writable(turn) {
        return false;
    }
    let Some((size, layers)) = picture(
        &mut looks.painter,
        &painted.rows,
        painted.dots,
        painted.columns,
        prepared.size,
    ) else {
        return false;
    };
    looks.turn = turn;
    let pitch = prepared.pitch as usize;
    // SAFETY: a mapped upload of that many bytes, written by this thread
    // alone, and free (`Prepared::writable`): the copy that read it has run.
    let memory = unsafe {
        std::slice::from_raw_parts_mut(prepared.uploads[turn].1, pitch * prepared.size.1 as usize)
    };
    rows_into(memory, pitch, size, &layers);
    let mut ready = READY.lock().unwrap_or_else(PoisonError::into_inner);
    *ready = Some(Ready {
        prepared,
        upload: turn,
        size,
    });
    VERSION.fetch_add(1, Release);
    true
}

/// The first layer of `layers` into `memory`, rows of `pitch` bytes of a
/// picture of `size`: the box at the top left, the rest of each row and the
/// rows below it cleared, the pitch's padding left alone.
fn rows_into(memory: &mut [u8], pitch: usize, (w, h): Size, layers: &leonida_menu::paint::Layers) {
    let row = w as usize * 4;
    let from_row = layers.width as usize * 4;
    for (y, line) in memory.chunks_mut(pitch).take(h as usize).enumerate() {
        let to = &mut line[..row];
        let from: &[u8] = if y < layers.height as usize {
            &layers.pixels[2 * y * from_row..][..from_row.min(row)]
        } else {
            &[]
        };
        to[..from.len()].copy_from_slice(from);
        to[from.len()..].fill(0);
    }
}

#[cfg(test)]
mod tests;

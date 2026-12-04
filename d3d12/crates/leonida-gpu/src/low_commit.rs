//! A warning on the screen when Windows is almost out of commit: the memory it
//! can still promise, physical memory and what the page files may still take
//! together (`ullAvailPageFile`). When it runs out, allocations fail in the
//! whole process and the game closes with no word of why; players on 16-32 GB
//! of RAM with a small page file meet it first (`d3d12/docs/windows-memory.md`).
//!
//! `LEONIDA_LOW_COMMIT_MB`: under that many megabytes left to commit (2048
//! where it is unset; `0` turns the warning off) a short notice is laid over
//! the picture, where the Lua mods draw (`leonida_menu::overlay::notice`, in
//! every build), for [`SHOWN_FOR`], and again every [`AGAIN_AFTER`] while
//! commit stays low. It clears once commit is back above the floor and
//! [`CLEAR_ABOVE`] more, so a figure that hovers at the floor does not make it
//! flicker; it changes at most once every [`CHANGE_EVERY`]. Each time it
//! appears or clears, one log line says so.
//!
//! Cheap: no query of its own. The figure is the one `crate::residency::refresh`
//! reads once a second for its pressure state.
//!
//! After Darner (TrustNo1/Darner, GPL-3.0-or-later) commit 8f19e38
//! (`DARNER_LOW_COMMIT_MB`, 2048, on): its crash reports with 0.86 GB of
//! swap left came from a page file too small for the run.

use std::sync::{Mutex, OnceLock};

const MIB: u64 = 1 << 20;
/// The floor, when no switch names one.
const FLOOR_MB: u64 = 2048;
/// Commit must be this far above the floor before the warning clears.
const CLEAR_ABOVE: u64 = 512 * MIB;
/// How long the notice stays on the screen each time.
const SHOWN_FOR: u64 = 30_000;
/// While commit stays low, the notice comes back this long after it last
/// appeared.
const AGAIN_AFTER: u64 = 300_000;
/// The least time between two changes (appear, clear).
const CHANGE_EVERY: u64 = 10_000;

/// What the player reads, top to bottom. Plain ASCII: the overlay's fonts.
pub(crate) const LINES: [&str; 3] = [
    "WARNING: Windows is almost out of memory (commit). The game may close.",
    "Close other apps, or set a larger or system-managed page file.",
    "See d3d12/docs/windows-memory.md. LEONIDA_LOW_COMMIT_MB=0 hides this.",
];

/// The floor a switch's value names, in bytes (0: off); not a number: the default.
fn floor_of(mb: Option<&str>) -> u64 {
    mb.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(FLOOR_MB).saturating_mul(MIB)
}

/// The floor this run, in bytes (0: not watched).
fn floor() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| floor_of(std::env::var("LEONIDA_LOW_COMMIT_MB").ok().as_deref()))
}

/// What a look changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Change {
    /// Commit went under the floor, or is still under it after [`AGAIN_AFTER`]: shown.
    Shown,
    /// Shown for [`SHOWN_FOR`]: taken off the screen, commit still low.
    Hidden,
    /// Commit is back above the floor and [`CLEAR_ABOVE`]: taken away.
    Cleared,
}

/// The warning's state, from one look to the next.
#[derive(Default)]
struct Watch {
    /// Commit is under the floor (and not yet back above it and the margin).
    low: bool,
    /// On the screen now.
    shown: bool,
    /// When it last appeared, and when it last changed (ms of `coarse_ms`).
    shown_at: u64,
    changed_at: Option<u64>,
}

impl Watch {
    /// A look at `free` bytes left to commit at `now` (ms), against `floor` bytes.
    fn look(&mut self, now: u64, free: u64, floor: u64) -> Option<Change> {
        if floor == 0 {
            return None;
        }
        let may_change = self.changed_at.is_none_or(|t| now.saturating_sub(t) >= CHANGE_EVERY);
        let change = if !self.low {
            (free < floor && may_change).then(|| {
                self.low = true;
                Change::Shown
            })
        } else if free >= floor.saturating_add(CLEAR_ABOVE) {
            may_change.then(|| {
                self.low = false;
                Change::Cleared
            })
        } else if self.shown && now.saturating_sub(self.shown_at) >= SHOWN_FOR {
            Some(Change::Hidden)
        } else if !self.shown && now.saturating_sub(self.shown_at) >= AGAIN_AFTER {
            Some(Change::Shown)
        } else {
            None
        };
        match change {
            Some(Change::Shown) => (self.shown, self.shown_at) = (true, now),
            Some(Change::Hidden | Change::Cleared) => self.shown = false,
            None => return None,
        }
        self.changed_at = Some(now);
        change
    }
}

static WATCH: Mutex<Watch> = Mutex::new(Watch { low: false, shown: false, shown_at: 0, changed_at: None });

/// The notice's draw list, in pixels of a 1080-line picture: a dark box with
/// the lines in it, at the top left.
fn notice() -> Vec<leonida_menu::overlay::Cmd> {
    use leonida_menu::overlay::Cmd;
    const SIZE: f32 = 22.0;
    const LINE: f32 = 28.0;
    const PAD: f32 = 12.0;
    let (x, y) = (28.0, 28.0);
    // The overlay's fonts are proportional; about 0.6 of the em a character is wide enough.
    let longest = LINES.iter().map(|l| l.len()).max().unwrap_or(0) as f32;
    let mut cmds = vec![Cmd::Rect {
        x,
        y,
        w: longest * SIZE * 0.6 + 2.0 * PAD,
        h: LINES.len() as f32 * LINE + 2.0 * PAD,
        colour: [16, 16, 16, 215],
    }];
    for (i, text) in LINES.iter().enumerate() {
        cmds.push(Cmd::Text {
            x: x + PAD,
            y: y + PAD + i as f32 * LINE,
            text: (*text).to_owned(),
            size: SIZE,
            // The first line amber, the rest white.
            colour: if i == 0 { [255, 190, 60, 255] } else { [240, 240, 240, 255] },
        });
    }
    cmds
}

/// A look at `free` bytes left to commit: called by `crate::residency::refresh`
/// once a second, with the figure it has just read.
pub(crate) fn look(free: u64) {
    let floor = floor();
    if floor == 0 {
        return;
    }
    let now = crate::host::coarse_ms();
    let Some(change) = WATCH.lock().unwrap_or_else(|e| e.into_inner()).look(now, free, floor) else {
        return;
    };
    match change {
        Change::Shown => {
            tracing::warn!(
                free_commit_mb = free >> 20,
                floor_mb = floor >> 20,
                "Windows is almost out of commit: allocations may fail and the game close; \
                 warning shown on screen (close other apps, or a larger or system-managed page file; \
                 d3d12/docs/windows-memory.md; LEONIDA_LOW_COMMIT_MB=0 turns it off)"
            );
            leonida_menu::overlay::notice(&notice());
        }
        Change::Hidden => leonida_menu::overlay::notice(&[]),
        Change::Cleared => {
            tracing::info!(
                free_commit_mb = free >> 20,
                floor_mb = floor >> 20,
                "Windows has commit to spare again: the low-commit warning is cleared"
            );
            leonida_menu::overlay::notice(&[]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const FLOOR: u64 = 2 * GIB;

    #[test]
    fn the_floor_is_the_switch_or_the_default_and_zero_is_off() {
        assert_eq!(floor_of(None), FLOOR_MB * MIB);
        assert_eq!(floor_of(Some("x")), FLOOR_MB * MIB);
        assert_eq!(floor_of(Some(" 512 ")), 512 * MIB);
        assert_eq!(floor_of(Some("0")), 0);
        let mut w = Watch::default();
        assert_eq!(w.look(0, 0, 0), None);
        assert_eq!(w.look(60_000, 0, 0), None);
    }

    #[test]
    fn under_the_floor_it_shows_and_above_it_nothing() {
        let mut w = Watch::default();
        assert_eq!(w.look(0, FLOOR, FLOOR), None);
        assert_eq!(w.look(1_000, 3 * GIB, FLOOR), None);
        assert_eq!(w.look(2_000, FLOOR - 1, FLOOR), Some(Change::Shown));
        assert_eq!(w.look(3_000, FLOOR - 1, FLOOR), None);
    }

    #[test]
    fn it_clears_only_above_the_floor_and_the_margin() {
        let mut w = Watch::default();
        assert_eq!(w.look(0, GIB, FLOOR), Some(Change::Shown));
        // Back at the floor and a little over it: still low, no flicker.
        assert_eq!(w.look(20_000, FLOOR, FLOOR), None);
        assert_eq!(w.look(21_000, FLOOR + CLEAR_ABOVE - 1, FLOOR), None);
        assert_eq!(w.look(22_000, FLOOR + CLEAR_ABOVE, FLOOR), Some(Change::Cleared));
        // Under the floor again: shown again (ten seconds after the last change).
        assert_eq!(w.look(23_000, GIB, FLOOR), None);
        assert_eq!(w.look(32_000, GIB, FLOOR), Some(Change::Shown));
    }

    #[test]
    fn a_figure_swinging_across_both_lines_changes_at_most_every_ten_seconds() {
        let mut w = Watch::default();
        let mut changes = 0;
        for s in 0..60u64 {
            let free = if s % 2 == 0 { GIB } else { 4 * GIB };
            changes += usize::from(w.look(s * 1_000, free, FLOOR).is_some());
        }
        assert!(changes <= 6, "{changes} changes in a minute");
        assert!(changes >= 2);
    }

    #[test]
    fn while_it_stays_low_it_is_shown_for_a_while_and_again_later() {
        let mut w = Watch::default();
        assert_eq!(w.look(0, GIB, FLOOR), Some(Change::Shown));
        assert_eq!(w.look(SHOWN_FOR - 1, GIB, FLOOR), None);
        assert_eq!(w.look(SHOWN_FOR, GIB, FLOOR), Some(Change::Hidden));
        assert_eq!(w.look(AGAIN_AFTER - 1, GIB, FLOOR), None);
        assert_eq!(w.look(AGAIN_AFTER, GIB, FLOOR), Some(Change::Shown));
        // Hidden, then cleared: one line for the clearing, nothing to take off.
        assert_eq!(w.look(AGAIN_AFTER + SHOWN_FOR, GIB, FLOOR), Some(Change::Hidden));
        assert_eq!(w.look(AGAIN_AFTER + SHOWN_FOR + 1_000, 4 * GIB, FLOOR), None);
        assert_eq!(w.look(AGAIN_AFTER + SHOWN_FOR + CHANGE_EVERY, 4 * GIB, FLOOR), Some(Change::Cleared));
    }

    #[test]
    fn the_notice_is_a_box_with_every_line_inside_it() {
        use leonida_menu::overlay::Cmd;
        let cmds = notice();
        assert_eq!(cmds.len(), 1 + LINES.len());
        let Cmd::Rect { x, y, w, h, .. } = cmds[0] else { panic!("the box comes first") };
        for cmd in &cmds[1..] {
            let Cmd::Text { x: tx, y: ty, size, text, .. } = cmd else { panic!("then the lines") };
            assert!(*tx >= x && *ty >= y && ty + size <= y + h, "{text}");
            assert!(text.is_ascii() && text.len() <= 72, "{text}");
        }
        assert!(x + w < 1440.0, "fits a 4:3 picture 1080 lines high");
    }
}

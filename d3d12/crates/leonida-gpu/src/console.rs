//! Which console the title runs on. Titles pick settings (resolution,
//! memory budgets) by it, so the user chooses; Series X unless told.

use std::sync::atomic::{AtomicBool, Ordering};

const GIB: usize = 1 << 30;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Console {
    #[default]
    SeriesX,
    SeriesS,
}

impl Console {
    /// Title memory in bytes: (GPU-optimal, standard). Series X in the
    /// advanced configuration; Series S has one range, counted as standard
    /// (7,776 MiB, the published console-mode figure).
    // shortcut: later system updates gave Series S titles more (amount not
    // published here).
    ///
    /// `LEONIDA_TITLE_MEMORY_SCALE=<x>` (1 unless set, 1 to 2.5) tells the
    /// title it has that many times as much, both ranges, in whole 2 MiB
    /// pages (`title_memory_scale`). Keep it within what the PC has: at 2.5
    /// a Series X title is told 34 GB in all and 25 GB of video memory.
    /// Nothing refuses or saturates on account of it: the value is clamped
    /// to 1-2.5 before the title is told, the figure is only what it is told
    /// (the runtime checks neither the PC's memory nor the card's against
    /// it), and what the title then commits beyond what the PC has fails as
    /// any commit over Windows' limit does.
    ///
    /// The title seems to size its own pools from the limit it reads at the start
    /// (`XMemGetWorkingSetStatistics`, the adapter's description). At
    /// 3840x2160 with `-RayTracing` and DLSS on Series X those pools no
    /// longer hold a frame: it maps its pages one at a time, about 2,900
    /// changes of mapping a frame (the "changes of mapping per frame" line),
    /// 5.6 s of kernel time a frame for the process, the card 2 % busy, 0.1
    /// to 0.2 fps. With 2 the same run reads 2.0 changes a frame and 10.5
    /// fps; the same output without ray tracing is unchanged (41.2 against
    /// 41.4 fps, two runs each, by turns). RTX 5090 32 GB, 64 GB of RAM.
    pub fn title_memory(self) -> (usize, usize) {
        scaled(self.console_memory(), title_memory_scale())
    }

    /// The console's own figures, unscaled.
    const fn console_memory(self) -> (usize, usize) {
        match self {
            Console::SeriesX => (10 * GIB, 7 * GIB / 2),
            Console::SeriesS => (0, 7_776 << 20),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Console::SeriesX => "Xbox Series X",
            Console::SeriesS => "Xbox Series S",
        }
    }
}

/// `LEONIDA_TITLE_MEMORY_SCALE`, read once ([`Console::title_memory`]).
fn title_memory_scale() -> f64 {
    static SCALE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *SCALE.get_or_init(|| parse_scale(std::env::var("LEONIDA_TITLE_MEMORY_SCALE").ok().as_deref()))
}

/// 1 for nothing or what is not a number; otherwise between 1 and 2.5.
fn parse_scale(asked: Option<&str>) -> f64 {
    asked.and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| v.is_finite()).map_or(1.0, |v| v.clamp(1.0, 2.5))
}

/// Both ranges times `scale`, each down to whole 2 MiB pages.
fn scaled((gpu_optimal, standard): (usize, usize), scale: f64) -> (usize, usize) {
    const PAGE: usize = 2 << 20;
    let grow = |n: usize| ((n as f64 * scale) as usize) / PAGE * PAGE;
    (grow(gpu_optimal), grow(standard))
}

static SERIES_S: AtomicBool = AtomicBool::new(false);

/// Set before the title starts.
pub fn set(console: Console) {
    SERIES_S.store(console == Console::SeriesS, Ordering::Relaxed);
}

pub fn current() -> Console {
    if SERIES_S.load(Ordering::Relaxed) {
        Console::SeriesS
    } else {
        Console::SeriesX
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scale_is_one_unless_asked_and_stays_in_bounds() {
        assert_eq!(parse_scale(None), 1.0);
        assert_eq!(parse_scale(Some("")), 1.0);
        assert_eq!(parse_scale(Some("two")), 1.0);
        assert_eq!(parse_scale(Some("NaN")), 1.0);
        assert_eq!(parse_scale(Some(" 2 ")), 2.0);
        assert_eq!(parse_scale(Some("0.5")), 1.0);
        assert_eq!(parse_scale(Some("9")), 2.5);
    }

    #[test]
    fn scaled_memory_is_whole_pages_and_one_leaves_it_as_it_is() {
        for console in [Console::SeriesX, Console::SeriesS] {
            assert_eq!(scaled(console.console_memory(), 1.0), console.console_memory());
        }
        assert_eq!(scaled(Console::SeriesX.console_memory(), 2.0), (20 * GIB, 7 * GIB));
        let (a, b) = scaled(Console::SeriesS.console_memory(), 1.3);
        assert_eq!((a % (2 << 20), b % (2 << 20)), (0, 0));
        assert!(b > Console::SeriesS.console_memory().1);
    }
}

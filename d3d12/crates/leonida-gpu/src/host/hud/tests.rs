use std::sync::atomic::Ordering::Acquire;

use super::*;

/// The values `LEONIDA_PANEL` already had, and others: left to the numbers
/// panel, so the run is as without this panel.
const OLD_VALUES: [Option<&str>; 8] = [
    None,
    Some(""),
    Some("0"),
    Some("1"),
    Some(" 1 "),
    Some("yes"),
    Some("text"),
    Some("2"),
];

/// Unset, `""`, `0`, `1` or any value of before: nothing of this panel. It
/// is not active (F3 shows and hides the numbers panel), starts hidden,
/// takes no lines, leaves the frame-rate line's corner to the numbers panel
/// alone, and the F1 menu reads "STATS PANEL" as it did (empty while the
/// numbers panel is hidden).
#[test]
fn the_values_of_before_leave_everything_as_it_was() {
    for value in OLD_VALUES {
        assert_eq!(start_of(value), None, "{value:?}");
        assert_eq!(kept_value(value), "", "{value:?}");
    }
    let mode = Mode::Hidden;
    for shown in [false, true] {
        assert_eq!(corner_of(mode, shown), shown);
    }
    for height in [720, 1080, 2160] {
        assert_eq!(taken(mode, height), 0);
    }
    assert!(corner_of(Mode::Fps, false) && corner_of(Mode::Simple, false));
}

/// `fps`, `simple` and `cycle` (any case, spaces around) start this panel;
/// the F1 menu keeps them as they are, so saving writes back nothing new.
#[test]
fn the_new_values_start_the_panel() {
    for (value, mode) in [
        ("fps", Mode::Fps),
        (" Simple ", Mode::Simple),
        ("CYCLE", Mode::Hidden),
    ] {
        assert_eq!(start_of(Some(value)), Some(mode), "{value:?}");
        assert_eq!(kept_value(Some(value)), value);
    }
}

/// F3: hidden, the frame rate alone, simple, the numbers panel, hidden;
/// with the panel's thread gone, hidden and the numbers panel alone.
#[test]
fn f3_cycles_through_the_modes_and_the_numbers_panel() {
    let mut turn = Turn::Panel(Mode::Hidden);
    let mut seen = Vec::new();
    for _ in 0..5 {
        turn = next(turn, false);
        seen.push(turn);
    }
    let hidden = Turn::Panel(Mode::Hidden);
    assert_eq!(
        seen,
        [
            Turn::Panel(Mode::Fps),
            Turn::Panel(Mode::Simple),
            Turn::Text,
            hidden,
            Turn::Panel(Mode::Fps)
        ]
    );
    assert_eq!(next(hidden, true), Turn::Text);
    assert_eq!(next(Turn::Text, true), hidden);
    for m in Mode::ALL {
        assert_eq!(Mode::ALL[usize::from(m.index())], m);
    }
}

/// The trainer menu goes below the panel: nothing hidden, the frame rate
/// alone less than the simple mode, both past the margin.
#[test]
fn the_lines_taken_grow_with_the_mode() {
    for height in [720, 1080, 1440, 2160] {
        let margin = layout::MARGIN * layout::dots(height).0;
        let (fps, simple) = (taken(Mode::Fps, height), taken(Mode::Simple, height));
        assert!(
            margin < fps && fps < simple && simple < height / 2,
            "{height}: {fps} {simple}"
        );
    }
}

/// The panel's thread panicked: the panel is hidden, what it painted is
/// forgotten (a new number, no picture), and it cannot be shown again.
#[test]
fn a_panic_on_the_panels_thread_hides_it_for_good() {
    let _shared = shared();
    let version = paint::VERSION.load(Acquire);
    paint::guarded(
        || panic!("a panic of the test, as the panel's thread would"),
        died,
    );
    assert_eq!(mode(), Mode::Hidden);
    assert!(
        paint::READY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_none()
    );
    assert!(paint::VERSION.load(Acquire) > version);
    // (Refused before the thread is woken: no thread is started here.)
    set(Mode::Simple);
    assert_eq!(mode(), Mode::Hidden);
    DEAD.store(false, SeqCst);
    MODE.store(u8::MAX, SeqCst);
}

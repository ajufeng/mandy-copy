use super::*;

/// Hidden, the thread sleeps until woken; shown, it looks at once the first
/// time, then, while the mode stays, at most twice a second.
#[test]
fn the_thread_looks_twice_a_second_while_shown() {
    for since in [None, Some(Duration::ZERO), Some(EVERY * 4)] {
        let last = since.map(|s| (Mode::Simple, s));
        assert_eq!(wait(Mode::Hidden, last), Wait::Woken);
    }
    assert_eq!(wait(Mode::Simple, None), Wait::Now);
    let tenth = Duration::from_millis(100);
    assert_eq!(
        wait(Mode::Simple, Some((Mode::Simple, tenth))),
        Wait::For(EVERY - tenth)
    );
    assert_eq!(wait(Mode::Simple, Some((Mode::Simple, EVERY))), Wait::Now);
}

/// A picture of another mode is painted over as soon as the thread is woken,
/// not at the next look: F3 from the frame rate alone to simple, and back.
#[test]
fn a_new_mode_is_painted_at_once() {
    let just = Duration::from_millis(1);
    assert_eq!(wait(Mode::Simple, Some((Mode::Fps, just))), Wait::Now);
    assert_eq!(wait(Mode::Fps, Some((Mode::Simple, just))), Wait::Now);
}

/// The thread's wait is taken from the mode it painted last, not the mode
/// now: the same mode painted lately keeps its pace, another is painted at
/// once, and hidden it sleeps until woken.
#[test]
fn the_wait_is_taken_from_the_mode_painted_last() {
    let painted = |mode| Painted {
        rows: Vec::new(),
        dots: (2, 3),
        format: DXGI_FORMAT(28),
        mode,
        columns: 8,
    };
    let at = Instant::now();
    let now = at + Duration::from_millis(100);
    let fps = painted(Mode::Fps);
    assert_eq!(
        wait_after(Mode::Fps, Some(&fps), Some(at), now),
        Wait::For(EVERY - Duration::from_millis(100))
    );
    assert_eq!(
        wait_after(Mode::Simple, Some(&fps), Some(at), now),
        Wait::Now
    );
    assert_eq!(
        wait_after(Mode::Hidden, Some(&fps), Some(at), now),
        Wait::Woken
    );
    assert_eq!(wait_after(Mode::Simple, None, None, now), Wait::Now);
}

/// What could not be made is tried again after a while, or at once for
/// another key.
#[test]
fn what_could_not_be_made_is_tried_again_later() {
    let key = ((2, 3), 28);
    assert!(try_again(None, &key));
    assert!(!try_again(Some((&key, Duration::from_secs(1))), &key));
    assert!(try_again(Some((&key, RETRY)), &key));
    assert!(try_again(Some((&((3, 4), 28), Duration::ZERO)), &key));
}

/// The cost is not said before a span has measured it; then it is the
/// rounded mean of the last span, the same until the next.
#[test]
fn the_cost_shown_is_a_rounded_mean_of_the_last_span() {
    let start = Instant::now();
    let mut costs = Costs::new(start);
    costs.frames(25_400 * 10, 10);
    costs.painted(904.0);
    assert_eq!(
        costs.shown(start + Duration::from_secs(1)),
        Cost::default(),
        "not measured yet"
    );
    let at = start + COST_EVERY;
    assert_eq!(
        costs.shown(at),
        Cost {
            frame: Some(25.0),
            paint: Some(900.0)
        }
    );
    // A span with no repaint keeps the repaint's figure.
    costs.frames(40_000, 2);
    assert_eq!(
        costs.shown(at + COST_EVERY),
        Cost {
            frame: Some(20.0),
            paint: Some(900.0)
        }
    );
}

/// The box lands at the top left of the upload, the rest of its rows and
/// the rows below it cleared, the pitch's padding left alone.
#[test]
fn the_painted_box_lands_at_the_top_left_with_the_rest_cleared() {
    let (w, h, pitch) = (2usize, 1usize, 16usize);
    let layers = leonida_menu::paint::Layers {
        width: w as u32,
        height: h as u32,
        // (Two layers a line: the box's first, as the painter makes them.)
        pixels: [[9u8; 8], [7u8; 8]].concat(),
        ..Default::default()
    };
    let mut memory = vec![5u8; pitch * 3];
    rows_into(&mut memory, pitch, (3, 2), &layers);
    assert_eq!(&memory[..8], &[9; 8], "the box");
    assert_eq!(&memory[8..12], &[0; 4], "the rest of its row");
    assert_eq!(&memory[12..16], &[5; 4], "the padding");
    assert_eq!(&memory[16..28], &[0; 12], "the row below");
    assert_eq!(&memory[32..], &[5; 16], "past the box's height");
}

/// No picture any longer, and a new number, even from a lock poisoned by a
/// panic: the presenting thread lets go of what it drew.
#[test]
fn a_forgotten_picture_is_gone_with_a_new_number() {
    let ready = Mutex::new(Some(7u32));
    let version = AtomicU64::new(3);
    let _ = std::panic::catch_unwind(|| {
        let _held = ready.lock().unwrap();
        panic!("a panic of the test, holding the lock");
    });
    forget(&ready, &version);
    assert!(
        ready
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_none()
    );
    assert_eq!(version.load(Relaxed), 4);
    let mut died = false;
    guarded(|| {}, || died = true);
    assert!(!died, "no panic, no death");
}

/// A thread that could not be started hides the panel for good, as one that
/// panicked; one started does not.
#[test]
fn a_thread_not_started_hides_the_panel_for_good() {
    let mut died = false;
    let refused: std::io::Result<JoinHandle<()>> =
        Err(std::io::Error::other("refused by the test"));
    assert!(started(refused, || died = true).is_none());
    assert!(died);
    let mut died = false;
    let made = std::thread::spawn(|| {});
    assert!(started(Ok(made), || died = true).is_some());
    assert!(!died);
}

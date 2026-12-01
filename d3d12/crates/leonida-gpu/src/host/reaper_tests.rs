use super::{REAPER_LIMIT, hand_over, limit_in_phase, reaper_limit_from};
use super::{ListFront, Off, fronts_let_go, reap_through};
use super::{REAPED_IN_PLACE, REAPER_HELD, REAPING, Reaped, Retired, reap, reaper_limit, reaper_limit_set};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Counts itself when it is dropped.
struct Told(Arc<Mutex<u64>>);
impl Drop for Told {
    fn drop(&mut self) {
        *self.0.lock().unwrap() += 1;
    }
}

/// A reaper that never takes anything off its line (as on the RTX 3090,
/// where the line grew to hundreds of thousands): the line stays under
/// the bound plus one batch, and every batch over it is given back to the
/// sender, which lets it go where it is.
#[test]
fn a_full_reaper_line_sends_the_rest_back_to_be_let_go_in_place() {
    const BATCH: u64 = 7;
    const BATCHES: u64 = 200;
    // (A bound a batch reaches exactly, and one it overshoots.)
    for limit in [98, 100] {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<Told>>();
        let line = AtomicU64::new(0);
        let in_place = AtomicU64::new(0);
        let dropped = Arc::new(Mutex::new(0u64));
        let mut sent = 0;
        for _ in 0..BATCHES {
            let batch: Vec<Told> = (0..BATCH).map(|_| Told(dropped.clone())).collect();
            match hand_over(&tx, &line, &in_place, limit, BATCH, batch) {
                Ok(()) => sent += BATCH,
                Err(batch) => drop(batch),
            }
            let held = line.load(Ordering::Relaxed);
            assert!(held < limit + BATCH, "the reaper's line holds {held}, over {limit} and a batch of {BATCH}");
        }
        // Batches go while the line holds fewer than the bound, and only then.
        assert_eq!(sent, limit.div_ceil(BATCH) * BATCH, "bound {limit}");
        assert_eq!(line.load(Ordering::Relaxed), sent, "the line counts what was handed over, and only that");
        assert_eq!(rx.try_iter().map(|batch| batch.len() as u64).sum::<u64>(), sent);
        assert_eq!(in_place.load(Ordering::Relaxed), BATCHES * BATCH - sent, "what was let go in place is counted");
        assert_eq!(*dropped.lock().unwrap(), BATCHES * BATCH, "everything was let go, on the line or here");
    }
}

/// Once the reaper has taken things off its line, batches go to it again;
/// with no bound (0) every batch goes, as before.
#[test]
fn a_reaper_that_keeps_up_gets_every_batch() {
    let (tx, rx) = std::sync::mpsc::channel::<Vec<u32>>();
    let line = AtomicU64::new(0);
    let in_place = AtomicU64::new(0);
    for _ in 0..50 {
        assert!(hand_over(&tx, &line, &in_place, 10, 4, vec![0; 4]).is_ok());
        // The reaper, as it does once a batch is let go.
        for batch in rx.try_iter() {
            line.fetch_sub(batch.len() as u64, Ordering::Relaxed);
        }
    }
    for _ in 0..1000 {
        assert!(hand_over(&tx, &line, &in_place, 0, 4, vec![0; 4]).is_ok());
    }
    assert_eq!(line.load(Ordering::Relaxed), 4000);
    assert_eq!(in_place.load(Ordering::Relaxed), 0);
    // With the thread gone, the batch comes back and nothing stays counted.
    drop(rx);
    assert!(hand_over(&tx, &line, &in_place, 0, 4, vec![0; 4]).is_err());
    assert_eq!(line.load(Ordering::Relaxed), 4000);
}

/// Threads that hand things over at the same time, to a reaper that never
/// takes anything off its line: together they never fill it past the
/// bound and one batch (the check and the count are one step).
#[test]
fn threads_together_never_overfill_the_reaper_line() {
    const LIMIT: u64 = 64;
    const BATCH: u64 = 4;
    const THREADS: usize = 8;
    const TRIES: usize = 4;
    const ROUNDS: usize = 2000;
    let (tx, rx) = std::sync::mpsc::channel::<u64>();
    let line = AtomicU64::new(0);
    let in_place = AtomicU64::new(0);
    let start = std::sync::Barrier::new(THREADS + 1);
    let end = std::sync::Barrier::new(THREADS + 1);
    let (mut most, mut least, mut miscounted) = (0, u64::MAX, 0);
    std::thread::scope(|s| {
        for _ in 0..THREADS {
            s.spawn(|| {
                for _ in 0..ROUNDS {
                    start.wait();
                    for _ in 0..TRIES {
                        let _ = hand_over(&tx, &line, &in_place, LIMIT, BATCH, BATCH);
                    }
                    end.wait();
                }
            });
        }
        // (Kept and checked after the rounds: a panic here would leave the
        // threads waiting.)
        for _ in 0..ROUNDS {
            start.wait();
            end.wait();
            let held = line.swap(0, Ordering::Relaxed);
            most = most.max(held);
            least = least.min(held);
            if rx.try_iter().sum::<u64>() != held {
                miscounted += 1;
            }
        }
    });
    assert!(most < LIMIT + BATCH, "the reaper's line held {most}, over {LIMIT} and a batch of {BATCH}");
    assert!(least >= LIMIT, "the line was not filled to its bound in a round ({least})");
    assert_eq!(miscounted, 0, "rounds whose line counted other than what was sent");
    let tried = (ROUNDS * THREADS * TRIES) as u64 * BATCH;
    assert_eq!(in_place.load(Ordering::Relaxed), tried - ROUNDS as u64 * LIMIT);
}

/// `LEONIDA_REAPER_LIMIT`: bounded unless it says 0.
#[test]
fn the_reaper_line_is_bounded_unless_asked_not_to_be() {
    let default = reaper_limit_from(None);
    assert!(default > 0, "the reaper's line has a bound by default");
    assert_eq!(reaper_limit_from(Some("0")), 0);
    assert_eq!(reaper_limit_from(Some("5000")), 5000);
    assert_eq!(reaper_limit_from(Some("many")), default);
}

/// The host's own way ([`reap`], as [`super::land`], [`super::bury`] and
/// [`super::fronts_let_go`] take it), with the reaper thread held: what is
/// handed to it stops at the bound, the rest is let go of here at once, and
/// once the thread goes on it lets go of what waited.
#[test]
fn with_the_reaper_thread_held_the_host_lets_go_in_place() {
    const BATCH: u64 = 64;
    let limit = reaper_limit();
    if super::reaper().is_none() || limit == 0 {
        eprintln!("no reaper thread or no bound (LEONIDA_REAPER, LEONIDA_REAPER_LIMIT): not tested");
        return;
    }
    let held = REAPER_HELD.lock().unwrap_or_else(|e| e.into_inner());
    let dropped = Arc::new(Mutex::new(0u64));
    let in_place_before = REAPED_IN_PLACE.load(Ordering::Relaxed);
    let batches = limit.div_ceil(BATCH) + 10;
    let mut here = 0;
    let mut most = 0;
    for _ in 0..batches {
        let done: Vec<(u64, Retired)> = (0..BATCH).map(|_| (0, Retired::Any(Box::new(Told(dropped.clone()))))).collect();
        reap(Reaped::Objects(done), |what| {
            here += BATCH;
            drop(what);
        });
        most = most.max(REAPING.load(Ordering::Relaxed));
    }
    // (Other tests may hand things over meanwhile, in batches as small.)
    assert!(most < limit + BATCH, "the reaper's line held {most}, over {limit} and a batch of {BATCH}");
    assert!(here >= 10 * BATCH, "{here} things let go here, of {}", batches * BATCH);
    assert_eq!(*dropped.lock().unwrap(), here, "what was let go here went at once");
    assert!(REAPED_IN_PLACE.load(Ordering::Relaxed) - in_place_before >= here);
    drop(held);
    let all = batches * BATCH;
    let started = std::time::Instant::now();
    while *dropped.lock().unwrap() < all && started.elapsed() < std::time::Duration::from_secs(30) {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(*dropped.lock().unwrap(), all, "the reaper thread let go of what waited");
    // And took it off its line.
    while REAPING.load(Ordering::Relaxed) >= limit && started.elapsed() < std::time::Duration::from_secs(30) {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let line = REAPING.load(Ordering::Relaxed);
    assert!(line < limit, "the reaper's line still holds {line} of a bound of {limit}");
}

/// Without a reaper thread (`LEONIDA_REAPER=0`) what the host is done
/// with is let go of where it is, at once, as before.
#[test]
fn without_a_reaper_thread_the_host_lets_go_in_place() {
    let dropped = Arc::new(Mutex::new(0u64));
    let done: Vec<(u64, Retired)> = (0..3).map(|_| (0, Retired::Any(Box::new(Told(dropped.clone()))))).collect();
    let mut here = 0;
    reap_through(None, 4096, Reaped::Objects(done), |what| {
        here += what.count();
        drop(what);
    });
    assert_eq!(here, 3, "the batch came back to be let go here");
    assert_eq!(*dropped.lock().unwrap(), 3, "and went at once");
}

/// Lists' fronts take the host's way ([`fronts_let_go`]): to the reaper
/// thread, counted in its line, while it has room; let go of here, counted
/// as such, once it is full.
#[test]
fn lists_fronts_go_to_the_reaper_or_here() {
    let limit = reaper_limit();
    if super::reaper().is_none() || limit == 0 {
        eprintln!("no reaper thread or no bound (LEONIDA_REAPER, LEONIDA_REAPER_LIMIT): not tested");
        return;
    }
    // (A test before may have left the line full for the thread to empty.)
    let started = std::time::Instant::now();
    let held = loop {
        let held = REAPER_HELD.lock().unwrap_or_else(|e| e.into_inner());
        if REAPING.load(Ordering::Relaxed) + 5 < limit {
            break held;
        }
        drop(held);
        let line = REAPING.load(Ordering::Relaxed);
        assert!(started.elapsed() < std::time::Duration::from_secs(30), "the reaper's line stayed at {line} of {limit}");
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    let line = REAPING.load(Ordering::Relaxed);
    fronts_let_go((0..5).map(|_| ListFront::default()).collect());
    let handed = REAPING.load(Ordering::Relaxed) - line;
    REAPING.fetch_add(limit, Ordering::Relaxed);
    let in_place = REAPED_IN_PLACE.load(Ordering::Relaxed);
    fronts_let_go((0..7).map(|_| ListFront::default()).collect());
    let kept = REAPED_IN_PLACE.load(Ordering::Relaxed) - in_place;
    REAPING.fetch_sub(limit, Ordering::Relaxed);
    drop(held);
    assert_eq!(handed, 5, "handed to the reaper thread while its line had room");
    assert_eq!(kept, 7, "let go of here once it was full");
}

/// What the reaper thread takes is let go of and taken off its line, as
/// many things as each batch counts.
#[test]
fn the_reaper_thread_lets_go_and_takes_off_its_line() {
    use super::reap_one;
    let line = AtomicU64::new(10);
    let dropped = Arc::new(Mutex::new(0u64));
    reap_one(&line, Reaped::Objects((0..3).map(|_| (0, Retired::Any(Box::new(Told(dropped.clone()))))).collect()));
    assert_eq!((line.load(Ordering::Relaxed), *dropped.lock().unwrap()), (7, 3), "three retired objects");
    reap_one(&line, Reaped::Fronts((0..2).map(|_| ListFront::default()).collect()));
    assert_eq!(line.load(Ordering::Relaxed), 5, "two lists' fronts");
    reap_one(&line, Reaped::Lists(vec![(Vec::new(), Vec::new())]));
    assert_eq!(line.load(Ordering::Relaxed), 5, "a flight with no host list counts none");
}

/// The reaper thread takes a batch off its line once it has let go of it,
/// and also when letting go of it panics.
#[test]
fn a_batch_comes_off_the_line_even_if_letting_it_go_panics() {
    let line = AtomicU64::new(10);
    drop(Off(&line, 4));
    assert_eq!(line.load(Ordering::Relaxed), 6);
    let caught = std::panic::catch_unwind(|| {
        let _off = Off(&line, 6);
        panic!("a batch whose letting go panics");
    });
    assert!(caught.is_err());
    assert_eq!(line.load(Ordering::Relaxed), 0);
}

/// Who makes host objects, by the name of its thread.
#[cfg(feature = "diagnostics")]
#[test]
fn host_objects_are_counted_by_who_made_them() {
    use super::{MADE_BY, host, maker};
    assert_eq!(maker(None), 0);
    assert_eq!(maker(Some("main")), 0);
    assert_eq!(maker(Some("leonida-submit")), 1);
    assert_eq!(maker(Some("leonida-reaper")), 2);
    let Some(host) = host() else {
        eprintln!("no D3D12 device; host objects made not counted");
        return;
    };
    let count = |kind: usize| MADE_BY[kind][1].iter().map(|n| n.load(Ordering::Relaxed)).collect::<Vec<_>>();
    let (lists, preludes) = (count(0), count(1));
    std::thread::Builder::new()
        .name("leonida-submit".into())
        .spawn(move || {
            host.new_list().unwrap();
            host.make_prelude().unwrap();
        })
        .unwrap()
        .join()
        .unwrap();
    let (lists_after, preludes_after) = (count(0), count(1));
    assert!(lists_after[0] > lists[0] && lists_after[1] > lists[1], "a host list by the submitting thread: {lists:?} {lists_after:?}");
    assert!(preludes_after[0] > preludes[0] && preludes_after[1] > preludes[1], "a prelude: {preludes:?} {preludes_after:?}");
}

/// `LEONIDA_REAPER_LIMIT` is read from the environment.
#[test]
fn the_reaper_bound_comes_from_its_variable() {
    // SAFETY: the system locks the process's environment block; a test
    // that reads the bound meanwhile takes 1,234 as it, which it is written
    // for.
    unsafe { std::env::set_var("LEONIDA_REAPER_LIMIT", "1234") };
    let set = reaper_limit_set();
    unsafe { std::env::remove_var("LEONIDA_REAPER_LIMIT") };
    assert_eq!(set, 1234);
}

/// With `LEONIDA_AB` naming `LEONIDA_REAPER_LIMIT`: no bound in the phases
/// that have it off, the bound set (or the default) in the others; without
/// it, the bound set.
#[test]
fn the_reaper_bound_in_an_ab_phase() {
    assert_eq!(limit_in_phase(None, 4096), 4096);
    assert_eq!(limit_in_phase(None, 0), 0);
    assert_eq!(limit_in_phase(Some(false), 4096), 0);
    assert_eq!(limit_in_phase(Some(false), 0), 0);
    assert_eq!(limit_in_phase(Some(true), 5000), 5000);
    assert_eq!(limit_in_phase(Some(true), 0), REAPER_LIMIT);
}

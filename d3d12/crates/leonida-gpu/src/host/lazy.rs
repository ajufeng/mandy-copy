//! Fewer compares of big copies in the card's memory (`LEONIDA_LAZY_COMPARE=1`, off by default; `LEONIDA_AB`
//! can turn it while the title runs).
//!
//! A copy whose shader writes are declared is compared on the card after every submission, every declared
//! piece. For a big copy (the constants heap, 100 to 174 MB) that is some 100 MB of the card's reads a frame to
//! find a few MB that shaders wrote. With this switch, of a copy at least `LEONIDA_LAZY_COMPARE_MB` large (64 by
//! default), a submission compares only:
//!
//! - the pieces found written lately ("hot", for `LEONIDA_LAZY_HOT` compares, 64 by default, after the last time
//!   one was found written);
//! - the pieces about to be sent up that were left out of a compare since their last one ("forced": they are not
//!   hashed again when sent, so the compare still sees what shaders wrote there before);
//! - the next `LEONIDA_LAZY_SWEEP` pieces (128 by default) of those left out, in turn, so a piece written for the
//!   first time is found within a sweep of the copy.
//!
//! The other declared pieces are left out and marked pending; their hashes stay as they were, so what shaders
//! wrote there is found when the sweep or a send reaches them. These compares store the hashes they make
//! (mode 2), so a piece the CPU sent up and nothing wrote is not found again. What is found is fetched and merged
//! as before: a merge takes only the bytes that differ from the CPU's side, so a piece found that nothing wrote
//! costs a fetch and nothing else. Left out: shader bytes in a 4 KiB page that the CPU sends up before the
//! piece's compare are lost.
//!
//! A piece left out keeps a hash older than what the card wrote there, and a send hashes whole pieces again: the
//! card's write would be lost for good if a send of another page of the piece hashed it again before a compare
//! saw it. So the choosing is driven by the copy's own state, not by the switch alone. Turned off while the title
//! runs (`LEONIDA_AB`), a copy that still has pieces pending or forced goes on holding back the hashes of its
//! pending pieces after a send, compares every declared piece, and in its next submission compares all its
//! pending and forced pieces at once (the sweep without a limit); only when none is left does it go back to the
//! plain way ([`Mode::Drain`], then [`Mode::Off`]).
//!
//! The delay: a piece written for the first time that is cold (not written lately) is found when the sweep or a
//! send reaches it. The sweep takes `LEONIDA_LAZY_SWEEP` pending pieces of a copy in each submission that declares
//! it or sends to it: for 174 MB (2 784 pieces) and 128 a sweep, up to about 22 such submissions. A cold piece of
//! a copy that is neither declared nor sent to any more is never found. Its bytes are as the title had them
//! until then. Darner has the same limit.
//!
//! The counters are a line every 5 s: pieces compared by kind, pieces left out (the hashing not done), found,
//! the card's reads avoided and made per frame, and the time spent choosing on the submitting thread.
//!
//! Ported from Darner crates/darner-gpu/src/host/lazy.rs (GPL-3.0-or-later), commit
//! a3c19c8651085b0e6b2415b10d6f6f5129a9a765. Not ported: its `DARNER_LAZY_NARROW` (the steps that wait for
//! flights counting only the hot pieces), a change of its own to be measured apart.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::shadow::{CardSpan, Shadow};

/// The bytes of a piece, as the compare cuts them.
const PIECE: u64 = 64 << 10;

/// Whether big copies are compared lazily now (`LEONIDA_AB` can change it while the title runs). A submission reads
/// it once and gives the value to every step ([`mode`]).
pub(super) fn enabled() -> bool {
    crate::asked!("LEONIDA_LAZY_COMPARE")
}

/// The smallest copy (bytes) taken this way. Read, and logged, the first time the switch is seen on.
fn min() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| {
        let min = parse_mb(std::env::var("LEONIDA_LAZY_COMPARE_MB").ok().as_deref());
        tracing::info!(
            mb = min >> 20,
            hot = hot_life(),
            sweep = sweep_len(),
            "copies in the card's memory this large are compared only where written lately, before a send, and in a \
             sweep (LEONIDA_LAZY_COMPARE)"
        );
        min
    })
}

/// `LEONIDA_LAZY_COMPARE_MB` as bytes: a whole number of MiB above 0, else 64.
fn parse_mb(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).filter(|&mb| mb > 0).unwrap_or(64) << 20
}

fn hot_life() -> u8 {
    static N: OnceLock<u8> = OnceLock::new();
    *N.get_or_init(|| parse_hot(std::env::var("LEONIDA_LAZY_HOT").ok().as_deref()))
}

/// `LEONIDA_LAZY_HOT`: compares a piece found written stays hot for, 1 to 255, else 64.
fn parse_hot(value: Option<&str>) -> u8 {
    value.and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0).unwrap_or(64)
}

fn sweep_len() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| parse_sweep(std::env::var("LEONIDA_LAZY_SWEEP").ok().as_deref()))
}

/// `LEONIDA_LAZY_SWEEP`: pieces of a copy the sweep takes in a submission, else 128 (0 is allowed: no sweep).
fn parse_sweep(value: Option<&str>) -> usize {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(128)
}

/// How a copy is compared in a submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// Every declared piece, as before; nothing is held back.
    Off,
    /// Only the pieces [`select`] and [`sweep`] pick.
    Lazy,
    /// The switch is off, but pieces are still pending or forced: sends still hold back their hashes, every
    /// declared piece is compared, and [`sweep`] takes all that is left.
    Drain,
}

/// The mode of a copy of `len` bytes with `tracker` (if any), `enabled` being the switch as the submission read it.
fn mode_of(enabled: bool, len: u64, min: impl FnOnce() -> u64, tracker: Option<&Tracker>) -> Mode {
    if enabled && len >= min() {
        Mode::Lazy
    } else if tracker.is_some_and(Tracker::has_work) {
        Mode::Drain
    } else {
        Mode::Off
    }
}

/// The mode of `shadow`; `enabled` is [`enabled`], read once by the submission.
pub(super) fn mode(shadow: &Shadow, enabled: bool) -> Mode {
    let states = STATES.lock().unwrap_or_else(|e| e.into_inner());
    mode_of(enabled, shadow.span().1, min, states.as_ref().and_then(|s| s.get(&shadow.id())))
}

/// Whether any copy has a state: with the switch off, only then can a copy be draining.
pub(super) fn tracking() -> bool {
    STATES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|s| !s.is_empty())
}

/// The copy's hashes were all made again (its bytes from before, whole): nothing is pending any more.
pub(super) fn reset(shadow: &Shadow) {
    if let Some(state) = STATES.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|s| s.get_mut(&shadow.id())) {
        state.pending.iter_mut().for_each(|p| *p = false);
        state.forced.iter_mut().for_each(|p| *p = false);
    }
}

/// Every piece of the declared `span` is compared (and its hash stored) here: none of them is pending.
pub(super) fn compared_whole(shadow: &Shadow, span: &CardSpan) {
    with(shadow, |state| state.compared_whole(span.first, span.pieces));
}

/// What is known of one copy's pieces. The choices are made here, apart from the copy, so that they can be tested
/// without a card.
#[derive(Default)]
struct Tracker {
    /// Per piece: compares left while it counts as written lately.
    hot: Vec<u8>,
    /// Per piece: left out of a compare since it was last compared.
    pending: Vec<bool>,
    /// Per piece: pending and sent up without being hashed again.
    forced: Vec<bool>,
    cursor: usize,
}

/// What a `Tracker::select` or `Tracker::sweep` chose, for the counters.
#[derive(Default, Debug, PartialEq, Eq)]
struct Chosen {
    forced: u64,
    swept: u64,
}

impl Tracker {
    fn sized(&mut self, pieces: usize) {
        if self.hot.len() < pieces {
            self.hot.resize(pieces, 0);
            self.pending.resize(pieces, false);
            self.forced.resize(pieces, false);
        }
    }

    /// Whether pieces are pending or forced: their hashes are old, and what the card wrote there is not found yet.
    fn has_work(&self) -> bool {
        self.pending.iter().chain(&self.forced).any(|&p| p)
    }

    /// Pieces `first..first + count` are all compared now.
    fn compared_whole(&mut self, first: u32, count: u32) {
        for p in first as usize..(first + count) as usize {
            if let (Some(pending), Some(forced)) = (self.pending.get_mut(p), self.forced.get_mut(p)) {
                *pending = false;
                *forced = false;
            }
        }
    }

    /// Of the sorted `pieces` about to be hashed again after a send: those not pending. The pending ones keep
    /// their hashes and are forced into this submission's compare.
    fn hold_back(&mut self, pieces: impl Iterator<Item = u32>) -> Vec<u32> {
        let mut kept = Vec::new();
        for piece in pieces {
            let p = piece as usize;
            if self.pending.get(p).copied().unwrap_or(false) {
                self.forced[p] = true;
            } else {
                kept.push(piece);
            }
        }
        kept.sort_unstable();
        kept.dedup();
        kept
    }

    /// Of a declared span of `count` pieces from `first`: the runs `[i0, i1)` of its pieces (by index in the span)
    /// to compare now, with how many that is and how many are left out (marked pending).
    fn select(&mut self, first: u32, count: u32) -> (Vec<(u32, u32)>, u64, u64) {
        let mut out: Vec<(u32, u32)> = Vec::new();
        let (mut now, mut left) = (0u64, 0u64);
        for i in 0..count {
            let p = (first + i) as usize;
            let Some(&hot) = self.hot.get(p) else {
                continue;
            };
            if hot > 0 || self.forced[p] {
                self.pending[p] = false;
                self.forced[p] = false;
                now += 1;
                match out.last_mut() {
                    Some(last) if last.1 == i => last.1 = i + 1,
                    _ => out.push((i, i + 1)),
                }
            } else {
                self.pending[p] = true;
                left += 1;
            }
        }
        (out, now, left)
    }

    /// After the declared spans: the forced pieces still pending, and the next `sweep` pending pieces of the
    /// sweep (it goes round the copy), sorted and unique. `usize::MAX` takes all that are left.
    fn sweep(&mut self, sweep: usize) -> (Vec<u32>, Chosen) {
        let n = self.pending.len();
        let mut out = Vec::new();
        for (p, forced) in self.forced.iter_mut().enumerate() {
            if *forced {
                *forced = false;
                self.pending[p] = false;
                out.push(p as u32);
            }
        }
        let mut chosen = Chosen { forced: out.len() as u64, swept: 0 };
        let mut looked = 0;
        while (chosen.swept as usize) < sweep && looked < n {
            let p = self.cursor % n;
            self.cursor = (p + 1) % n;
            looked += 1;
            if self.pending[p] {
                self.pending[p] = false;
                out.push(p as u32);
                chosen.swept += 1;
            }
        }
        out.sort_unstable();
        out.dedup();
        (out, chosen)
    }

    /// Compared pieces `first..first + count` were found written (`flagged`, by index) or not: the first are hot
    /// for `life` compares, the others a compare cooler. Returns how many were found written.
    fn found(&mut self, first: u32, count: u32, life: u8, flagged: impl Fn(u32) -> bool) -> u64 {
        let mut hits = 0;
        for i in 0..count {
            let Some(hot) = self.hot.get_mut((first + i) as usize) else {
                continue;
            };
            if flagged(i) {
                *hot = life;
                hits += 1;
            } else {
                *hot = hot.saturating_sub(1);
            }
        }
        hits
    }
}

static STATES: Mutex<Option<HashMap<u64, Tracker>>> = Mutex::new(None);

/// Since the last line: pieces compared (hot, forced, swept), left out, found, and the nanoseconds spent choosing.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn with<R>(shadow: &Shadow, f: impl FnOnce(&mut Tracker) -> R) -> R {
    let pieces = pieces_of(shadow);
    let mut states = STATES.lock().unwrap_or_else(|e| e.into_inner());
    let state = states.get_or_insert_with(HashMap::new).entry(shadow.id()).or_default();
    state.sized(pieces);
    f(state)
}

/// How many pieces the copy has (piece 0 holds offset 0).
fn pieces_of(shadow: &Shadow) -> usize {
    let len = shadow.span().1 as usize;
    if len == 0 { 0 } else { shadow.card_piece_of(len - 1) as usize + 1 }
}

/// The offsets of the copy's piece `piece`.
fn piece_offsets(shadow: &Shadow, piece: u32) -> (usize, usize) {
    let full = shadow.card_run(0, usize::MAX);
    shadow.card_piece(&full, piece - full.first)
}

/// Contiguous stretches `[first, end)` of the sorted, unique `pieces`.
fn stretches(pieces: &[u32]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &p in pieces {
        match out.last_mut() {
            Some(last) if last.1 == p => last.1 = p + 1,
            _ => out.push((p, p + 1)),
        }
    }
    out
}

/// Contiguous runs of the sorted, unique `pieces`, as spans of the copy.
fn runs_of(shadow: &Shadow, pieces: &[u32]) -> Vec<CardSpan> {
    stretches(pieces)
        .into_iter()
        .filter_map(|(first, end)| {
            let lo = piece_offsets(shadow, first).0;
            let hi = piece_offsets(shadow, end - 1).1;
            (lo < hi).then(|| shadow.card_run(lo, hi))
        })
        .collect()
}

fn spent(started: Instant) {
    STATS[5].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// The hash passes after a send: of `runs`, the pending pieces are left out (and forced into this submission's
/// compare).
pub(super) fn hold_back(shadow: &Shadow, runs: Vec<CardSpan>) -> Vec<CardSpan> {
    let started = Instant::now();
    let kept = with(shadow, |state| state.hold_back(runs.iter().flat_map(|r| r.first..r.first + r.pieces)));
    let runs = runs_of(shadow, &kept);
    spent(started);
    runs
}

/// Of a declared `span` of the copy: the runs `[i0, i1)` of its pieces (by index in the span) to compare now; the
/// others are marked pending.
pub(super) fn select(shadow: &Shadow, span: &CardSpan) -> Vec<(u32, u32)> {
    let started = Instant::now();
    let (out, now, left) = with(shadow, |state| state.select(span.first, span.pieces));
    STATS[0].fetch_add(now, Ordering::Relaxed);
    STATS[3].fetch_add(left, Ordering::Relaxed);
    spent(started);
    out
}

/// After the declared spans: the copy's forced pieces still pending, and the next pending pieces of the sweep (all
/// that are left, in [`Mode::Drain`]), as spans to compare now.
pub(super) fn sweep(shadow: &Shadow, mode: Mode) -> Vec<CardSpan> {
    let started = Instant::now();
    let take = if mode == Mode::Drain { usize::MAX } else { sweep_len() };
    let (pieces, chosen) = with(shadow, |state| state.sweep(take));
    STATS[1].fetch_add(chosen.forced, Ordering::Relaxed);
    STATS[2].fetch_add(chosen.swept, Ordering::Relaxed);
    let runs = runs_of(shadow, &pieces);
    spent(started);
    runs
}

/// A compared piece of the copy was found written (`flagged`) or not.
pub(super) fn found(shadow: &Shadow, span: &CardSpan, flagged: impl Fn(u32) -> bool) {
    let life = hot_life();
    let hits = with(shadow, |state| state.found(span.first, span.pieces, life, flagged));
    STATS[4].fetch_add(hits, Ordering::Relaxed);
    log();
}

/// The line every 5 s, per frame: the card's reads made by the compares of lazy copies and those avoided.
fn log() {
    static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let frame = crate::frame::current();
    if last.is_some_and(|(t, _)| now.duration_since(t).as_secs() < 5) {
        return;
    }
    let Some((_, since)) = last.replace((now, frame)) else {
        return;
    };
    let frames = frame.saturating_sub(since).max(1) as f64;
    let [hot, forced, swept, left, found, ns] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed));
    let hot_now: usize = STATES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |s| s.values().map(|s| s.hot.iter().filter(|&&h| h > 0).count()).sum());
    let mb = |pieces: u64| (pieces * PIECE) as f64 / f64::from(1 << 20) / frames;
    tracing::info!(
        "lazy compares in the last {frames:.0} frames (LEONIDA_LAZY_COMPARE), per frame: {:.1} MB compared ({hot} pieces \
         as written lately, {forced} before a send, {swept} in the sweep, in all); {:.1} MB left out; {found} pieces found \
         written; {hot_now} pieces written lately now; {:.3} ms choosing",
        mb(hot + forced + swept),
        mb(left),
        ns as f64 / 1e6 / frames
    );
}

#[cfg(test)]
mod tests {
    use super::{Chosen, Mode, Tracker, mode_of, parse_hot, parse_mb, parse_sweep, stretches};

    fn tracker(pieces: usize) -> Tracker {
        let mut t = Tracker::default();
        t.sized(pieces);
        t
    }

    #[test]
    fn settings_have_defaults_and_ignore_nonsense() {
        assert_eq!(parse_mb(None), 64 << 20);
        assert_eq!(parse_mb(Some("128")), 128 << 20);
        assert_eq!(parse_mb(Some("0")), 64 << 20);
        assert_eq!(parse_mb(Some("many")), 64 << 20);
        assert_eq!(parse_hot(None), 64);
        assert_eq!(parse_hot(Some("0")), 64);
        assert_eq!(parse_hot(Some("300")), 64);
        assert_eq!(parse_hot(Some("8")), 8);
        assert_eq!(parse_sweep(None), 128);
        assert_eq!(parse_sweep(Some("0")), 0);
        assert_eq!(parse_sweep(Some("-1")), 128);
    }

    /// A copy never compared leaves everything out, marked pending; nothing is compared before a write is found.
    #[test]
    fn a_cold_span_is_left_out_whole() {
        let mut t = tracker(10);
        let (runs, now, left) = t.select(2, 5);
        assert!(runs.is_empty());
        assert_eq!((now, left), (0, 5));
        assert!(t.pending[2..7].iter().all(|&p| p));
        assert!(!t.pending[0] && !t.pending[7]);
    }

    /// Hot pieces are compared, in runs by index in the span; the cold ones between them are left out.
    #[test]
    fn hot_pieces_are_compared_in_runs() {
        let mut t = tracker(20);
        for p in [4, 5, 6, 9] {
            t.hot[p] = 3;
        }
        let (runs, now, left) = t.select(3, 8); // pieces 3..11
        assert_eq!(runs, vec![(1, 4), (6, 7)]);
        assert_eq!((now, left), (4, 4));
        assert!(t.pending[3] && t.pending[7] && t.pending[8] && t.pending[10]);
        assert!(!t.pending[4] && !t.pending[9]);
    }

    /// A piece found written is hot for `life` compares and cools by one for each compare that finds it unchanged.
    #[test]
    fn a_found_piece_stays_hot_then_cools() {
        let mut t = tracker(4);
        assert_eq!(t.found(0, 4, 3, |i| i == 1), 1);
        assert_eq!(t.hot, vec![0, 3, 0, 0]);
        for left in [2, 1, 0] {
            t.found(0, 4, 3, |_| false);
            assert_eq!(t.hot[1], left);
        }
        // Cold again: it is left out, and found by the sweep.
        let (runs, _, left) = t.select(0, 4);
        assert!(runs.is_empty());
        assert_eq!(left, 4);
    }

    /// The sweep takes the pending pieces in turn, round the copy, and no piece twice before all were taken.
    #[test]
    fn the_sweep_goes_round_the_copy() {
        let mut t = tracker(10);
        t.select(0, 10);
        let (first, chosen) = t.sweep(4);
        assert_eq!(first, vec![0, 1, 2, 3]);
        assert_eq!(chosen, Chosen { forced: 0, swept: 4 });
        let (second, _) = t.sweep(4);
        assert_eq!(second, vec![4, 5, 6, 7]);
        let (third, _) = t.sweep(4);
        assert_eq!(third, vec![8, 9]);
        // Nothing pending: nothing taken, and no endless looking.
        let (none, chosen) = t.sweep(4);
        assert!(none.is_empty());
        assert_eq!(chosen, Chosen::default());
        // Left out again, the pieces come round again from where the cursor stopped.
        t.select(0, 10);
        let (again, _) = t.sweep(3);
        assert_eq!(again.len(), 3);
        assert_eq!(again[0], 0);
    }

    #[test]
    fn a_sweep_of_zero_takes_only_forced_pieces() {
        let mut t = tracker(6);
        t.select(0, 6);
        assert_eq!(t.hold_back([2, 3].into_iter()), Vec::<u32>::new());
        let (pieces, chosen) = t.sweep(0);
        assert_eq!(pieces, vec![2, 3]);
        assert_eq!(chosen, Chosen { forced: 2, swept: 0 });
    }

    /// A send hashes again only the pieces that are not pending; the pending ones are forced into the compare,
    /// once, and are no longer pending after it.
    #[test]
    fn a_send_forces_pending_pieces_and_hashes_the_rest_again() {
        let mut t = tracker(8);
        t.hot[5] = 2;
        t.select(2, 4); // pieces 2..6: 2, 3, 4 pending; 5 hot
        let kept = t.hold_back([1, 2, 3, 5, 6, 7, 3].into_iter());
        assert_eq!(kept, vec![1, 5, 6, 7]);
        assert!(t.forced[2] && t.forced[3] && !t.forced[4] && !t.forced[5]);
        let (pieces, chosen) = t.sweep(0);
        assert_eq!(pieces, vec![2, 3]);
        assert_eq!(chosen.forced, 2);
        assert!(!t.pending[2] && !t.pending[3] && t.pending[4]);
        // A forced piece found in a declared span is compared there, and not forced twice.
        t.select(2, 4);
        t.hold_back([4].into_iter());
        let (runs, now, _) = t.select(2, 4);
        assert_eq!(runs, vec![(2, 4)]); // the forced 4 and the hot 5, as one run
        assert_eq!(now, 2);
    }

    /// The switch turned off with pieces pending (`LEONIDA_AB`): a send of another page of a pending piece must not
    /// hash the piece again before a compare saw what the card wrote there; the copy drains, then goes plain.
    #[test]
    fn a_send_after_the_switch_goes_off_still_holds_pending_pieces_back() {
        const BIG: u64 = 100 << 20;
        let min = || 64 << 20;
        let mut t = tracker(10);
        assert_eq!(mode_of(true, BIG, min, Some(&t)), Mode::Lazy);
        t.select(0, 10); // all cold: pending, hashes old
        // Off now. Without the state, the copy would be Off and its sends would hash whole pieces again.
        assert_eq!(mode_of(false, BIG, min, Some(&t)), Mode::Drain);
        let kept = t.hold_back([3, 4].into_iter());
        assert!(kept.is_empty(), "pending pieces are not hashed again by a send");
        assert!(t.forced[3] && t.forced[4]);
        // A small copy, or one never tracked, is plain.
        assert_eq!(mode_of(false, 1 << 20, min, None), Mode::Off);
        assert_eq!(mode_of(false, BIG, min, Some(&tracker(10))), Mode::Off);
        // The drain: all that is pending or forced comes in one sweep, and then the copy is plain.
        let (pieces, chosen) = t.sweep(usize::MAX);
        assert_eq!(pieces, (0..10).collect::<Vec<u32>>());
        assert_eq!(chosen.forced + chosen.swept, 10);
        assert!(!t.has_work());
        assert_eq!(mode_of(false, BIG, min, Some(&t)), Mode::Off);
        // Switched on again, it is lazy.
        assert_eq!(mode_of(true, BIG, min, Some(&t)), Mode::Lazy);
    }

    /// Pieces compared whole (declared while draining, or the copy's hashes made again) are no longer pending.
    #[test]
    fn pieces_compared_whole_are_not_pending() {
        let mut t = tracker(6);
        t.select(0, 6);
        t.forced[1] = true;
        t.compared_whole(1, 3);
        assert_eq!(t.pending, vec![true, false, false, false, true, true]);
        assert!(!t.forced[1]);
        t.compared_whole(4, 10); // past the end: ignored
        assert_eq!(t.pending, vec![true, false, false, false, false, false]);
    }

    #[test]
    fn pieces_beyond_the_known_ones_are_ignored() {
        let mut t = tracker(3);
        let (runs, now, left) = t.select(2, 4);
        assert!(runs.is_empty());
        assert_eq!((now, left), (0, 1));
        assert_eq!(t.found(1, 6, 5, |_| true), 2);
    }

    #[test]
    fn stretches_cut_where_pieces_are_missing() {
        assert_eq!(stretches(&[1, 2, 3, 7, 9, 10]), vec![(1, 4), (7, 8), (9, 11)]);
        assert!(stretches(&[]).is_empty());
    }
}

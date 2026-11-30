//! The next submission's host copies brought up to date early, on the helper
//! threads, while this one is being finished and sent (`LEONIDA_REFRESH_NEXT=1`;
//! off by default; `LEONIDA_AB` can name it).
//!
//! With the line of submissions ([`crate::queue::next_lists`]) the next
//! submission is known while this one waits for the heaps' records, is sent,
//! and while the next waits for its lock, its flights and the sweep. Its
//! refreshes in front of its steps ([`front::FrontPlan`], as
//! `LEONIDA_STREAM_FRONT` plans them) are done then by the threads that have
//! nothing else to do ([`crate::shadow::idle_post`]). Its own preparing is not
//! changed: it asks the write watch, plans and refreshes everything as
//! before, and finds less to copy. Early work only makes bytes arrive sooner.
//!
//! Why that holds:
//!
//! - It begins after this submission's last touch of the copies (its
//!   refreshes, snapshots, declared writes and sends taken), and it is ended
//!   ([`join`]) in the next submission before its write-watch asking: none of
//!   that submission's own steps meets it.
//! - Each refresh is [`Shadow::update`], as any thread's: its own asking
//!   under a fresh number (`crate::watch::writes`), never the submission's
//!   standing one (that ended with this submission's refreshes, and the next
//!   one's begins after the join). A page the title writes after that asking
//!   is noted by a later one with a higher number, the next submission's,
//!   which copies it again.
//! - Copies that shaders of a submission not landed yet may write
//!   ([`Shadow::writes_pending`]: this one's declared writes among them) are
//!   left alone, looked at again just before each refresh: only the
//!   submitting thread declares writes, and the next one does so after the
//!   join. So are copies in place, copies not asked about ahead (view memory
//!   the guards watch), and everything while `LEONIDA_UPCHECK` looks.
//! - The next submission's lists are read in the line, in place, until the
//!   plan is made; the line's thread takes nothing out of it before the plan
//!   is made or given up ([`lane_moves`]).
//! - A copy one of them names is not let go of by the sweep (each span holds
//!   its copy).

use super::*;
use crate::shadow::Shadow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize};

/// Whether the next submission's copies are refreshed early (see the module).
pub(super) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("LEONIDA_REFRESH_NEXT") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_REFRESH_NEXT").is_some_and(|v| v == "1"))
}

/// [`Early::stage`]: not planned yet, being planned, planned, given up.
const WAITING: u8 = 0;
const PLANNING: u8 = 1;
const PLANNED: u8 = 2;
const GIVEN_UP: u8 = 3;

type Span = (Arc<Shadow>, usize, usize);

/// One early refresh of a submission's copies.
pub(super) struct Early {
    /// The lists (their addresses) while [`WAITING`] or [`PLANNING`]: valid
    /// until [`lane_moves`] or [`join`] sees the stage leave those.
    lists: Vec<usize>,
    stage: AtomicU8,
    /// Told when the stage leaves [`PLANNING`].
    planned: (Mutex<()>, std::sync::Condvar),
    spans: OnceLock<Vec<Span>>,
    /// The next span to take.
    next: AtomicUsize,
    /// Spans not done yet, and the word that none is left.
    left: (Mutex<usize>, std::sync::Condvar),
    /// Spans refreshed (copied something or not), bytes copied, spans left
    /// alone, nanoseconds of the threads in refreshes.
    counts: [AtomicU64; 4],
}

impl Early {
    fn of_lists(lists: Vec<usize>) -> Arc<Early> {
        Arc::new(Early {
            lists,
            stage: AtomicU8::new(WAITING),
            planned: (Mutex::new(()), std::sync::Condvar::new()),
            spans: OnceLock::new(),
            next: AtomicUsize::new(0),
            left: (Mutex::new(0), std::sync::Condvar::new()),
            counts: [const { AtomicU64::new(0) }; 4],
        })
    }

    /// Planned already, of `spans` (the tests').
    #[cfg(test)]
    pub(super) fn of_spans(spans: Vec<Span>) -> Arc<Early> {
        let early = Early::of_lists(Vec::new());
        early.set_plan(spans.into_iter().filter(|(shadow, ..)| eligible(shadow)).collect());
        early
    }

    fn set_plan(&self, spans: Vec<Span>) {
        *self.left.0.lock().unwrap_or_else(|e| e.into_inner()) = spans.len();
        let _ = self.spans.set(spans);
        let _told = self.planned.0.lock().unwrap_or_else(|e| e.into_inner());
        self.stage.store(PLANNED, Ordering::Release);
        self.planned.1.notify_all();
    }

    /// The plan, from the lists ([`PLANNING`], taken by this thread).
    fn plan(&self) {
        let _planning = crate::timeline::span("refreshes of the next submission: planned");
        let mut front = front::FrontPlan::new();
        for &list in &self.lists {
            // SAFETY: the stage is `PLANNING`, so the line takes nothing out
            // and the list stays where it is (`lane_moves`, `join`).
            let list = unsafe { &*(list as *const HostList) };
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, at, len) => {
                        front.refresh(Arc::as_ptr(shadow) as usize, *at, *at + *len, || shadow.clone());
                    }
                    Step::GpuWrite(shadow, ..) => front.write(Arc::as_ptr(shadow) as usize),
                    _ => {}
                }
            }
        }
        let spans: Vec<Span> = front.into_spans().filter(|(shadow, ..)| eligible(shadow)).collect();
        self.set_plan(spans);
        // Pieces to take now.
        crate::shadow::idle_wake();
    }

    /// Waits while the plan is being made.
    fn wait_planned(&self) {
        let mut told = self.planned.0.lock().unwrap_or_else(|e| e.into_inner());
        while self.stage.load(Ordering::Acquire) == PLANNING {
            told = self.planned.1.wait(told).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Not planned yet: given up (the lists may move). Being planned: waited
    /// for. Whether it was given up now.
    fn settle(&self) -> bool {
        if self.stage.compare_exchange(WAITING, GIVEN_UP, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            let _told = self.planned.0.lock().unwrap_or_else(|e| e.into_inner());
            self.planned.1.notify_all();
            return true;
        }
        self.wait_planned();
        false
    }

    /// Refreshes one span, if one is left to take; whether one was.
    fn refresh_one(&self) -> bool {
        let Some(spans) = self.spans.get() else {
            return false;
        };
        let i = self.next.fetch_add(1, Ordering::AcqRel);
        let Some((shadow, from, to)) = spans.get(i) else {
            return false;
        };
        let started = std::time::Instant::now();
        // (Looked at again: a flight may not write it, as when planned.)
        if eligible(shadow) {
            let _one = crate::timeline::span("a copy's refresh, early");
            let copied = if shadow.nothing_new(*from, *to - *from) { 0 } else { shadow.update(*from, *to - *from) };
            self.counts[0].fetch_add(1, Ordering::Relaxed);
            self.counts[1].fetch_add(copied as u64, Ordering::Relaxed);
        } else {
            self.counts[2].fetch_add(1, Ordering::Relaxed);
        }
        self.counts[3].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let mut left = self.left.0.lock().unwrap_or_else(|e| e.into_inner());
        *left -= 1;
        if *left == 0 {
            self.left.1.notify_all();
        }
        true
    }

    /// The spans refreshed so far (the tests').
    #[cfg(test)]
    pub(super) fn refreshed(&self) -> u64 {
        self.counts[0].load(Ordering::Relaxed)
    }

    /// Ends it on this thread: what is left of it done here, and what other
    /// threads took waited for. The spans done here.
    pub(super) fn end(&self) -> u64 {
        self.settle();
        if self.stage.load(Ordering::Acquire) != PLANNED {
            return 0;
        }
        let mut here = 0;
        while self.refresh_one() {
            here += 1;
        }
        let mut left = self.left.0.lock().unwrap_or_else(|e| e.into_inner());
        while *left > 0 {
            left = self.left.1.wait(left).unwrap_or_else(|e| e.into_inner());
        }
        here
    }
}

impl crate::shadow::IdleWork for Early {
    fn more(&self) -> bool {
        match self.stage.load(Ordering::Acquire) {
            WAITING => true,
            PLANNED => self.spans.get().is_some_and(|spans| self.next.load(Ordering::Acquire) < spans.len()),
            _ => false,
        }
    }

    fn piece(&self) -> bool {
        match self.stage.load(Ordering::Acquire) {
            WAITING => {
                if self.stage.compare_exchange(WAITING, PLANNING, Ordering::AcqRel, Ordering::Acquire).is_err() {
                    return false;
                }
                self.plan();
                true
            }
            PLANNED => self.refresh_one(),
            _ => false,
        }
    }
}

/// Whether a copy may be refreshed early (see the module).
fn eligible(shadow: &Shadow) -> bool {
    !shadow.in_place() && shadow.asked_ahead() && !shadow.writes_pending()
}

/// The early refresh under way, if one is.
static CURRENT: Mutex<Option<Arc<Early>>> = Mutex::new(None);

/// Its lists are read in place, not planned yet ([`lane_moves`]).
static PINNED: AtomicBool = AtomicBool::new(false);

/// Since the last frame-rate line: early refreshes begun, spans planned,
/// spans refreshed, bytes copied, spans left alone, nanoseconds of the
/// threads, spans left to the next submission at its join, nanoseconds it
/// waited there, early refreshes given up before their plan.
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// At the end of a submission's last touch of the copies (refreshes,
/// snapshots, declared writes, sends taken): the next submission's copies
/// begin to be refreshed early, if it is known.
pub(super) fn start() {
    if !on() || upcheck::on() {
        return;
    }
    // (One at a time: one left over is ended first.)
    join();
    let Some(lists) = crate::queue::next_lists(|lists| lists.iter().map(|&l| std::ptr::from_ref(l) as usize).collect::<Vec<usize>>())
    else {
        return;
    };
    if lists.is_empty() {
        return;
    }
    let early = Early::of_lists(lists);
    PINNED.store(true, Ordering::Release);
    *CURRENT.lock().unwrap_or_else(|e| e.into_inner()) = Some(early.clone());
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    crate::shadow::idle_post(early);
}

/// The line is about to take something out of itself: an early refresh whose
/// lists are not planned yet gives up, one being planned is waited for.
pub(crate) fn lane_moves() {
    if !PINNED.load(Ordering::Acquire) {
        return;
    }
    let early = CURRENT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(early) = early
        && early.settle()
    {
        COUNTS[8].fetch_add(1, Ordering::Relaxed);
    }
    PINNED.store(false, Ordering::Release);
}

/// In a submission, before its write-watch asking: the early refresh under
/// way is ended (what is left of it done on this thread).
pub(super) fn join() {
    let Some(early) = CURRENT.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    crate::shadow::idle_clear();
    let waited = std::time::Instant::now();
    let given_up = early.settle();
    PINNED.store(false, Ordering::Release);
    let here = early.end();
    let planned = early.spans.get().map_or(0, Vec::len) as u64;
    COUNTS[1].fetch_add(planned, Ordering::Relaxed);
    for (to, from) in [(2, 0), (3, 1), (4, 2), (5, 3)] {
        COUNTS[to].fetch_add(early.counts[from].load(Ordering::Relaxed), Ordering::Relaxed);
    }
    COUNTS[6].fetch_add(here, Ordering::Relaxed);
    COUNTS[7].fetch_add(waited.elapsed().as_nanos() as u64, Ordering::Relaxed);
    COUNTS[8].fetch_add(u64::from(given_up), Ordering::Relaxed);
}

/// For the frame-rate line, per frame.
#[cfg(feature = "diagnostics")]
pub(super) fn line(frames: f64) {
    let c: Vec<f64> = COUNTS.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if !on() && c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "refreshes of the next submission early per frame (LEONIDA_REFRESH_NEXT is {}): {:.1} begun ({:.1} given up before their \
         plan), {:.0} spans planned, {:.0} refreshed ({:.2} MB copied), {:.0} left alone, {:.2} ms of the threads; at the join {:.0} \
         spans left to the submission, {:.2} ms",
        if on() { "on" } else { "off" },
        c[0],
        c[8],
        c[1],
        c[2],
        c[3] / (1 << 20) as f64,
        c[4],
        c[5] / 1e6,
        c[6],
        c[7] / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::{Early, GIVEN_UP};
    use crate::shadow::IdleWork;
    use std::sync::atomic::Ordering;

    /// One whose lists were not planned yet gives up when the line moves: no
    /// thread takes a piece of it, and its end does nothing.
    #[test]
    fn an_early_refresh_not_planned_gives_up() {
        let early = Early::of_lists(Vec::new());
        assert!(early.more());
        assert!(early.settle());
        assert_eq!(early.stage.load(Ordering::Acquire), GIVEN_UP);
        assert!(!early.more());
        assert!(!early.piece());
        assert_eq!(early.end(), 0);
    }

    /// One planned with nothing to refresh ends at once.
    #[test]
    fn an_early_refresh_of_nothing_ends_at_once() {
        let early = Early::of_spans(Vec::new());
        assert!(!early.more());
        assert!(!early.settle());
        assert_eq!(early.end(), 0);
    }
}

//! `LEONIDA_INDIRECT_CENSUS=1`: the argument clamps a frame records, counted.
//!
//! Every indirect execution is clamped before it runs, by a compute pass of ours ([`super`]):
//! one pass clamps many records when they are batched ([`super::batch`]), and an execution that
//! cannot be batched gets a pass of its own ([`super::bound_packed`], [`super::bound_ahead`]).
//! A frame was counted at about 948 passes, 3.9 ms of its 55.7 ms, and which passes remain and
//! why they are not batched was not known.
//!
//! This counts them, and writes one line to the log every 300 presented frames:
//!
//! ```text
//! indirect-clamp: frames=300 passes=284400 per_frame=948 batched=6000 single=278400 with_count=278400 by_reason{count=278400, records=0, in_place=0, off=0, no_batch=0, no_room=0} by_kind{draw=0, indexed=0, dispatch=284400, mesh=0}
//! ```
//!
//! Every number but `frames` and `per_frame` is the total over those `frames` (948 passes a
//! presented frame make 284400); `per_frame` is `passes` for one presented frame, rounded.
//!
//! `batched` counts the passes of [`super::batch`] (one each, for the execution that opened it;
//! `by_kind` puts such a pass with that execution's kind) and `single` the passes recorded for
//! one execution alone, by the condition that kept it out of a batch ([`why`]) or, for an
//! execution no condition turned away, by what the batch attempt was missing ([`Why::NoBatch`],
//! [`Why::NoRoom`]), and with or without a count buffer. `by_kind` counts every pass, batched and
//! single.
//!
//! A batch also ends for a record a shader behind its pass may write, at the title's wait for
//! earlier writes, at a copy, and at a shader whose stores are not all declared: the execution
//! behind that opens a new batch pass, which is counted in `batched`, not in a single reason
//! (`LEONIDA_BATCH_WHY=1` names those causes; `copystat`'s `IndirectBounded` counts both kinds of
//! pass together).
//!
//! Off unless `LEONIDA_INDIRECT_CENSUS=1`: each hook is one load of a `OnceLock<bool>` and then
//! returns, and the counters are not touched. It changes no clamp, no batch and nothing the card
//! runs.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The presented frames one line covers.
const LINE_EVERY: u64 = 300;

/// The kinds of execution a clamp pass is for (PC argument numbering: 0 draw, 1 indexed draw,
/// 2 dispatch, 10 mesh dispatch), as the line's columns.
const KINDS: usize = 4;
const DRAW: usize = 0;
const INDEXED: usize = 1;
const DISPATCH: usize = 2;
const MESH: usize = 3;

/// Why a pass was recorded for one execution alone rather than in a batch: one for each
/// condition of `State::execute_indirect` (`draw.rs`) that keeps an execution out of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// The call gives a count buffer: the batch cannot clamp records the title may not run.
    Count,
    /// The call asks for several records at once (`max != 1`).
    Records,
    /// The arguments (or the count) lie in title memory the card reads in place, and the list
    /// clamps such an execution alone (`in_place_order`).
    InPlace,
    /// Batches are off (`LEONIDA_INDIRECT_BATCH=0`), so every pass is a single one.
    Off,
    /// The execution could have been batched, but no batch pass could be opened for it (no
    /// clamp pass, budget or scratch place to open one with).
    NoBatch,
    /// A batch pass was opened for it, but that pass's table did not take the record.
    NoRoom,
}

impl Why {
    /// Every reason, in the order the line gives them.
    const ALL: [Why; 6] = [Why::Count, Why::Records, Why::InPlace, Why::Off, Why::NoBatch, Why::NoRoom];

    /// Its index among [`Why::ALL`].
    fn index(self) -> usize {
        match self {
            Why::Count => 0,
            Why::Records => 1,
            Why::InPlace => 2,
            Why::Off => 3,
            Why::NoBatch => 4,
            Why::NoRoom => 5,
        }
    }

    /// Its name in the line.
    fn name(self) -> &'static str {
        match self {
            Why::Count => "count",
            Why::Records => "records",
            Why::InPlace => "in_place",
            Why::Off => "off",
            Why::NoBatch => "no_batch",
            Why::NoRoom => "no_room",
        }
    }
}

const REASONS: usize = Why::ALL.len();

/// The reason an execution clamped alone is so, from the conditions `State::execute_indirect`
/// tests, in its order: in place first (it clears the batch before asking), then batches off,
/// then a call of several records, then a count buffer. `None` if no condition turned the
/// execution away: whether it then got a batch is the batch attempt's answer ([`Why::NoBatch`],
/// [`Why::NoRoom`]).
pub(crate) fn why(alone: bool, batches: u8, max: u32, counted: bool) -> Option<Why> {
    if alone {
        Some(Why::InPlace)
    } else if batches == 0 {
        Some(Why::Off)
    } else if max != 1 {
        Some(Why::Records)
    } else if counted {
        Some(Why::Count)
    } else {
        None
    }
}

/// The column of `kind` in the line. No other kind reaches a clamp (`State::execute_indirect`
/// turns executions of another kind away before one is recorded).
fn kind_of(kind: u32) -> usize {
    match kind {
        0 => DRAW,
        1 => INDEXED,
        2 => DISPATCH,
        10 => MESH,
        _ => MESH,
    }
}

/// The passes recorded since the last line, by kind and reason.
struct Census {
    /// The passes of [`super::batch`], by the kind of the execution that opened them.
    batched: [AtomicU64; KINDS],
    /// The passes recorded for one execution alone: reason, kind, and whether the call gives a
    /// count buffer.
    single: [AtomicU64; KINDS * REASONS * 2],
}

impl Census {
    const fn new() -> Self {
        Census {
            batched: [const { AtomicU64::new(0) }; KINDS],
            single: [const { AtomicU64::new(0) }; KINDS * REASONS * 2],
        }
    }

    fn batched(&self, kind: u32) {
        self.batched[kind_of(kind)].fetch_add(1, Relaxed);
    }

    fn single(&self, kind: u32, counted: bool, why: Why) {
        self.single[(why.index() * KINDS + kind_of(kind)) * 2 + usize::from(counted)].fetch_add(1, Relaxed);
    }

    /// The line for `frames` frames, taking the counters.
    fn line(&self, frames: u64) -> String {
        let batched: [u64; KINDS] = std::array::from_fn(|kind| self.batched[kind].swap(0, Relaxed));
        let single: [u64; KINDS * REASONS * 2] = std::array::from_fn(|i| self.single[i].swap(0, Relaxed));
        let at = |why: usize, kind: usize, counted: usize| single[(why * KINDS + kind) * 2 + counted];
        let of = |why: usize, kind: usize| at(why, kind, 0) + at(why, kind, 1);
        let with_count: u64 = (0..REASONS).map(|why| (0..KINDS).map(|kind| at(why, kind, 1)).sum::<u64>()).sum();
        // A batch pass with the kind of the execution that opened it; a single one with its own.
        let one = |kind: usize| batched[kind] + Why::ALL.iter().map(|why| of(why.index(), kind)).sum::<u64>();
        let reasons = Why::ALL
            .iter()
            .map(|why| format!("{}={}", why.name(), (0..KINDS).map(|kind| of(why.index(), kind)).sum::<u64>()))
            .collect::<Vec<_>>()
            .join(", ");
        let kinds = [("draw", DRAW), ("indexed", INDEXED), ("dispatch", DISPATCH), ("mesh", MESH)]
            .map(|(name, kind)| format!("{name}={}", one(kind)))
            .join(", ");
        let batched: u64 = batched.iter().sum();
        let single: u64 = single.iter().sum();
        let passes = batched + single;
        format!(
            "indirect-clamp: frames={frames} passes={passes} per_frame={} batched={batched} single={single} with_count={with_count} \
             by_reason{{{reasons}}} by_kind{{{kinds}}}",
            (passes + frames / 2) / frames
        )
    }
}

/// The counters of the run.
static CENSUS: Census = Census::new();

/// The frames presented since the last line.
static SINCE_LINE: AtomicU64 = AtomicU64::new(0);

/// Whether `LEONIDA_INDIRECT_CENSUS`' value turns the census on: `1` alone does.
fn asked(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// Whether the census is on, read once.
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| asked(std::env::var_os("LEONIDA_INDIRECT_CENSUS").as_deref()))
}

/// A batch pass was recorded, for the execution of `kind` that opened it.
pub(crate) fn batched(kind: u32) {
    if on() {
        CENSUS.batched(kind);
    }
}

/// A pass was recorded for one execution of `kind`, alone; `why` gives its reason, asked only
/// when the census is on (it reads the batch setting and the batch result).
pub(crate) fn single(kind: u32, counted: bool, why: impl FnOnce() -> Why) {
    if on() {
        CENSUS.single(kind, counted, why());
    }
}

/// The line for the frame just presented, if it is the [`LINE_EVERY`]th since the last one.
fn tick(since: &AtomicU64) -> Option<String> {
    if since.fetch_add(1, Relaxed) + 1 < LINE_EVERY {
        return None;
    }
    since.store(0, Relaxed);
    Some(CENSUS.line(LINE_EVERY))
}

/// A frame was presented: every [`LINE_EVERY`], the line.
pub(crate) fn frame() {
    if !on() {
        return;
    }
    if let Some(line) = tick(&SINCE_LINE) {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The conditions `execute_indirect` tests, in its order: in place, batches off, several
    /// records, a count buffer; an execution that fails none of them belongs in a batch.
    #[test]
    fn an_execution_alone_says_which_condition_kept_it_out_of_a_batch() {
        assert_eq!(why(false, 1, 1, false), None, "one record, no count, batches on");
        assert_eq!(why(false, 4, 1, false), None, "any batch setting above 0 batches it");
        assert_eq!(why(true, 1, 1, false), Some(Why::InPlace));
        assert_eq!(why(true, 0, 3, true), Some(Why::InPlace), "in place comes first");
        assert_eq!(why(false, 0, 1, false), Some(Why::Off));
        assert_eq!(why(false, 0, 3, true), Some(Why::Off), "off before the count buffer");
        assert_eq!(why(false, 1, 1, true), Some(Why::Count));
        assert_eq!(why(false, 1, 3, true), Some(Why::Records), "several records come first");
        assert_eq!(why(false, 1, 3, false), Some(Why::Records));
        assert_eq!(why(false, 1, 0, false), Some(Why::Records), "a call of no record is not one");
    }

    /// Dummy records through the classifier and the counters: the line's values, one per reason,
    /// with the count buffer's, and by kind. A second line takes what the first left.
    #[test]
    fn the_line_says_what_the_passes_were() {
        assert_eq!(LINE_EVERY, 300, "one line every 300 presented frames");
        let c = Census::new();
        // Two batch passes, opened by a draw and by a mesh dispatch.
        c.batched(0);
        c.batched(10);
        // One execution per reason: kind, count buffer, and the reason.
        let records: [(u32, bool, Why); 6] = [
            (1, true, Why::Count),
            (2, false, Why::Records),
            (0, false, Why::InPlace),
            (10, false, Why::Off),
            (2, false, Why::NoBatch),
            (2, false, Why::NoRoom),
        ];
        for (kind, counted, why) in records {
            c.single(kind, counted, why);
        }
        assert_eq!(
            c.line(LINE_EVERY),
            "indirect-clamp: frames=300 passes=8 per_frame=0 batched=2 single=6 with_count=1 \
             by_reason{count=1, records=1, in_place=1, off=1, no_batch=1, no_room=1} \
             by_kind{draw=2, indexed=1, dispatch=3, mesh=2}"
        );
        assert_eq!(
            c.line(LINE_EVERY),
            "indirect-clamp: frames=300 passes=0 per_frame=0 batched=0 single=0 with_count=0 \
             by_reason{count=0, records=0, in_place=0, off=0, no_batch=0, no_room=0} \
             by_kind{draw=0, indexed=0, dispatch=0, mesh=0}"
        );
    }

    /// The variable asks for the census for `1` alone.
    #[test]
    fn the_census_is_asked_for_by_one() {
        use std::ffi::OsStr;
        assert!(asked(Some(OsStr::new("1"))));
        for other in ["0", "2", "", "yes", " 1"] {
            assert!(!asked(Some(OsStr::new(other))), "{other:?} does not ask for it");
        }
        assert!(!asked(None));
    }

    /// The line comes on the 300th presented frame, not the 299th, and the next 299 wait again.
    #[test]
    fn a_line_every_300_frames() {
        if on() {
            return; // (With the census on, the counters could hold what a run saw.)
        }
        let since = AtomicU64::new(0);
        for _ in 1..LINE_EVERY {
            assert_eq!(tick(&since), None);
        }
        assert_eq!(
            tick(&since),
            Some(
                "indirect-clamp: frames=300 passes=0 per_frame=0 batched=0 single=0 with_count=0 \
                 by_reason{count=0, records=0, in_place=0, off=0, no_batch=0, no_room=0} \
                 by_kind{draw=0, indexed=0, dispatch=0, mesh=0}"
                    .to_owned()
            )
        );
        assert_eq!(tick(&since), None);
    }

    /// Off (the variable unset, or not `1`), the hooks touch nothing: no pass counted, no frame
    /// counted, no line.
    #[test]
    fn off_the_hooks_leave_the_counters_alone() {
        if on() {
            return; // (A run with the census on would count what the hooks are given.)
        }
        let before = CENSUS.line(LINE_EVERY);
        batched(10);
        single(2, true, || Why::Count);
        frame();
        assert_eq!(CENSUS.line(LINE_EVERY), before, "off, nothing was counted");
    }
}

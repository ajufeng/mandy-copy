//! Diagnostics (`LEONIDA_OWN_STAMPS=1`, or automatically with `LEONIDA_GPU_TIMING=1` in diagnostics builds; off by
//! default): what our own lists in the card's queue take of the card, per frame: the sends to copies in the card's
//! memory (`Host::card_before`), their hash passes, the copies between copies ([`cross`]) and the compares behind a
//! submission's lists (including sender-recorded compares under `LEONIDA_COMPARE_ON_SENDER`). A timestamp at the start
//! of each phase and one at its end (both written when everything ahead of them on the queue is done), resolved into
//! memory the PC reads, read when the submission has run (`Host::card_done`). The frame-rate line gives the sums, and
//! `LEONIDA_GPU_TIMING=1` also feeds them into the per-command timing table under `own [card ...]`.
//!
//! Why: of the card's 75 ms a frame standing, the title's own commands are 50 to 55 in a timing run (which times each
//! of them alone); what the rest is, and how much of it is ours, decides what is worth taking on.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use super::*;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_OWN_STAMPS").is_some_and(|v| v == "1"))
}

pub(super) fn active() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        on() || timing()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        on()
    }
}

/// The phases stamped, by kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Sends = 0,
    Hash = 1,
    Cross = 2,
    Compare = 3,
}

impl Kind {
    #[cfg(any(feature = "diagnostics", test))]
    pub(super) const fn timing_op(self) -> &'static str {
        match self {
            Self::Sends => "own [card sends]",
            Self::Hash => "own [card hash]",
            Self::Cross => "own [card cross]",
            Self::Compare => "own [card compare]",
        }
    }
}

const KINDS: usize = 4;

/// Pairs of stamps, used in turn (a frame takes up to ~200 across all four phases).
const PAIRS: u32 = 8192;

struct Stamps {
    heap: ID3D12QueryHeap,
    back: (ID3D12Resource, usize),
    ticks_per_ms: f64,
}

// SAFETY: free-threaded objects and a mapping that is written before GPU execution and read after fence completion.
unsafe impl Send for Stamps {}
// SAFETY: as above.
unsafe impl Sync for Stamps {}

static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();
static NEXT: AtomicU32 = AtomicU32::new(0);
/// Whether a query pair is currently reserved by an in-flight submission until readback/drop.
static IN_USE: [AtomicBool; PAIRS as usize] = [const { AtomicBool::new(false) }; PAIRS as usize];
/// Since the last line, per kind: lists, passes, and microseconds on the card.
static TAKEN: [[AtomicU64; 3]; KINDS] = [const { [const { AtomicU64::new(0) }; 3] }; KINDS];

fn stamps(host: &Host) -> Option<&'static Stamps> {
    STAMPS
        .get_or_init(|| {
            // SAFETY: plain object creation and queries.
            unsafe {
                let mut heap: Option<ID3D12QueryHeap> = None;
                host.device
                    .CreateQueryHeap(
                        &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2 * PAIRS, NodeMask: 0 },
                        &mut heap,
                    )
                    .ok()?;
                let back = host.shared_buffer(u64::from(2 * PAIRS) * 8)?;
                let frequency = host.queue.GetTimestampFrequency().ok().filter(|f| *f > 0)?;
                Some(Stamps {
                    heap: heap?,
                    back: (back.0, back.1 as usize),
                    ticks_per_ms: frequency as f64 / 1000.0,
                })
            }
        })
        .as_ref()
}

/// A stamped phase: its query pair index, its kind, and how many passes/copies it covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stamp {
    pair: u32,
    kind: Kind,
    passes: u32,
}

fn ticks_to_us(a: u64, b: u64, ticks_per_ms: f64) -> Option<u64> {
    if b < a || a == 0 || ticks_per_ms <= 0.0 {
        return None;
    }
    Some(((b - a) as f64 / ticks_per_ms * 1000.0) as u64)
}

fn claim_slot(in_use: &[AtomicBool], next: &AtomicU32) -> Option<u32> {
    let n = in_use.len() as u32;
    let start = next.fetch_add(1, Ordering::Relaxed);
    for step in 0..n {
        let pair = start.wrapping_add(step) % n;
        if in_use[pair as usize].compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            return Some(pair);
        }
    }
    None
}

fn release_slot(in_use: &[AtomicBool], pair: u32) {
    if let Some(slot) = in_use.get(pair as usize) {
        slot.store(false, Ordering::Release);
    }
}

/// Reserves a query pair for a list that will be recorded now or later (e.g. on the sender thread).
/// Skips occupied pairs and returns `None` if every pair is still awaiting readback; clears the
/// readback slot so an unrecorded stamp never reports stale ticks from an earlier wrap.
pub(super) fn reserve(host: &Host, kind: Kind, passes: u32) -> Option<Stamp> {
    if !active() {
        return None;
    }
    let s = stamps(host)?;
    let pair = claim_slot(&IN_USE, &NEXT)?;
    // SAFETY: the mapping holds two u64 tick counts per pair; this pair is exclusively claimed and not in flight.
    unsafe { (s.back.1 as *mut [u64; 2]).add(pair as usize).write_volatile([0, 0]) };
    Some(Stamp { pair, kind, passes: passes.max(1) })
}

/// Emits the start timestamp for a previously reserved [`Stamp`] on an open command list.
///
/// # Safety
/// `list` is open on the card's queue and `stamp` was obtained from [`reserve`].
pub(super) unsafe fn mark_begin(list: &ID3D12GraphicsCommandList, stamp: Option<Stamp>) {
    let (Some(stamp), Some(Some(s))) = (stamp, STAMPS.get()) else {
        return;
    };
    // SAFETY: the caller's; the index is in the heap.
    unsafe { list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * stamp.pair) };
}

/// Emits the end timestamp and resolves both queries for a previously reserved [`Stamp`].
///
/// # Safety
/// As [`mark_begin`]'s, on the same list.
pub(super) unsafe fn mark_end(list: &ID3D12GraphicsCommandList, stamp: Option<Stamp>) {
    let (Some(stamp), Some(Some(s))) = (stamp, STAMPS.get()) else {
        return;
    };
    // SAFETY: the caller's; the indices and the place in the buffer are in range.
    unsafe {
        list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * stamp.pair + 1);
        list.ResolveQueryData(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * stamp.pair, 2, &s.back.0, u64::from(stamp.pair) * 16);
    }
}

/// The first stamp, at the start of a phase on `list` (open). `None` when off.
///
/// # Safety
/// An open list of ours on the card's queue.
pub(super) unsafe fn begin(host: &Host, list: &ID3D12GraphicsCommandList, kind: Kind, passes: u32) -> Option<Stamp> {
    let stamp = reserve(host, kind, passes)?;
    // SAFETY: the caller's; `stamp` was just reserved above.
    unsafe { mark_begin(list, Some(stamp)) };
    Some(stamp)
}

/// The second stamp, at the end of a phase on `list`, and both into the memory read later.
///
/// # Safety
/// As [`begin`]'s, the same list.
pub(super) unsafe fn end(list: &ID3D12GraphicsCommandList, stamp: Option<Stamp>) {
    // SAFETY: forwarded from caller.
    unsafe { mark_end(list, stamp) };
}

fn record_sample(kind: Kind, passes: u32, us: u64) {
    let slot = &TAKEN[kind as usize];
    slot[0].fetch_add(1, Ordering::Relaxed);
    slot[1].fetch_add(u64::from(passes), Ordering::Relaxed);
    slot[2].fetch_add(us, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    if timing() {
        crate::copystat::command_took_many(kind.timing_op(), u64::from(passes), us);
    }
}

/// Releases reserved query pairs without recording them (e.g. if a plan is dropped before `read`).
pub(super) fn release(stamps: &mut Vec<Stamp>) {
    for stamp in stamps.drain(..) {
        release_slot(&IN_USE, stamp.pair);
    }
}

/// The lists of a submission that has run: their times are counted and their query pairs released.
pub(super) fn read(stamps: &mut Vec<Stamp>) {
    let s = STAMPS.get().and_then(|s| s.as_ref());
    for stamp in stamps.drain(..) {
        let sample = s.and_then(|s| {
            // SAFETY: the mapping holds two tick counts per pair; the card wrote these, its submission has run.
            let [a, b] = unsafe { (s.back.1 as *const [u64; 2]).add(stamp.pair as usize).read_volatile() };
            ticks_to_us(a, b, s.ticks_per_ms)
        });
        release_slot(&IN_USE, stamp.pair);
        if let Some(us) = sample {
            record_sample(stamp.kind, stamp.passes, us);
        }
    }
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    if !active() {
        return;
    }
    let t: Vec<(f64, f64, f64)> = TAKEN
        .iter()
        .map(|k| {
            (
                k[0].swap(0, Ordering::Relaxed) as f64 / frames,
                k[1].swap(0, Ordering::Relaxed) as f64 / frames,
                k[2].swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
            )
        })
        .collect();
    if !on() && !t.iter().any(|&(lists, ..)| lists > 0.0) {
        return;
    }
    tracing::info!(
        "our own lists on the card per frame (LEONIDA_OWN_STAMPS): sends {:.2} ms in {:.1} lists, \
         hash passes {:.2} ms in {:.1} passes ({:.1} lists), copies between copies {:.2} ms in {:.1} lists, \
         compares behind submissions {:.2} ms in {:.1} passes ({:.1} lists)",
        t[Kind::Sends as usize].2,
        t[Kind::Sends as usize].0,
        t[Kind::Hash as usize].2,
        t[Kind::Hash as usize].1,
        t[Kind::Hash as usize].0,
        t[Kind::Cross as usize].2,
        t[Kind::Cross as usize].0,
        t[Kind::Compare as usize].2,
        t[Kind::Compare as usize].1,
        t[Kind::Compare as usize].0,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_to_us_rejects_unwritten_or_backwards_pairs() {
        assert_eq!(ticks_to_us(0, 1000, 1000.0), None);
        assert_eq!(ticks_to_us(2000, 1000, 1000.0), None);
        assert_eq!(ticks_to_us(1000, 2000, 0.0), None);
        assert_eq!(ticks_to_us(1000, 2500, 1000.0), Some(1500));
    }

    #[test]
    fn own_timing_ops_cover_all_four_phases() {
        assert_eq!(Kind::Sends.timing_op(), "own [card sends]");
        assert_eq!(Kind::Hash.timing_op(), "own [card hash]");
        assert_eq!(Kind::Cross.timing_op(), "own [card cross]");
        assert_eq!(Kind::Compare.timing_op(), "own [card compare]");
    }

    #[test]
    fn claim_slot_skips_occupied_pairs_and_returns_none_when_full() {
        let in_use = [const { AtomicBool::new(false) }; 4];
        let next = AtomicU32::new(0);
        let claimed: Vec<u32> = (0..4).map(|_| claim_slot(&in_use, &next).expect("slot free")).collect();
        assert_eq!(claimed, vec![0, 1, 2, 3]);
        // Every pair is still awaiting readback: refusing keeps slot 0 intact instead of clobbering it.
        assert_eq!(claim_slot(&in_use, &next), None);
        // Releasing a single middle slot lets the next reservation skip occupied slots and claim it.
        release_slot(&in_use, 2);
        assert_eq!(claim_slot(&in_use, &next), Some(2));
        assert_eq!(claim_slot(&in_use, &next), None);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn command_took_many_sums_passes_and_keeps_all_four_own_keys_distinct() {
        for (kind, count, us) in [
            (Kind::Sends, 1, 110),
            (Kind::Hash, 12, 420),
            (Kind::Cross, 2, 75),
            (Kind::Compare, 15, 530),
        ] {
            crate::copystat::command_took_many(kind.timing_op(), count, us);
        }
        crate::copystat::command_took_many(Kind::Hash.timing_op(), 8, 650);
        crate::copystat::command_took("dispatch 1x1 [compute 1111111111111111]", 0.25);
        assert_eq!(crate::copystat::command_key_of(Kind::Sends.timing_op()), "own [card sends]");
        assert_eq!(crate::copystat::command_key_of(Kind::Hash.timing_op()), "own [card hash]");
        assert_eq!(crate::copystat::command_key_of(Kind::Cross.timing_op()), "own [card cross]");
        assert_eq!(crate::copystat::command_key_of(Kind::Compare.timing_op()), "own [card compare]");
        assert_eq!(crate::copystat::take_command_timing(Kind::Sends.timing_op()), Some((1, 110, 110, true)));
        assert_eq!(crate::copystat::take_command_timing(Kind::Hash.timing_op()), Some((20, 1070, 650, true)));
        assert_eq!(crate::copystat::take_command_timing(Kind::Cross.timing_op()), Some((2, 75, 75, true)));
        assert_eq!(crate::copystat::take_command_timing(Kind::Compare.timing_op()), Some((15, 530, 530, true)));
        assert_eq!(
            crate::copystat::take_command_timing("dispatch 1x1 [compute 1111111111111111]"),
            Some((1, 250, 250, false))
        );
    }
}

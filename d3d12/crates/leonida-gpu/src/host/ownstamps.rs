//! Diagnostics (`LEONIDA_OWN_STAMPS=1`; off by default): what our own lists in the card's queue take of the card,
//! per frame: the sends to copies in the card's memory with their hash passes ([`Host::card_before`]'s list), the
//! copies between copies ([`cross`]) and the compares behind a submission's lists. A timestamp at the start of such a
//! list and one at its end (both written when everything ahead of them on the queue is done), resolved into memory
//! the PC reads, read when the submission has run (`Host::card_done`). The frame-rate line gives the sums.
//!
//! Why: of the card's 75 ms a frame standing, the title's own commands are 50 to 55 in a timing run (which times each
//! of them alone); what the rest is, and how much of it is ours, decides what is worth taking on.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::*;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_OWN_STAMPS").is_some_and(|v| v == "1"))
}

/// The lists stamped, by kind.
#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    Sends = 0,
    Cross = 1,
    Compare = 2,
}

const KINDS: usize = 3;

/// Pairs of stamps, used in turn (a frame takes some fifty).
const PAIRS: u32 = 4096;

struct Stamps {
    heap: ID3D12QueryHeap,
    back: (ID3D12Resource, usize),
    ticks_per_ms: f64,
}

// SAFETY: free-threaded objects and a mapping that is only read.
unsafe impl Send for Stamps {}
// SAFETY: as above.
unsafe impl Sync for Stamps {}

static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();
static NEXT: AtomicU32 = AtomicU32::new(0);
/// Since the last line, per kind: lists, and microseconds on the card.
static TAKEN: [[AtomicU64; 2]; KINDS] = [const { [const { AtomicU64::new(0) }; 2] }; KINDS];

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

/// A stamped list: its pair, its kind.
pub(super) type Stamp = (u32, Kind);

/// The first stamp, at the start of `list` (open). `None` when off.
///
/// # Safety
/// An open list of ours on the card's queue.
pub(super) unsafe fn begin(host: &Host, list: &ID3D12GraphicsCommandList, kind: Kind) -> Option<Stamp> {
    if !on() {
        return None;
    }
    let s = stamps(host)?;
    let pair = NEXT.fetch_add(1, Ordering::Relaxed) % PAIRS;
    // SAFETY: the caller's; the index is in the heap.
    unsafe { list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * pair) };
    Some((pair, kind))
}

/// The second stamp, at the end of `list`, and both into the memory read later.
///
/// # Safety
/// As [`begin`]'s, the same list.
pub(super) unsafe fn end(host: &Host, list: &ID3D12GraphicsCommandList, stamp: Option<Stamp>) {
    let (Some((pair, _)), Some(s)) = (stamp, stamps(host)) else {
        return;
    };
    // SAFETY: the caller's; the indices and the place in the buffer are in range.
    unsafe {
        list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * pair + 1);
        list.ResolveQueryData(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * pair, 2, &s.back.0, u64::from(pair) * 16);
    }
}

/// The lists of a submission that has run: their times are counted.
pub(super) fn read(stamps: &[Stamp]) {
    let Some(Some(s)) = STAMPS.get() else {
        return;
    };
    for &(pair, kind) in stamps {
        // SAFETY: the mapping holds two tick counts per pair; the card wrote these, its submission has run.
        let [a, b] = unsafe { (s.back.1 as *const [u64; 2]).add(pair as usize).read_volatile() };
        if b < a || a == 0 {
            continue;
        }
        let us = ((b - a) as f64 / s.ticks_per_ms * 1000.0) as u64;
        TAKEN[kind as usize][0].fetch_add(1, Ordering::Relaxed);
        TAKEN[kind as usize][1].fetch_add(us, Ordering::Relaxed);
    }
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    if !on() {
        return;
    }
    let t: Vec<(f64, f64)> = TAKEN
        .iter()
        .map(|k| (k[0].swap(0, Ordering::Relaxed) as f64 / frames, k[1].swap(0, Ordering::Relaxed) as f64 / 1e3 / frames))
        .collect();
    tracing::info!(
        "our own lists on the card per frame (LEONIDA_OWN_STAMPS): sends and their hash passes {:.2} ms in {:.1} lists, \
         copies between copies {:.2} ms in {:.1}, compares behind submissions {:.2} ms in {:.1}",
        t[0].1,
        t[0].0,
        t[1].1,
        t[1].0,
        t[2].1,
        t[2].0
    );
}

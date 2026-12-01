//! Leonida: copies in the card's memory that a submission refreshes while a flight in the air writes the same title
//! memory through another copy of it (`LEONIDA_CROSS_COPY`, on by default; `0` off; `LEONIDA_AB` can name it).
//!
//! Two host copies can hold the same title memory: a big buffer the title draws from (a ring of 4 MiB) and a small
//! one inside it that a compute pass writes (a count, a list of what passed the culling). Each has a card side of its
//! own. A flight's shaders write the small one's; the big one's has those bytes only once the flight has landed (what
//! the shaders wrote is in title memory) and the big one is refreshed again. A submission prepared while that flight
//! is in the air refreshes the big one from title memory as it was before the flight, and its draws read those bytes:
//! a frame of old vertices, records or transforms under whatever moves, pulled into big flat triangles (the torn
//! cars, trailers and people that voidopcode/vilocity ccb27fd traced to the merge under flights' writes; settling,
//! which that turns off, lands the flights before such a refresh, as a side effect). The note on such refreshes came
//! with the runtime taken from trustno1-coder/VIctory-NVIDIA ("triangles flung across the screen with the relay on",
//! `upcheck::cross_on`, which settles the flights for them). The up-copy check counted them in every second of a
//! standing run (run d254: 4 MiB buffers at 0xdab000000 and 0xd49400000 refreshed while flights wrote 4 bytes to
//! 32 KiB inside them through copies of their own, some 280 refreshes a second).
//!
//! What is done instead of a wait: of every range a submission refreshes, the bytes whose last writer among the
//! flights in the air (or being landed) is another copy are copied on the card from that copy's card side, behind the
//! submission's sends and ahead of its lists. That card side holds the flight's bytes then (the flight is ahead on the
//! queue), and the title's own changes there are merged into it first, as a refresh of it would do
//! ([`merge_writers`], `Shadow::merge_under_writes`): it holds title memory as it is now with the flights' writes
//! over it, which is what the reader should hold. The reader's CPU side keeps title memory's older bytes there until
//! the landing writes title memory and a refresh takes them; until then every refresh that crosses the flight is
//! mended the same way. Copies in the PC's memory are mended alike (their buffers are of the kind shaders write, see
//! [`usable`] for the order); title memory itself (a copy in place) is not written, and a copy both read and written
//! by one submission's crossings is left as it was (counted).

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("LEONIDA_CROSS_COPY") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_CROSS_COPY").is_none_or(|v| v != "0"))
}

/// Title memory `[from, to)` goes from `writer`'s card side to `reader`'s.
pub(super) struct Copy {
    pub(super) reader: Arc<Shadow>,
    pub(super) writer: Arc<Shadow>,
    pub(super) from: usize,
    pub(super) to: usize,
}

/// Since the last frame-rate line: submissions with crossings, copies made, their bytes; crossings left alone because
/// the reader is in the PC's memory, because the writer is (the reader on the card), for another reason (a copy both
/// read and written by the copies of a submission, or outside one of them); and submissions whose writers' merges
/// could not be done (their flights were settled instead).
pub(super) static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The parts of `[from, to)` that `covered` (in order, joined) does not hold.
fn outside(from: usize, to: usize, covered: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = from;
    for &(a, b) in covered {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// What `runs`' refreshes need: of each range they refresh, the parts whose last writer among the flights in the air
/// or being landed is another copy, with that copy.
///
/// First what is refreshed where flights may write (`Line::written`, which holds the flights being landed too), and
/// only if something is, the flights' declared writes that meet it: most submissions stop at the first step, and no
/// copy is held for a write that meets nothing (holding every write's copy cost the submitting thread 2 ms a frame).
pub(super) fn find(runs: &[&HostList]) -> Vec<Copy> {
    let written = line().written.clone();
    if written.is_empty() {
        return Vec::new();
    }
    // What the submission refreshes there, per copy.
    let mut read: Vec<(Arc<Shadow>, Vec<(usize, usize)>)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            let Step::Refresh(shadow, at, len) = step else {
                continue;
            };
            let (from, to) = (*at, *at + *len);
            if !touches(&written, from, to) {
                continue;
            }
            match read.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                Some((_, ranges)) => ranges.push((from, to)),
                None => read.push((shadow.clone(), vec![(from, to)])),
            }
        }
    }
    if read.is_empty() {
        return Vec::new();
    }
    let read: Vec<(Arc<Shadow>, Vec<(usize, usize)>)> = read
        .into_iter()
        .map(|(shadow, ranges)| {
            let mut spans = Vec::new();
            join_ranges(&mut spans, ranges);
            (shadow, spans)
        })
        .collect();
    let mut all = Vec::new();
    join_ranges(&mut all, read.iter().flat_map(|(_, spans)| spans.iter().copied()));
    // The flights' declared writes that meet it: (writer, from, to, place), a later flight with a higher place; those
    // being landed are older than all in the line.
    let mut writes: Vec<(Arc<Shadow>, usize, usize, usize)> = Vec::new();
    {
        let line = line();
        let mut take = |shadow: &Arc<Shadow>, ranges: &[(usize, usize)], place: usize| {
            for &(a, b) in ranges {
                if touches(&all, a, b) {
                    writes.push((shadow.clone(), a, b, place));
                }
            }
        };
        for (shadow, ranges) in &line.landing_back {
            take(shadow, ranges, 0);
        }
        let mut place = 0;
        for item in &line.line {
            if let Late::Run(flight) = item {
                place += 1;
                for (shadow, ranges) in &flight.back {
                    take(shadow, ranges, place);
                }
            }
        }
    }
    if writes.is_empty() {
        return Vec::new();
    }
    // The newest first (a stable sort: one flight's writes keep their order).
    writes.sort_by_key(|w| std::cmp::Reverse(w.3));
    let mut out = Vec::new();
    for (reader, spans) in read {
        last_writers(&reader, &spans, &writes, &mut out);
    }
    out
}

/// Of `reader`'s refreshed `spans`, the parts whose last writer in `writes` (the newest first) is another copy, into
/// `out`.
fn last_writers(reader: &Arc<Shadow>, spans: &[(usize, usize)], writes: &[(Arc<Shadow>, usize, usize, usize)], out: &mut Vec<Copy>) {
    for &(from, to) in spans {
        // What a newer write took already.
        let mut covered: Vec<(usize, usize)> = Vec::new();
        for (writer, a, b, _) in writes {
            let (lo, hi) = ((*a).max(from), (*b).min(to));
            if lo >= hi {
                continue;
            }
            if !Arc::ptr_eq(writer, reader) {
                for (x, y) in outside(lo, hi, &covered) {
                    out.push(Copy {
                        reader: reader.clone(),
                        writer: writer.clone(),
                        from: x,
                        to: y,
                    });
                }
            }
            join_ranges(&mut covered, [(lo, hi)]);
        }
    }
}

/// The copies that are made: inside both copies, the reader not title memory itself, and no copy both read and
/// written. With `LEONIDA_CROSS_PC=0` only copies whose both sides are in the card's memory.
///
/// A copy in the PC's memory takes a refresh from the CPU at once, not in the queue's order as one in the card's
/// memory does, so a copy recorded for an earlier submission could land after a later refresh of the same bytes. It
/// does not put older bytes over newer ones: what a later refresh brings there is title memory from before the
/// flight (older than the flight's bytes) or what the flight's landing put there (the same); the title's own bytes
/// there come only after it waited for the flight, and the title is told of a flight after its landing, which comes
/// after the card ran the next submission's copies (they stand in front of its lists).
pub(super) fn usable(copies: &[Copy]) -> Vec<&Copy> {
    static PC: OnceLock<bool> = OnceLock::new();
    let pc = *PC.get_or_init(|| std::env::var_os("LEONIDA_CROSS_PC").is_none_or(|v| v != "0"));
    let readers: Vec<usize> = copies.iter().map(|c| Arc::as_ptr(&c.reader) as usize).collect();
    let inside = |s: &Shadow, from: usize, to: usize| {
        let (start, len) = s.span();
        from as u64 >= start && to as u64 <= start + len
    };
    let mut usable = Vec::with_capacity(copies.len());
    for c in copies {
        let why = if !c.reader.carded() && (!pc || c.reader.in_place()) {
            3
        } else if !c.writer.carded() && !pc {
            4
        } else if c.from >= c.to
            || !inside(&c.reader, c.from, c.to)
            || !inside(&c.writer, c.from, c.to)
            || readers.contains(&(Arc::as_ptr(&c.writer) as usize))
        {
            5
        } else {
            usable.push(c);
            continue;
        };
        STATS[why].fetch_add(1, Ordering::Relaxed);
    }
    usable
}

/// The writers' card sides take the title's changes under the flights' writes first, as a refresh of them would.
/// False if that could not be done for one: the caller settles the flights then, and nothing is copied.
pub(super) fn merge_writers(copies: &[&Copy]) -> bool {
    let mut runs_left = if card_steps::stage() > 0 { 4096 } else { 512 };
    for c in copies {
        if c.writer.merge_under_writes(c.from, c.to - c.from, &mut runs_left) {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            return false;
        }
    }
    true
}

/// Records the copies into `list` (open; a list of its own, so every buffer begins it in the common state). Returns
/// the bytes.
///
/// # Safety
/// An open list; the copies' buffers live until it has run.
pub(super) unsafe fn record(list: &ID3D12GraphicsCommandList, copies: &[&Copy]) -> u64 {
    let mut bytes = 0;
    for c in copies {
        let n = (c.to - c.from) as u64;
        let (r, w) = (c.reader.offset(c.from as u64), c.writer.offset(c.from as u64));
        // SAFETY: the caller's; the ranges lie inside both buffers ([`usable`]).
        unsafe { list.CopyBufferRegion(&c.reader.buffer, r, &c.writer.buffer, w, n) };
        bytes += n;
    }
    STATS[1].fetch_add(copies.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(bytes, Ordering::Relaxed);
    bytes
}

/// For the frame-rate line.
pub(super) fn line_stats(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if s.iter().any(|&v| v > 0.0) {
        tracing::info!(
            "refreshes that cross a flight's writes through another copy, per frame (LEONIDA_CROSS_COPY): {:.1} submissions, \
             {:.1} copies on the card, {:.1} KB; left alone: {:.1} read in the PC's memory (in place, or LEONIDA_CROSS_PC=0), \
             {:.1} written there (LEONIDA_CROSS_PC=0), {:.1} other; {:.2} settled instead",
            s[0],
            s[1],
            s[2] / 1024.0,
            s[3],
            s[4],
            s[5],
            s[6]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(start: u64, len: u64) -> Arc<Shadow> {
        let data = Box::leak(vec![0u8; len as usize].into_boxed_slice());
        Shadow::unbacked(start, data.as_mut_ptr(), len, true)
    }

    #[test]
    fn the_last_writer_of_each_byte_is_taken() {
        // A big copy refreshed whole but for its first 4 KiB, two small ones inside it written by flights.
        let big = copy(0x10_0000, 0x1_0000);
        let a = copy(0x10_1000, 0x100);
        let b = copy(0x10_1080, 0x100);
        let found = |mut writes: Vec<(Arc<Shadow>, usize, usize, usize)>| {
            writes.sort_by_key(|w| std::cmp::Reverse(w.3));
            let mut out = Vec::new();
            last_writers(&big, &[(0x10_1000, 0x11_0000)], &writes, &mut out);
            let mut out: Vec<(usize, usize, usize)> = out.iter().map(|c| (Arc::as_ptr(&c.writer) as usize, c.from, c.to)).collect();
            out.sort_unstable_by_key(|o| o.1);
            out
        };
        let (pa, pb) = (Arc::as_ptr(&a) as usize, Arc::as_ptr(&b) as usize);
        // b's flight is the later one: the bytes both write are b's.
        let out = found(vec![(a.clone(), 0x10_1000, 0x10_1100, 1), (b.clone(), 0x10_1080, 0x10_1180, 2)]);
        assert_eq!(out, vec![(pa, 0x10_1000, 0x10_1080), (pb, 0x10_1080, 0x10_1180)]);
        // a's is: they are a's.
        let out = found(vec![(a.clone(), 0x10_1000, 0x10_1100, 2), (b.clone(), 0x10_1080, 0x10_1180, 1)]);
        assert_eq!(out, vec![(pa, 0x10_1000, 0x10_1100), (pb, 0x10_1100, 0x10_1180)]);
        // A later flight writes the big copy itself there: nothing of that is copied.
        let out = found(vec![(a.clone(), 0x10_1000, 0x10_1100, 1), (big.clone(), 0x10_1000, 0x10_1040, 2)]);
        assert_eq!(out, vec![(pa, 0x10_1040, 0x10_1100)]);
        // Writes outside what is refreshed are not copied.
        let out = found(vec![(a.clone(), 0x10_0f00, 0x10_1040, 1)]);
        assert_eq!(out, vec![(pa, 0x10_1000, 0x10_1040)]);
    }

    #[test]
    fn outside_leaves_the_covered_parts() {
        assert_eq!(outside(0, 100, &[]), vec![(0, 100)]);
        assert_eq!(outside(0, 100, &[(10, 20), (50, 60)]), vec![(0, 10), (20, 50), (60, 100)]);
        assert_eq!(outside(15, 55, &[(10, 20), (50, 60)]), vec![(20, 50)]);
        assert_eq!(outside(0, 100, &[(0, 100)]), vec![]);
    }
}

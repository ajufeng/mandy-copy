//! Who writes the memory values that lists wait for, and what became of the waits nothing met.
//!
//! A queue stands at a wait for a memory value until the value is there; at a present the oldest wait goes on
//! whether it was met or not (`crate::queue`, `LEONIDA_WAIT_FORCE`). A wait that was passed that way lets the
//! lists behind it read what was not written yet. This book counts those, by the address waited at, and says
//! for each what is known of its writers: no write seen at that address at all, a write seen whose value does
//! not meet the wait, or a write by a method the project does not model (so that it never reached memory) whose
//! value would have met it. Only addresses, ranks and counters are kept: nothing of the title's data.
//!
//! The line it logs is cumulative, at most one in 10 s and 30 in a run; the last one of a run is its summary.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::ValueWait;
use crate::queue::Written;

/// The list methods that write a value to memory, by their rank in a newer list's table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Producer {
    /// Rank 71, `(address, value, flush, flags)`.
    BottomOfPipe32,
    /// Rank 72.
    BottomOfPipe64,
    /// Rank 90, `(address, value, flags)`.
    TopOfPipe32,
    /// Rank 91.
    TopOfPipe64,
    /// Rank 92, `(address, value, stage)`.
    BottomOfShader32,
    /// Rank 137, `(address, value, sync, control, flags)`.
    BottomOfPipe2X32,
    /// Rank 138.
    BottomOfPipe2X64,
}

impl Producer {
    /// The rank, for the log.
    pub(crate) const fn rank(self) -> u32 {
        match self {
            Producer::BottomOfPipe32 => 71,
            Producer::BottomOfPipe64 => 72,
            Producer::TopOfPipe32 => 90,
            Producer::TopOfPipe64 => 91,
            Producer::BottomOfShader32 => 92,
            Producer::BottomOfPipe2X32 => 137,
            Producer::BottomOfPipe2X64 => 138,
        }
    }

    /// Whether the write reaches memory: the first two always did, the others when `extended`
    /// (the project models them).
    const fn modelled(self, extended: bool) -> bool {
        matches!(self, Producer::BottomOfPipe32 | Producer::BottomOfPipe64) || extended
    }

    /// [`Producer::modelled`] with the switch as it is now.
    pub(crate) fn modelled_now(self) -> bool {
        self.modelled(extended())
    }
}

/// What a producer writes, and how many bytes of it, for the `value` and `flags` the title passed. The
/// timestamp clocks are told by the flags: bottom of pipe (ranks 72, 138) 1 is the GPU's, 2 the system's;
/// top of pipe (rank 91) bit 4 the GPU's, bit 8 the system's. The 32-bit writes have no clocks.
pub(crate) fn decode(who: Producer, value: u64, flags: u32) -> (Written, usize) {
    match who {
        Producer::BottomOfPipe32 | Producer::TopOfPipe32 | Producer::BottomOfShader32 | Producer::BottomOfPipe2X32 => {
            (Written::Value(value & 0xFFFF_FFFF), 4)
        }
        Producer::BottomOfPipe64 | Producer::BottomOfPipe2X64 => match flags {
            1 => (Written::GpuTimestamp, 8),
            2 => (Written::SystemTimestamp, 8),
            _ => (Written::Value(value), 8),
        },
        Producer::TopOfPipe64 => match flags {
            f if f & 4 != 0 => (Written::GpuTimestamp, 8),
            f if f & 8 != 0 => (Written::SystemTimestamp, 8),
            _ => (Written::Value(value), 8),
        },
    }
}

/// Which command-processor engine a wait stands in: the 32-bit wait's fifth argument, the 64-bit wait's
/// fourth (0 the micro-engine, 1 the pre-fetch parser, 2 the constant engine, anything else counted apart).
pub(crate) const ENGINES: [&str; 4] = ["ME", "PFP", "CE", "other"];
static WAITS_BY_ENGINE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A wait of engine `engine` was recorded; the number of those before it.
pub(crate) fn engine_seen(engine: u32) -> u64 {
    WAITS_BY_ENGINE[(engine as usize).min(3)].fetch_add(1, Ordering::Relaxed)
}

/// Waits recorded by engine, as `ME 0, PFP 12, ...`.
fn engines_line() -> String {
    let counts: Vec<String> =
        ENGINES.iter().zip(&WAITS_BY_ENGINE).map(|(name, n)| format!("{name} {}", n.load(Ordering::Relaxed))).collect();
    counts.join(", ")
}

/// Whether the list methods of ranks 90 to 92, 137 and 138 write their values, the waits read their mask and
/// engine, and a wait on a fence's address is met by the signal behind the flights in the air.
/// `LEONIDA_LIST_VALUE_PRODUCERS=0` is as before: those methods are only seen, a wait takes no mask.
pub(crate) fn extended() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_LIST_VALUE_PRODUCERS").is_none_or(|v| v != "0"))
}

/// Whether a signal of the fence at `fence_address` to `signalled` meets `wait`: the fence's value lives at
/// its GPU address, and a wait there (32 or 64 bits) reads it.
pub(crate) fn signal_meets(wait: &ValueWait, fence_address: u64, signalled: u64) -> bool {
    wait.address == fence_address && wait.holds_for(signalled)
}

/// What is known of a wait that was passed unmet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cause {
    /// No write by any list method was seen at the address (the CPU, a fence, another process or a
    /// method not known at all).
    NoWrite,
    /// The register of writes was full: whether a write was seen is not known.
    RegisterFull,
    /// A write was seen and its value does not meet the wait.
    ValueDiffers,
    /// The last write seen there is by a method that is not modelled, and its value meets the wait.
    UnmodelledWouldMeet,
    /// The last write seen there is by a method that is not modelled, and its value does not meet it.
    UnmodelledDiffers,
}

const CAUSES: [Cause; 5] = [
    Cause::NoWrite,
    Cause::ValueDiffers,
    Cause::UnmodelledWouldMeet,
    Cause::UnmodelledDiffers,
    Cause::RegisterFull,
];

/// The cause of `wait` having been passed with `last` (writer and value) the last thing seen written
/// at its address.
pub(crate) fn classify(wait: &ValueWait, last: Option<(Producer, u64)>, extended: bool) -> Cause {
    match last {
        None => Cause::NoWrite,
        Some((who, _)) if who.modelled(extended) => Cause::ValueDiffers,
        Some((_, value)) if wait.holds_for(value) => Cause::UnmodelledWouldMeet,
        Some(_) => Cause::UnmodelledDiffers,
    }
}

/// Waits passed unmet at one address.
#[derive(Clone, Copy, Default)]
struct Opened {
    count: u64,
    cause: [u64; 5],
    /// The rank of the last method seen writing there (0: none).
    rank: u32,
}

/// Writes remembered, addresses with a wait passed, at most: past that they are counted together.
const WRITES: usize = 8192;
const ADDRESSES: usize = 64;
const EVERY: Duration = Duration::from_secs(10);
const LINES: u32 = 30;

#[derive(Default)]
pub(crate) struct Book {
    last: HashMap<u64, (Producer, u64)>,
    opened: HashMap<u64, Opened>,
    total: [u64; 5],
    /// Passed waits at addresses past the [`ADDRESSES`] kept.
    spilled: u64,
    lines: u32,
    last_line: Option<Instant>,
}

impl Book {
    /// `who` wrote `value` at `address` (as far as the list says; it lands when the list has run).
    pub(crate) fn wrote(&mut self, who: Producer, address: u64, value: u64) {
        if self.last.len() < WRITES || self.last.contains_key(&address) {
            self.last.insert(address, (who, value));
        }
    }

    /// `wait` was passed without being met.
    pub(crate) fn passed(&mut self, wait: &ValueWait, extended: bool) -> Cause {
        let last = self.last.get(&wait.address).copied();
        let mut cause = classify(wait, last, extended);
        if last.is_none() && self.last.len() >= WRITES {
            cause = Cause::RegisterFull;
        }
        let at = CAUSES.iter().position(|&c| c == cause).unwrap_or(0);
        self.total[at] += 1;
        if self.opened.len() < ADDRESSES || self.opened.contains_key(&wait.address) {
            let entry = self.opened.entry(wait.address).or_default();
            entry.count += 1;
            entry.cause[at] += 1;
            entry.rank = last.map_or(0, |(who, _)| who.rank());
        } else {
            self.spilled += 1;
        }
        cause
    }

    /// The cumulative line, when one is due at `now`.
    pub(crate) fn line(&mut self, now: Instant) -> Option<String> {
        if self.lines >= LINES || self.last_line.is_some_and(|at| now.duration_since(at) < EVERY) {
            return None;
        }
        self.lines += 1;
        self.last_line = Some(now);
        Some(self.summary())
    }

    /// Totals by cause and the four addresses passed most.
    pub(crate) fn summary(&self) -> String {
        let [none, differs, would, other, full] = self.total;
        let mut top: Vec<(&u64, &Opened)> = self.opened.iter().collect();
        top.sort_by(|a, b| b.1.count.cmp(&a.1.count).then(a.0.cmp(b.0)));
        let top: Vec<String> = top
            .iter()
            .take(4)
            .map(|(address, o)| {
                format!("{address:#x} x{} (writer rank {}; none/differs/would meet/other/register full {:?})", o.count, o.rank, o.cause)
            })
            .collect();
        format!(
            "memory-value waits passed without being met, since the start: {} (no write seen {none}, write seen \
             that does not meet {differs}, unmodelled writer's value would meet {would}, unmodelled writer's value \
             does not {other}; register of writes full {full}; addresses past the {ADDRESSES} kept {}); most passed: {}; waits recorded by engine: {}",
            none + differs + would + other + full,
            self.spilled,
            top.join(", "),
            engines_line()
        )
    }
}

fn book() -> &'static Mutex<Book> {
    static BOOK: OnceLock<Mutex<Book>> = OnceLock::new();
    BOOK.get_or_init(|| Mutex::new(Book::default()))
}

/// A list method wrote `value` at `address`.
pub(crate) fn wrote(who: Producer, address: u64, value: u64) {
    // The first two are written by every list, thousands of times a frame, from all recording threads: with the
    // switch off the book (one lock) leaves them out, and the ranks added later are what it is about.
    if address != 0 && (who.modelled(false) == false || extended()) {
        book().lock().unwrap_or_else(|e| e.into_inner()).wrote(who, address, value);
    }
}

/// A queue passed `wait` at a present without its value being there.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn passed(wait: &ValueWait) {
    let line = {
        let mut book = book().lock().unwrap_or_else(|e| e.into_inner());
        book.passed(wait, extended());
        book.line(Instant::now())
    };
    if let Some(line) = line {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait(address: u64, comparison: u32, reference: u64) -> ValueWait {
        ValueWait::new(address, comparison, reference, true, u32::MAX, 1)
    }

    /// A wait with no write seen at its address is `NoWrite`; one whose last write is by a method that does
    /// not reach memory says whether the value written would have met it.
    #[test]
    fn a_passed_wait_is_told_by_its_writer() {
        let w = wait(0x1000, 7, 5);
        assert_eq!(classify(&w, None, false), Cause::NoWrite);
        assert_eq!(classify(&w, Some((Producer::BottomOfPipe64, 1)), false), Cause::ValueDiffers);
        assert_eq!(classify(&w, Some((Producer::TopOfPipe64, 9)), false), Cause::UnmodelledWouldMeet);
        assert_eq!(classify(&w, Some((Producer::TopOfPipe64, 4)), false), Cause::UnmodelledDiffers);
        // Modelled, the same writer is an ordinary one.
        assert_eq!(classify(&w, Some((Producer::TopOfPipe64, 9)), true), Cause::ValueDiffers);
    }

    #[test]
    fn the_book_counts_by_address_and_cause() {
        let mut book = Book::default();
        book.wrote(Producer::BottomOfShader32, 0x2000, 3);
        book.wrote(Producer::BottomOfPipe32, 0x3000, 0);
        let w = |address| wait(address, 7, 3);
        assert_eq!(book.passed(&w(0x2000), false), Cause::UnmodelledWouldMeet);
        assert_eq!(book.passed(&w(0x2000), false), Cause::UnmodelledWouldMeet);
        assert_eq!(book.passed(&w(0x3000), false), Cause::ValueDiffers);
        assert_eq!(book.passed(&w(0x4000), false), Cause::NoWrite);
        assert_eq!(book.total, [1, 1, 2, 0, 0]);
        let summary = book.summary();
        assert!(summary.contains("since the start: 4"), "{summary}");
        assert!(summary.contains("0x2000 x2 (writer rank 92"), "{summary}");
    }

    #[test]
    fn the_line_is_rate_limited() {
        let mut book = Book::default();
        let start = Instant::now();
        assert!(book.line(start).is_some());
        assert!(book.line(start + Duration::from_secs(9)).is_none());
        assert!(book.line(start + Duration::from_secs(10)).is_some());
        let mut at = start + Duration::from_secs(10);
        let mut lines = 2;
        for _ in 0..100 {
            at += EVERY;
            lines += u32::from(book.line(at).is_some());
        }
        assert_eq!(lines, LINES);
    }

    fn value(what: Written) -> Option<u64> {
        match what {
            Written::Value(v) => Some(v),
            _ => None,
        }
    }

    /// Each producer added writes what it was given, in its width, and the 64-bit ones tell their clocks
    /// by their flags.
    #[test]
    fn every_producer_writes_its_value_and_clocks() {
        let wide = 0x1_2345_6789_abcd_u64;
        for who in [Producer::TopOfPipe32, Producer::BottomOfShader32, Producer::BottomOfPipe2X32] {
            let (what, bytes) = decode(who, wide, 0xf);
            assert_eq!((value(what), bytes), (Some(wide & 0xFFFF_FFFF), 4), "{who:?}");
        }
        // Top of pipe 64: bit 4 the GPU clock, bit 8 the system clock; the others write the value.
        assert_eq!(value(decode(Producer::TopOfPipe64, wide, 1).0), Some(wide));
        assert_eq!(value(decode(Producer::TopOfPipe64, wide, 2).0), Some(wide));
        assert!(matches!(decode(Producer::TopOfPipe64, 0, 4).0, Written::GpuTimestamp));
        assert!(matches!(decode(Producer::TopOfPipe64, 0, 8 | 1).0, Written::SystemTimestamp));
        // Bottom of pipe 2X, 64 bits: write flag 1 the GPU clock, 2 the system clock.
        assert_eq!(value(decode(Producer::BottomOfPipe2X64, wide, 0).0), Some(wide));
        assert!(matches!(decode(Producer::BottomOfPipe2X64, 0, 1).0, Written::GpuTimestamp));
        assert!(matches!(decode(Producer::BottomOfPipe2X64, 0, 2).0, Written::SystemTimestamp));
        assert_eq!(decode(Producer::BottomOfPipe2X64, wide, 0).1, 8);
    }

    /// A 32-bit wait compares the value read through its mask against the reference as it is, unsigned; a
    /// 64-bit wait has no mask.
    #[test]
    fn a_wait_applies_its_mask_to_the_value_only() {
        let narrow = |comparison, reference, mask| ValueWait::new(0x10, comparison, reference, false, mask, 0);
        // 0x1_0000_0003 & 0xff = 3: equal to 3 under the mask, not without.
        assert!(narrow(3, 3, 0xff).holds_for(0x1_0000_0103));
        assert!(!narrow(3, 3, u32::MAX).holds_for(0x1_0000_0103));
        // The reference is not masked: 0x103 against 0x103 under a mask of 0xff is 3 against 0x103.
        assert!(!narrow(3, 0x103, 0xff).holds_for(0x103));
        // Unsigned: 0xffff_fffe is above 5.
        assert!(narrow(7, 5, u32::MAX).holds_for(0xffff_fffe));
        let wide = ValueWait::new(0x10, 7, 0xffff_ffff_ffff_fffe, true, 0x1, 1);
        // The mask is not read; and 0x386 is below the reference, unsigned.
        assert!(!wide.holds_for(0x386));
        assert!(wide.holds_for(u64::MAX));
    }

    #[test]
    fn the_engine_is_kept_and_counted() {
        assert_eq!(ValueWait::new(0x10, 7, 1, true, u32::MAX, 1).engine(), 1);
        assert_eq!(ValueWait::new(0x10, 7, 1, false, u32::MAX, 2).engine(), 2);
        assert_eq!(ValueWait::new(0x10, 7, 1, false, u32::MAX, 9).engine(), 3);
        let before = engine_seen(2);
        assert!(engine_seen(2) > before);
    }

    /// A wait at a fence's address is met by a signal there that reaches its reference, and by no other.
    #[test]
    fn a_signal_meets_a_wait_at_the_fence_address() {
        let wait = wait(0x5000, 7, 8);
        assert!(signal_meets(&wait, 0x5000, 8));
        assert!(!signal_meets(&wait, 0x5000, 7));
        assert!(!signal_meets(&wait, 0x5008, 9));
    }

    #[test]
    fn the_book_is_bounded() {
        let mut book = Book::default();
        for i in 0..(ADDRESSES as u64 + 5) {
            book.passed(&wait(0x1000 + i * 8, 7, 1), false);
        }
        assert_eq!(book.opened.len(), ADDRESSES);
        assert_eq!(book.spilled, 5);
    }
}

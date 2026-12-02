//! Leonida: button prompts that follow a device switch during play (`LEONIDA_PROMPTS_LIVE`, on unless `0`).
//!
//! The title reads its glyph movie once, so a movie of one family fixes the prompts to the device in use at start.
//! The live movie (`tools/live_prompt_glyphs.py`, built on the player's PC over the title's own) carries a pad set and
//! the keyboard set in every sprite, and adds to the title's ActionScript five static `Number` slots in a row on its
//! document class, `lnLo, lnFamily, lnHi, lnMade, lnShown`, and code that shows the keyboard pieces of a prompt while
//! `lnFamily` is 2 (the [`Family`] code of the keyboard and mouse) and the pad pieces otherwise: when the prompt is
//! made, and on each frame while it is on the stage. `lnMade` counts the prompts the code saw made, `lnShown` the
//! pictures it switched; they are logged ([`Counters`]) so a log tells whether the code runs at all. The sentinels
//! in `lnLo` and `lnHi` are computed by the class's static initialiser: they are in no copy of the movie, only in
//! the live class.
//!
//! What the runtime does here:
//!
//! - [`with_family`]: when the movie is served, the default of `lnFamily` in its constant pool (the one copy of
//!   [`FAMILY_UNSET`]) becomes the family in use, so the first prompts are right before anything else happens;
//! - [`start`]: a thread (below normal priority) looks through the process's committed read-write memory, a few
//!   seconds after the movie was served and then less and less often, for [`SENTINEL_LOW`] with [`SENTINEL_HIGH`]
//!   two slot strides above it and a family value between ([`find_in`]). Scaleform keeps a class's `Number` slots
//!   in a row, as doubles or as its `Value` (16 or 24 bytes), so the stride is learnt, not assumed. A find counts only
//!   when the two counters after `lnHi` hold whole numbers ([`plausible`]) and it is not inside a copy of the movie
//!   (a `GFX`/`FWS` header of the movie's length less than its length before it, [`in_movie`]); both kinds of
//!   rejects are counted in the log. Reads go through `ReadProcessMemory`, which fails rather than faults on memory
//!   freed meanwhile;
//! - then, whenever [`super::super::gameinput::active_family`] changes, the new family is written into every slot
//!   found whose sentinels are still in place ([`write_family`]); a slot whose sentinels are gone is dropped, and
//!   when none is left the search starts again.
//!
//! The sentinels are doubles whose bytes spell `LEONIDA1`/`LEONIDA2`. A first version kept them as the slots'
//! defaults in the movie; in the title it then found four copies of the three defaults eight bytes apart (a stride
//! of 8: a template of defaults, or the slots themselves stored as raw doubles, which Scaleform's typed `Number`
//! slots may be), wrote them on every switch and nothing on screen changed. Stride 8 stays allowed because the
//! sentinels can no longer sit in any template or file image; the counters say whether the find is the live class.
//! Whole numbers 0..2 as doubles have their low 32 bits zero, so the title reading a slot while it is written sees
//! the old family or the new one.
use std::time::{Duration, Instant};

use crate::modules::gameinput::Family;

/// `lnLo`'s value: the bytes `LEONIDA1` read as a big-endian u64, as `tools/live_prompt_glyphs.py` has it.
pub const SENTINEL_LOW: u64 = 0x4C45_4F4E_4944_4131;
/// `lnHi`'s value (`LEONIDA2`).
pub const SENTINEL_HIGH: u64 = 0x4C45_4F4E_4944_4132;
/// `lnFamily`'s default in the movie (`LEONIDAF`), replaced when the movie is served.
pub const FAMILY_UNSET: u64 = 0x4C45_4F4E_4944_4146;
/// Strides between the slots tried: raw doubles, and Scaleform `Value`s of 16 and 24 bytes (and 32, to be safe).
pub const STRIDES: [usize; 4] = [8, 16, 24, 32];

/// The value of `lnFamily` for a family.
pub fn slot_bits(family: Family) -> u64 {
    f64::from(family as u8).to_bits()
}

fn is_family_bits(bits: u64) -> bool {
    bits == FAMILY_UNSET || [Family::Xbox, Family::PlayStation, Family::KeyboardMouse].iter().any(|f| slot_bits(*f) == bits)
}

/// Whether `LEONIDA_PROMPTS_LIVE` leaves the live movie on (anything but `0` or `off`).
pub fn enabled_by(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off"))
}

/// The movie with `lnFamily`'s default set to `family`; `None` if it does not hold [`FAMILY_UNSET`] exactly once.
pub fn with_family(movie: &[u8], family: Family) -> Option<Vec<u8>> {
    let unset = FAMILY_UNSET.to_le_bytes();
    let mut found = movie.windows(8).enumerate().filter(|(_, w)| *w == unset).map(|(i, _)| i);
    let at = found.next()?;
    if found.next().is_some() {
        return None;
    }
    let mut out = movie.to_vec();
    out[at..at + 8].copy_from_slice(&slot_bits(family).to_le_bytes());
    Some(out)
}

/// One find: where `lnFamily` is, and the stride between the slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub family: usize,
    pub stride: usize,
}

impl Slot {
    /// Where `lnLo` starts, and the bytes from there to the end of `lnHi`.
    fn span(self) -> (usize, usize) {
        (self.family - self.stride, 2 * self.stride + 8)
    }

    fn low(self) -> usize {
        self.family - self.stride
    }

    /// Where `lnMade` and `lnShown` are: the two slots after `lnHi`.
    fn counters(self) -> [usize; 2] {
        [self.family + 2 * self.stride, self.family + 3 * self.stride]
    }
}

/// What the movie's code counted, read from a find.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counters {
    /// Prompts made (`lnMade`).
    pub made: f64,
    /// Pictures switched (`lnShown`).
    pub shown: f64,
}

fn read_f64(memory: &impl Memory, at: usize) -> Option<f64> {
    let mut bytes = [0u8; 8];
    memory.read(at, &mut bytes).then(|| f64::from_le_bytes(bytes))
}

/// The counters of a find, if they can be read.
pub fn counters(memory: &impl Memory, slot: Slot) -> Option<Counters> {
    let [made, shown] = slot.counters();
    Some(Counters { made: read_f64(memory, made)?, shown: read_f64(memory, shown)? })
}

/// Whether a find's counters hold what the code puts there: whole numbers from 0, below a billion.
pub fn plausible(memory: &impl Memory, slot: Slot) -> bool {
    let whole = |v: f64| (0.0..1e9).contains(&v) && v.fract() == 0.0;
    counters(memory, slot).is_some_and(|c| whole(c.made) && whole(c.shown))
}

/// Whether the find at `low` lies inside a copy of the movie: a `GFX` or `FWS` header whose length field is the
/// movie's, less than that length before it. Read a page at a time backwards, as far as memory can be read.
pub fn in_movie(memory: &impl Memory, low: usize) -> bool {
    const PAGE: usize = 4096;
    let size = super::MOVIE_SIZE as usize;
    let end = low + 8;
    let floor = low.saturating_sub(size + 8);
    let mut from = end;
    let mut parts: Vec<Vec<u8>> = Vec::new();
    let mut page = (end - 1) & !(PAGE - 1);
    loop {
        let at = page.max(floor);
        let mut part = vec![0u8; from - at];
        if !memory.read(at, &mut part) {
            break;
        }
        parts.push(part);
        from = at;
        if at <= floor || page < PAGE {
            break;
        }
        page -= PAGE;
    }
    let bytes: Vec<u8> = parts.into_iter().rev().flatten().collect();
    let length = (size as u32).to_le_bytes();
    bytes.windows(8).enumerate().any(|(i, w)| {
        (w.starts_with(b"GFX") || w.starts_with(b"FWS")) && w[4..8] == length && from + i + size > low
    })
}

fn word(bytes: &[u8], at: usize) -> Option<u64> {
    bytes.get(at..at + 8).map(|w| u64::from_le_bytes(w.try_into().unwrap()))
}

/// The slots in `bytes`, which sit at address `base` (8-aligned); appended to `found` unless already there.
/// `low_hits` counts every aligned [`SENTINEL_LOW`], matched or not, for the log.
pub fn find_in(base: usize, bytes: &[u8], found: &mut Vec<Slot>, low_hits: &mut usize) {
    let skip = (8 - base % 8) % 8;
    let mut at = skip;
    while at + 8 <= bytes.len() {
        if word(bytes, at) == Some(SENTINEL_LOW) {
            *low_hits += 1;
            for stride in STRIDES {
                let (Some(middle), Some(high)) = (word(bytes, at + stride), word(bytes, at + 2 * stride)) else {
                    continue;
                };
                if high == SENTINEL_HIGH && is_family_bits(middle) {
                    let slot = Slot { family: base + at + stride, stride };
                    if !found.contains(&slot) {
                        found.push(slot);
                    }
                    break;
                }
            }
        }
        at += 8;
    }
}

/// Where the slots are looked for, and how they are read and written: the process (`Process`), or a fake heap
/// in the tests.
pub trait Memory {
    /// (start, length) of the memory to look through.
    fn regions(&self) -> Vec<(usize, usize)>;
    /// Copies `into.len()` bytes from `at`; false if they cannot be read.
    fn read(&self, at: usize, into: &mut [u8]) -> bool;
    /// Writes `bytes` at `at`; false if they cannot be written.
    fn write(&self, at: usize, bytes: &[u8]) -> bool;
}

/// What one look through memory found.
#[derive(Debug, Default)]
pub struct Scan {
    pub slots: Vec<Slot>,
    pub low_hits: usize,
    pub bytes: usize,
    /// Finds left out: inside a copy of the movie, and with counters that are not the code's.
    pub in_movie: usize,
    pub implausible: usize,
}

/// Bytes a find can span (`lnLo` to the end of `lnHi` at the widest stride), carried over between chunks.
const OVERLAP: usize = 2 * STRIDES[STRIDES.len() - 1] + 8;

/// Looks through every region of `memory`, `chunk` bytes at a time, leaving out the buffer it reads into.
pub fn scan(memory: &impl Memory, chunk: usize) -> Scan {
    let chunk = chunk.max(4 * OVERLAP);
    let mut buffer = vec![0u8; chunk];
    let own = (buffer.as_ptr() as usize, buffer.as_ptr() as usize + chunk);
    let mut out = Scan::default();
    for (start, length) in memory.regions() {
        let end = start.saturating_add(length);
        // The buffer itself would show a copy of what it read last.
        let parts = if own.0 < end && start < own.1 {
            vec![(start, own.0.max(start)), (own.1.min(end), end)]
        } else {
            vec![(start, end)]
        };
        for (from, to) in parts {
            let mut at = from;
            let mut counted = from;
            while at < to {
                let n = chunk.min(to - at);
                if memory.read(at, &mut buffer[..n]) {
                    find_in(at, &buffer[..n], &mut out.slots, &mut out.low_hits);
                    out.bytes += (at + n).saturating_sub(counted.max(at));
                    counted = at + n;
                }
                if at + n >= to {
                    break;
                }
                // The next chunk starts a little before this one ends (8-aligned), so a find across the seam is seen.
                at = (at + n - OVERLAP) & !7;
            }
        }
    }
    // A hit counted twice in an overlap is still one sentinel: the count is for the log only.
    let found = std::mem::take(&mut out.slots);
    for slot in found {
        if in_movie(memory, slot.low()) {
            out.in_movie += 1;
        } else if !plausible(memory, slot) {
            out.implausible += 1;
        } else {
            out.slots.push(slot);
        }
    }
    out
}

/// Whether `slot`'s sentinels are still in place, with a family value between them.
pub fn still_there(memory: &impl Memory, slot: Slot) -> bool {
    let (at, length) = slot.span();
    let mut bytes = vec![0u8; length];
    memory.read(at, &mut bytes)
        && word(&bytes, 0) == Some(SENTINEL_LOW)
        && word(&bytes, slot.stride).is_some_and(is_family_bits)
        && word(&bytes, 2 * slot.stride) == Some(SENTINEL_HIGH)
}

/// Writes `family` into every slot whose sentinels are still in place, drops the others; how many were written.
pub fn write_family(memory: &impl Memory, slots: &mut Vec<Slot>, family: Family) -> usize {
    slots.retain(|slot| still_there(memory, *slot));
    slots.iter().filter(|slot| memory.write(slot.family, &slot_bits(family).to_le_bytes())).count()
}

/// Seconds after the movie was served at which memory is looked through until the slots are found: often at
/// first (the document class is made right after the movie loads), then less often, for ten minutes.
pub fn next_look(looks: usize) -> Option<Duration> {
    const AT: [u64; 14] = [2, 4, 7, 10, 15, 20, 30, 45, 60, 90, 120, 180, 300, 600];
    AT.get(looks).map(|s| Duration::from_secs(*s))
}

/// The loop the thread runs, on any memory and clock: looks until found, then writes each change of family.
/// `family` gives the family in use, `served` the one the movie was served with; returns when `stop` says so.
pub fn follow(
    memory: &impl Memory,
    served: Family,
    family: impl Fn() -> Family,
    sleep: impl FnMut(Duration),
    stop: impl Fn() -> bool,
    chunk: usize,
) {
    follow_with(memory, served, family, sleep, stop, chunk, Instant::now());
}

/// [`follow`], with the looks counted from `begun`.
fn follow_with(
    memory: &impl Memory,
    served: Family,
    family: impl Fn() -> Family,
    mut sleep: impl FnMut(Duration),
    stop: impl Fn() -> bool,
    chunk: usize,
    begun: Instant,
) {
    let mut slots: Vec<Slot> = Vec::new();
    let mut looks = 0usize;
    let mut since = Duration::ZERO; // the time the looks are counted from (the serve, or when the slots went)
    let mut written = served;
    let mut gave_up = false;
    let mut reported = begun;
    let report = |slots: &[Slot], why: &str| {
        let read: Vec<Counters> = slots.iter().filter_map(|s| counters(memory, *s)).collect();
        tracing::info!(
            made = ?read.iter().map(|c| c.made).collect::<Vec<_>>(),
            switched = ?read.iter().map(|c| c.shown).collect::<Vec<_>>(),
            "prompt glyphs: live code counters ({why}): prompts made {}, pictures switched {}",
            read.iter().map(|c| c.made).sum::<f64>(),
            read.iter().map(|c| c.shown).sum::<f64>()
        );
    };
    while !stop() {
        if slots.is_empty() && !gave_up {
            match next_look(looks) {
                Some(at) if begun.elapsed() >= since + at => {
                    looks += 1;
                    let took = Instant::now();
                    let found = scan(memory, chunk);
                    let ms = took.elapsed().as_millis();
                    if found.slots.is_empty() {
                        tracing::debug!(
                            look = looks,
                            low_hits = found.low_hits,
                            in_movie = found.in_movie,
                            implausible = found.implausible,
                            mib = found.bytes >> 20,
                            ms,
                            "prompt glyphs: live family slot not found yet"
                        );
                    } else {
                        slots = found.slots;
                        let first = slots[0];
                        tracing::info!(
                            at = format_args!("{:#x}", first.family),
                            stride = first.stride,
                            copies = slots.len(),
                            strides = ?slots.iter().map(|s| s.stride).collect::<Vec<_>>(),
                            low_hits = found.low_hits,
                            in_movie = found.in_movie,
                            implausible = found.implausible,
                            mib = found.bytes >> 20,
                            ms,
                            "prompt glyphs: live family slot found at {:#x} after {:.1} s",
                            first.family,
                            begun.elapsed().as_secs_f32()
                        );
                        // The family may have changed since the serve.
                        written = served;
                        report(&slots, "found");
                        reported = Instant::now();
                    }
                }
                Some(_) => {}
                None => {
                    gave_up = true;
                    tracing::warn!(
                        looks,
                        "prompt glyphs: the live family slot was not found; prompts keep the family they were \
                         served with ({}). LEONIDA_PROMPTS_LIVE=0 serves one family's movie as before",
                        served.name()
                    );
                }
            }
        }
        if !slots.is_empty() {
            let now = family();
            if now != written {
                let n = write_family(memory, &mut slots, now);
                if slots.is_empty() {
                    tracing::info!("prompt glyphs: the live family slot is gone; looking for it again");
                    looks = 0;
                    since = begun.elapsed();
                } else {
                    if n > 0 {
                        tracing::info!(slots = n, "prompt glyphs: family written {} -> {}", written.name(), now.name());
                        report(&slots, "family written");
                    } else {
                        tracing::warn!("prompt glyphs: the live family slot could not be written ({})", now.name());
                    }
                    // Tried once a change, written or not.
                    written = now;
                }
            }
        }
        if !slots.is_empty() && reported.elapsed() >= Duration::from_secs(30) {
            slots.retain(|slot| still_there(memory, *slot));
            report(&slots, "every 30 s");
            reported = Instant::now();
        }
        sleep(Duration::from_millis(100));
    }
}

/// The process's own memory: committed private or mapped pages that are plain read-write (no guard, no
/// write-combining or uncached pages, which are the GPU's).
#[cfg(windows)]
pub struct Process;

#[cfg(windows)]
impl Memory for Process {
    fn regions(&self) -> Vec<(usize, usize)> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
        };
        let mut out = Vec::new();
        let mut at = 0x1_0000usize;
        let top = 0x7FFF_FFFF_0000usize;
        while at < top {
            // SAFETY: a plain C structure, for which all zeros is a value.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: VirtualQuery fills `info` for the region holding `at`; nothing is dereferenced.
            let got = unsafe {
                VirtualQuery(at as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>())
            };
            if got == 0 || info.RegionSize == 0 {
                break;
            }
            let start = info.BaseAddress as usize;
            if info.State == MEM_COMMIT
                && (info.Type == MEM_PRIVATE || info.Type == MEM_MAPPED)
                && info.Protect == PAGE_READWRITE
            {
                out.push((start, info.RegionSize));
            }
            at = start.saturating_add(info.RegionSize);
        }
        out
    }

    fn read(&self, at: usize, into: &mut [u8]) -> bool {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut done = 0usize;
        // SAFETY: the kernel copies at most `into.len()` bytes into `into` and fails where there is nothing to read.
        let ok = unsafe {
            ReadProcessMemory(GetCurrentProcess(), at as *const _, into.as_mut_ptr().cast(), into.len(), &mut done)
        };
        ok != 0 && done == into.len()
    }

    fn write(&self, at: usize, bytes: &[u8]) -> bool {
        use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut done = 0usize;
        // SAFETY: eight bytes of a slot whose sentinels were read just before; the kernel fails rather than
        // faults if the page went away meanwhile.
        let ok = unsafe {
            WriteProcessMemory(GetCurrentProcess(), at as *const _, bytes.as_ptr().cast(), bytes.len(), &mut done)
        };
        ok != 0 && done == bytes.len()
    }
}

/// Starts the thread that finds the slots and writes each change of family (once a process).
pub fn start(served: Family) {
    #[cfg(windows)]
    {
        static STARTED: std::sync::Once = std::sync::Once::new();
        STARTED.call_once(|| {
            let spawned = std::thread::Builder::new().name("leonida-prompts-live".into()).spawn(move || {
                use windows_sys::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                };
                // SAFETY: lowers this thread's own priority.
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
                follow(
                    &Process,
                    served,
                    crate::modules::gameinput::active_family,
                    std::thread::sleep,
                    || false,
                    4 << 20,
                );
            });
            if let Err(error) = spawned {
                tracing::warn!(%error, "prompt glyphs: the live prompt thread did not start");
            }
        });
    }
    #[cfg(not(windows))]
    let _ = served;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    /// A heap of `bytes` at `base`, one region, or several.
    struct Fake {
        base: usize,
        bytes: RefCell<Vec<u8>>,
        regions: Vec<(usize, usize)>,
        writes: Cell<usize>,
    }

    impl Fake {
        fn new(base: usize, len: usize) -> Fake {
            Fake { base, bytes: RefCell::new(vec![0xAB; len]), regions: vec![(base, len)], writes: Cell::new(0) }
        }

        fn put(&self, at: usize, bits: u64) {
            let o = at - self.base;
            self.bytes.borrow_mut()[o..o + 8].copy_from_slice(&bits.to_le_bytes());
        }

        fn get(&self, at: usize) -> u64 {
            let o = at - self.base;
            u64::from_le_bytes(self.bytes.borrow()[o..o + 8].try_into().unwrap())
        }

        /// The five slots at `low`, `stride` apart: the sentinels around `family`, and the counters at zero.
        fn slots(&self, low: usize, stride: usize, family: u64) {
            self.put(low, SENTINEL_LOW);
            self.put(low + stride, family);
            self.put(low + 2 * stride, SENTINEL_HIGH);
            self.put(low + 3 * stride, 0.0f64.to_bits());
            self.put(low + 4 * stride, 0.0f64.to_bits());
        }
    }

    impl Memory for Fake {
        fn regions(&self) -> Vec<(usize, usize)> {
            self.regions.clone()
        }

        fn read(&self, at: usize, into: &mut [u8]) -> bool {
            let bytes = self.bytes.borrow();
            let Some(o) = at.checked_sub(self.base) else { return false };
            match bytes.get(o..o + into.len()) {
                Some(src) => {
                    into.copy_from_slice(src);
                    true
                }
                None => false,
            }
        }

        fn write(&self, at: usize, bytes: &[u8]) -> bool {
            self.writes.set(self.writes.get() + 1);
            let o = at - self.base;
            self.bytes.borrow_mut()[o..o + bytes.len()].copy_from_slice(bytes);
            true
        }
    }

    const BASE: usize = 0x2_0000_0000;

    #[test]
    fn the_numbers_are_the_tool_s() {
        assert_eq!(&SENTINEL_LOW.to_be_bytes(), b"LEONIDA1");
        assert_eq!(&SENTINEL_HIGH.to_be_bytes(), b"LEONIDA2");
        assert_eq!(&FAMILY_UNSET.to_be_bytes(), b"LEONIDAF");
        assert_eq!(slot_bits(Family::KeyboardMouse), 2.0f64.to_bits());
        assert_eq!(slot_bits(Family::Xbox), 0.0f64.to_bits());
        // Low 32 bits zero: a torn read sees one family or the other.
        for f in [Family::Xbox, Family::PlayStation, Family::KeyboardMouse] {
            assert_eq!(slot_bits(f) & 0xFFFF_FFFF, 0);
        }
        assert!(f64::from_bits(SENTINEL_LOW).is_finite() && f64::from_bits(SENTINEL_HIGH).is_finite());
    }

    #[test]
    fn the_variable_turns_it_off_only_with_0_or_off() {
        assert!(enabled_by(None));
        assert!(enabled_by(Some("1")));
        assert!(enabled_by(Some("")));
        assert!(!enabled_by(Some("0")));
        assert!(!enabled_by(Some(" off ")));
    }

    #[test]
    fn the_served_movie_starts_with_the_family_in_use() {
        let mut movie = vec![7u8; 100];
        movie[41..49].copy_from_slice(&FAMILY_UNSET.to_le_bytes());
        let out = with_family(&movie, Family::KeyboardMouse).unwrap();
        assert_eq!(&out[41..49], &2.0f64.to_le_bytes());
        assert_eq!(out.len(), movie.len());
        assert_eq!(out[..41], movie[..41]);
        assert!(with_family(&[0u8; 100], Family::Xbox).is_none(), "no unset family");
        let mut twice = movie.clone();
        twice[60..68].copy_from_slice(&FAMILY_UNSET.to_le_bytes());
        assert!(with_family(&twice, Family::Xbox).is_none(), "two of them");
    }

    #[test]
    fn slots_are_found_at_every_stride_scaleform_might_use() {
        for stride in STRIDES {
            let heap = Fake::new(BASE, 1 << 16);
            heap.slots(BASE + 0x1238, stride, slot_bits(Family::PlayStation));
            let scan = scan(&heap, 4096);
            assert_eq!(scan.slots, vec![Slot { family: BASE + 0x1238 + stride, stride }], "stride {stride}");
            assert_eq!(scan.bytes, 1 << 16);
        }
        // Not yet served: the unset family counts too.
        let heap = Fake::new(BASE, 4096);
        heap.slots(BASE + 0x100, 16, FAMILY_UNSET);
        assert_eq!(scan(&heap, 4096).slots.len(), 1);
    }

    #[test]
    fn the_constant_pool_s_order_never_matches() {
        let heap = Fake::new(BASE, 1 << 14);
        // The pool: unset, high, low (highest address last), packed and with any stride after.
        heap.put(BASE + 0x200, FAMILY_UNSET);
        heap.put(BASE + 0x208, SENTINEL_HIGH);
        heap.put(BASE + 0x210, SENTINEL_LOW);
        heap.put(BASE + 0x218, slot_bits(Family::Xbox));
        let found = scan(&heap, 4096);
        assert!(found.slots.is_empty());
        assert_eq!(found.low_hits, 1);
        // A low sentinel with no high one above it, or something else between them, is not a find either.
        heap.slots(BASE + 0x800, 8, 3.0f64.to_bits());
        heap.put(BASE + 0x1000, SENTINEL_LOW);
        assert!(scan(&heap, 4096).slots.is_empty());
        // Unaligned copies are not looked at.
        heap.slots(BASE + 0x2004, 8, slot_bits(Family::Xbox));
        assert!(scan(&heap, 4096).slots.is_empty());
    }

    #[test]
    fn a_find_in_a_copy_of_the_movie_or_with_strange_counters_is_left_out() {
        let heap = Fake::new(BASE, 1 << 17);
        // A movie copy at 0x1000: its header, and a find 20,000 bytes into it.
        heap.bytes.borrow_mut()[0x1000..0x1008].copy_from_slice(b"GFX*\xf4\x6d\0\0");
        heap.slots(BASE + 0x1000 + 20_000, 8, slot_bits(Family::Xbox));
        // Past the copy's end: a find again.
        heap.slots(BASE + 0x1000 + 28_200, 8, slot_bits(Family::Xbox));
        // Counters that are not whole numbers.
        heap.slots(BASE + 0x10000, 16, slot_bits(Family::Xbox));
        heap.put(BASE + 0x10000 + 48, 0.5f64.to_bits());
        let found = scan(&heap, 4096);
        assert_eq!(found.slots, vec![Slot { family: BASE + 0x1000 + 28_208, stride: 8 }]);
        assert_eq!((found.in_movie, found.implausible), (1, 1));
        assert!(in_movie(&heap, BASE + 0x1000 + 20_000));
        assert!(!in_movie(&heap, BASE + 0x1000 + 28_200));
        assert!(!in_movie(&heap, BASE + 8), "nothing before it");
    }

    #[test]
    fn the_counters_are_read_through_the_layout() {
        let heap = Fake::new(BASE, 1 << 14);
        heap.slots(BASE + 0x200, 24, slot_bits(Family::Xbox));
        heap.put(BASE + 0x200 + 72, 12.0f64.to_bits());
        heap.put(BASE + 0x200 + 96, 3.0f64.to_bits());
        let slot = scan(&heap, 4096).slots[0];
        assert_eq!(counters(&heap, slot), Some(Counters { made: 12.0, shown: 3.0 }));
    }

    #[test]
    fn a_find_across_a_chunk_seam_is_seen_once() {
        for low in (4096 - 80..4096 + 8).step_by(8) {
            let heap = Fake::new(BASE, 3 * 4096);
            heap.slots(BASE + low, 32, slot_bits(Family::Xbox));
            let found = scan(&heap, 4096);
            assert_eq!(found.slots, vec![Slot { family: BASE + low + 32, stride: 32 }], "low at {low}");
        }
    }

    #[test]
    fn every_copy_is_found_and_regions_are_kept_apart() {
        let mut heap = Fake::new(BASE, 1 << 16);
        heap.regions = vec![(BASE, 0x4000), (BASE + 0x8000, 0x8000)];
        heap.slots(BASE + 0x100, 16, slot_bits(Family::Xbox));
        heap.slots(BASE + 0x9000, 16, slot_bits(Family::Xbox));
        heap.slots(BASE + 0x5000, 16, slot_bits(Family::Xbox)); // outside both regions
        let found = scan(&heap, 4096);
        assert_eq!(found.slots.len(), 2);
        assert_eq!(found.bytes, 0xC000);
    }

    #[test]
    fn a_change_is_written_only_where_the_sentinels_still_are() {
        let heap = Fake::new(BASE, 1 << 14);
        heap.slots(BASE + 0x100, 24, slot_bits(Family::PlayStation));
        heap.slots(BASE + 0x900, 24, slot_bits(Family::PlayStation));
        let mut slots = scan(&heap, 4096).slots;
        assert_eq!(slots.len(), 2);
        assert_eq!(write_family(&heap, &mut slots, Family::KeyboardMouse), 2);
        assert_eq!(heap.get(BASE + 0x100 + 24), slot_bits(Family::KeyboardMouse));
        // Something else between the sentinels: not ours any more.
        heap.put(BASE + 0x100 + 24, 0x1234);
        assert!(!still_there(&heap, slots[0]));
        heap.put(BASE + 0x100 + 24, slot_bits(Family::KeyboardMouse));
        // The second class went away and its memory was reused: it is dropped, not written.
        heap.put(BASE + 0x900, 0);
        assert_eq!(write_family(&heap, &mut slots, Family::PlayStation), 1);
        assert_eq!(slots.len(), 1);
        assert_eq!(heap.get(BASE + 0x900 + 24), slot_bits(Family::KeyboardMouse), "untouched");
        assert_eq!(heap.get(BASE + 0x100 + 24), slot_bits(Family::PlayStation));
    }

    #[test]
    fn the_looks_thin_out_and_end() {
        assert_eq!(next_look(0), Some(Duration::from_secs(2)));
        let all: Vec<_> = (0..).map_while(next_look).collect();
        assert!(all.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(all.last(), Some(&Duration::from_secs(600)));
    }

    #[test]
    fn following_finds_the_slots_and_writes_each_change_once() {
        let heap = Fake::new(BASE, 1 << 14);
        heap.slots(BASE + 0x400, 16, slot_bits(Family::PlayStation));
        // The family in use over the loop's turns: PlayStation, then the keyboard, then back.
        let turn = Cell::new(0usize);
        let family = || match turn.get() {
            0..=2 => Family::PlayStation,
            3..=5 => Family::KeyboardMouse,
            _ => Family::PlayStation,
        };
        // The first look is due 2 s after the serve; the test counts from a serve an hour ago, so it is due at once.
        let seen = RefCell::new(Vec::new());
        follow_from(&heap, Family::PlayStation, family, |_| {
            seen.borrow_mut().push(heap.get(BASE + 0x410));
            turn.set(turn.get() + 1);
        }, || turn.get() > 8);
        let seen = seen.into_inner();
        let ps = slot_bits(Family::PlayStation);
        let kb = slot_bits(Family::KeyboardMouse);
        assert_eq!(seen, vec![ps, ps, ps, kb, kb, kb, ps, ps, ps]);
        assert_eq!(heap.writes.get(), 2, "one write a change");
    }

    #[test]
    fn plausible_checks_nonnegative_whole_counters_below_one_billion() {
        let heap = Fake::new(BASE, 1 << 14);
        heap.slots(BASE + 0x200, 24, slot_bits(Family::Xbox));
        let slot = scan(&heap, 4096).slots[0];
        let set = |made: f64, shown: f64| {
            heap.put(BASE + 0x200 + 72, made.to_bits());
            heap.put(BASE + 0x200 + 96, shown.to_bits());
        };

        for &(made, shown, want) in &[
            (0.0, 0.0, true),
            (-0.0, 999_999_999.0, true),
            (1e9, 0.0, false),
            (-1.0, 0.0, false),
            (0.5, 0.0, false),
            (f64::NAN, 0.0, false),
            (f64::INFINITY, 0.0, false),
            (f64::NEG_INFINITY, 0.0, false),
        ] {
            set(made, shown);
            assert_eq!(plausible(&heap, slot), want, "made={made:?} shown={shown:?}");
        }
    }

    /// `follow` with the first look due at once.
    fn follow_from(
        memory: &Fake,
        served: Family,
        family: impl Fn() -> Family,
        sleep: impl FnMut(Duration),
        stop: impl Fn() -> bool,
    ) {
        let begun = Instant::now() - Duration::from_secs(3600);
        follow_with(memory, served, family, sleep, stop, 4096, begun);
    }
}

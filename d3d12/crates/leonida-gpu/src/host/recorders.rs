//! The command allocators host lists record into, shared between lists
//! (`LEONIDA_ALLOCATOR_RING`, on; `0`: one allocator for each list and one
//! for each prelude, as before).
//!
//! A D3D12 command allocator keeps the memory of the most that was ever
//! recorded into it since it was made: `Reset` makes it reusable, not
//! smaller. And the driver keeps what an allocator let go for its own later
//! use: Windows does not get it back. With an allocator for every host list
//! and for every prelude, some 2,500 in the world, the process's commit held
//! the sum of each one's largest recording. Measured on an RTX 3080 10 GB
//! (driver 32.0.16.1088), Series X, in the world: eight committed regions of
//! 1,024 MB, four of them not the Rust heap (mimalloc's own statistics: four
//! arenas, 2.9 GiB committed), and 81 write-combined regions of 32 MB. A
//! device test on that card: 999 lists of 20,000 copies each on allocators
//! of their own took 2,629 MB (1,024 MB and 227 MB private regions and 44
//! write-combined ones of 32 MB); resetting the allocators kept all of it,
//! releasing every allocator and list gave back 10 MB.
//!
//! Here a recording takes an allocator only while it lasts: a list is made
//! closed with none ([`crate::host::Host::new_closed_list`]), and each reset
//! of it takes one ([`Recording::begin`]). D3D12 allows one list recording
//! into an allocator at a time and any number of closed recordings in it; an
//! allocator may be reset only when every list recorded into it has run. So
//! an allocator one list has closed in is given to the next list that begins
//! (appended, up to [`APPENDS`] recordings), and it is reset and used from
//! the start again once each of its recordings is over ([`Recording`]
//! dropped: its list reset again after its run, or let go behind the
//! submissions running). What the allocators hold is then about the most
//! that was recorded and not yet run at once (the ring keeps its allocators,
//! as the driver keeps what they took).
//!
//! With the switch off each list and each prelude keeps an allocator of its
//! own ([`Recording::home_slot`]): the same rules, an allocator nobody else
//! takes, reset when the recordings in it are over.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether allocators are shared ([`self`]).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_ALLOCATOR_RING").is_none_or(|v| v != "0"))
}

/// Recordings an allocator takes before it is sealed: no list begins in it
/// again until it was reset. The memory of a sealed allocator stays until
/// the last of these has run, so a recording that waits long holds no more
/// than this many with it. (4 held as much in a run as 16, with 462
/// allocators against 134.)
const APPENDS: u32 = 16;

struct Slot {
    allocator: Option<ID3D12CommandAllocator>,
    /// A list records into it now.
    recording: bool,
    /// Recordings in it that are not over.
    alive: u32,
    /// Recordings begun in it since its last reset.
    appended: u32,
    /// Only its owner records into it ([`Recording::home_slot`]).
    home: bool,
    /// Its owner let go of it: it goes once nothing of it runs.
    forgotten: bool,
    /// Being reset with the lock not held ([`Ring::settle`]).
    resetting: bool,
    /// When its first recording since its last reset began
    /// ([`crate::host::now_ms`]), for the memory line.
    since: u64,
}

impl Slot {
    fn new(allocator: Option<ID3D12CommandAllocator>, home: bool) -> Slot {
        Slot { allocator, recording: false, alive: 0, appended: 0, home, forgotten: false, resetting: false, since: 0 }
    }
}

#[derive(Default)]
struct Ring {
    slots: Vec<Slot>,
    /// Shared allocators no list records into, with room for more
    /// recordings: the next to begin takes the newest.
    open: Vec<usize>,
    /// Shared allocators reset and holding nothing.
    empty: Vec<usize>,
    /// Places of slots let go ([`Recording::forget_home`]), for new ones.
    gone: Vec<usize>,
}

// SAFETY: D3D12 allocators are free-threaded objects; what a slot says is
// changed only under the ring's lock.
unsafe impl Send for Ring {}

static RING: Mutex<Ring> = Mutex::new(Ring { slots: Vec::new(), open: Vec::new(), empty: Vec::new(), gone: Vec::new() });

/// Since the start: allocators made, resets, recordings begun appended to an
/// allocator another list had closed in.
pub(crate) static COUNTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn now() -> u64 {
    #[cfg(not(test))]
    return crate::host::now_ms();
    #[cfg(test)]
    0
}

fn ring() -> std::sync::MutexGuard<'static, Ring> {
    RING.lock().unwrap_or_else(|e| e.into_inner())
}

/// An allocator to reset once the ring's lock is let go ([`Ring::settle`]).
struct ToReset(usize, ID3D12CommandAllocator);

impl ToReset {
    /// Resets the allocator (no lock held: the slot is marked `resetting`
    /// and nobody takes it) and gives the slot back.
    fn run(self) {
        let ToReset(at, allocator) = self;
        // SAFETY: every list recorded into it since its last reset has run or
        // never will, and none records into it.
        if let Err(e) = unsafe { allocator.Reset() } {
            crate::host::fail(format_args!("a command allocator did not reset ({e})"));
        }
        COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ring().reset_done(at);
    }
}

impl Ring {
    fn add(&mut self, slot: Slot) -> usize {
        COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        match self.gone.pop() {
            Some(at) => {
                self.slots[at] = slot;
                at
            }
            None => {
                self.slots.push(slot);
                self.slots.len() - 1
            }
        }
    }

    /// A shared allocator for a recording to begin in: one another list
    /// closed in, else an empty one (`None`: one is to be made).
    fn take(&mut self) -> Option<(usize, ID3D12CommandAllocator)> {
        let appended = !self.open.is_empty();
        let at = *self.open.last().or_else(|| self.empty.last())?;
        let allocator = self.slots[at].allocator.clone()?;
        if appended {
            self.open.pop();
            COUNTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.empty.pop();
        }
        self.begin_in(at);
        Some((at, allocator))
    }

    /// A recording begins in slot `at`.
    fn begin_in(&mut self, at: usize) {
        let slot = &mut self.slots[at];
        debug_assert!(!slot.recording && !slot.resetting && slot.appended < APPENDS);
        slot.recording = true;
        slot.alive += 1;
        if slot.appended == 0 {
            slot.since = now();
        }
        slot.appended += 1;
    }

    /// The recording in slot `at` was closed.
    fn ended(&mut self, at: usize) {
        let slot = &mut self.slots[at];
        slot.recording = false;
        if !slot.home && slot.appended < APPENDS && slot.alive > 0 {
            self.open.push(at);
        }
    }

    /// A recording in slot `at` is over: its list ran or never will.
    fn over(&mut self, at: usize) -> Option<ToReset> {
        let slot = &mut self.slots[at];
        slot.alive = slot.alive.saturating_sub(1);
        self.settle(at)
    }

    /// If nothing in slot `at` runs or records: lets it go if its owner went,
    /// else marks it to be reset ([`ToReset`], outside the lock).
    fn settle(&mut self, at: usize) -> Option<ToReset> {
        let slot = &mut self.slots[at];
        if slot.alive > 0 || slot.recording || slot.resetting {
            return None;
        }
        if slot.forgotten {
            *slot = Slot::new(None, false);
            self.gone.push(at);
            return None;
        }
        if slot.appended == 0 {
            return None;
        }
        // (A slot with no allocator is one of the tests': marked, it waits
        // for their `reset_done`. Every other slot has one.)
        let allocator = slot.allocator.clone();
        slot.resetting = true;
        self.open.retain(|&o| o != at);
        Some(ToReset(at, allocator?))
    }

    /// Slot `at`'s allocator was reset: from the start again.
    fn reset_done(&mut self, at: usize) {
        let slot = &mut self.slots[at];
        slot.resetting = false;
        slot.appended = 0;
        if slot.forgotten {
            *slot = Slot::new(None, false);
            self.gone.push(at);
        } else if !slot.home {
            self.empty.push(at);
        }
    }
}

/// A recording into one of the allocators: the list's, from its reset to
/// its next (dropped there, after the list ran, or with the list).
pub(crate) struct Recording {
    at: usize,
    open: bool,
    /// The list's own recording, not its prelude's.
    own: bool,
}

impl Recording {
    /// Begins a recording in a shared allocator ([`on`]); `device` makes one
    /// if none is free. With its allocator, to reset the list with.
    pub(crate) fn begin(device: &ID3D12Device) -> Option<(Recording, ID3D12CommandAllocator)> {
        if let Some((at, allocator)) = ring().take() {
            return Some((Recording { at, open: true, own: false }, allocator));
        }
        // (Made with no lock held.)
        // SAFETY: plain object creation.
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.ok()?;
        let mut ring = ring();
        let at = ring.add(Slot::new(Some(allocator.clone()), false));
        ring.begin_in(at);
        Some((Recording { at, open: true, own: false }, allocator))
    }

    /// Begins a recording in the allocator only its owner takes (a slot made
    /// by [`Recording::home_slot`]), after the recordings still in it, as
    /// one allocator takes a list's recordings until it is reset (a list
    /// named twice in a submission records its prelude twice before then).
    pub(crate) fn begin_home(home: usize) -> Option<(Recording, ID3D12CommandAllocator)> {
        let mut ring = ring();
        let slot = &ring.slots[home];
        if slot.recording || slot.resetting {
            return None;
        }
        let allocator = slot.allocator.clone()?;
        let slot = &mut ring.slots[home];
        slot.recording = true;
        slot.alive += 1;
        slot.appended += 1;
        Some((Recording { at: home, open: true, own: false }, allocator))
    }

    /// A new allocator of a list's own (the switch off), as a slot.
    pub(crate) fn home_slot(device: &ID3D12Device) -> Option<usize> {
        // SAFETY: plain object creation.
        let allocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.ok()?;
        Some(ring().add(Slot::new(Some(allocator), true)))
    }

    /// Lets go of a home slot whose owner goes: its allocator goes once the
    /// last recording in it is over (at once if none is).
    pub(crate) fn forget_home(home: usize) {
        let mut ring = ring();
        ring.slots[home].forgotten = true;
        let reset = ring.settle(home);
        drop(ring);
        if let Some(reset) = reset {
            reset.run();
        }
    }

    /// The same recording, as the list's own (not its prelude's).
    pub(crate) fn own(mut self) -> Recording {
        self.own = true;
        self
    }

    /// Whether it is the list's own recording.
    pub(crate) fn is_own(&self) -> bool {
        self.own
    }

    /// Whether the list still records into it.
    pub(crate) fn is_open(&self) -> bool {
        self.open
    }

    /// The list closed: another list may begin in the allocator.
    pub(crate) fn ended(&mut self) {
        if std::mem::take(&mut self.open) {
            ring().ended(self.at);
        }
    }

    /// The slot it records in (tests).
    #[cfg(test)]
    pub(crate) fn slot(&self) -> usize {
        self.at
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let mut ring = ring();
        if std::mem::take(&mut self.open) {
            ring.ended(self.at);
        }
        let reset = ring.over(self.at);
        drop(ring);
        if let Some(reset) = reset {
            reset.run();
        }
    }
}

/// For the memory line: shared allocators, those another list may begin in,
/// those empty, and those whose recordings are not all over; and of these,
/// how many began their first recording more than 1 s, 10 s and 60 s ago.
pub(crate) fn census() -> [usize; 7] {
    let ring = ring();
    let shared = ring.slots.iter().filter(|s| !s.home && s.allocator.is_some()).count();
    let waiting: Vec<u64> =
        ring.slots.iter().filter(|s| !s.home && s.alive > 0).map(|s| now().saturating_sub(s.since)).collect();
    let older = |ms: u64| waiting.iter().filter(|&&age| age > ms).count();
    [shared, ring.open.len(), ring.empty.len(), waiting.len(), older(1_000), older(10_000), older(60_000)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ring of `n` shared slots, empty, with no allocators: `take` and
    /// `settle` work on the bookkeeping alone (a slot with no allocator is
    /// marked reset at once by `reset_done`).
    fn ring_with(n: usize) -> Ring {
        let mut ring = Ring::default();
        for _ in 0..n {
            ring.add(Slot::new(None, false));
        }
        ring.empty = (0..n).rev().collect();
        ring
    }

    /// `take` on a ring without allocators: the slot, bookkept as begun.
    fn take(ring: &mut Ring) -> Option<usize> {
        let at = if let Some(at) = ring.open.pop() { at } else { ring.empty.pop()? };
        ring.begin_in(at);
        Some(at)
    }

    /// `over`, with the reset it asks for done at once.
    fn over(ring: &mut Ring, at: usize) {
        ring.over(at);
        if ring.slots[at].resetting {
            ring.reset_done(at);
        }
    }

    #[test]
    fn a_closed_recording_lends_its_allocator_to_the_next() {
        let mut ring = ring_with(2);
        let a = take(&mut ring).unwrap();
        // While `a` records, the next takes another.
        let b = take(&mut ring).unwrap();
        assert_ne!(a, b);
        ring.ended(a);
        let c = take(&mut ring).unwrap();
        assert_eq!(c, a, "appended to the allocator a closed recording is in");
        assert_eq!(ring.slots[a].alive, 2);
        // Reset only when both recordings in it are over.
        ring.ended(c);
        over(&mut ring, a);
        assert_eq!(ring.slots[a].alive, 1);
        assert!(!ring.empty.contains(&a));
        over(&mut ring, a);
        assert!(ring.empty.contains(&a) && !ring.open.contains(&a));
        assert_eq!(ring.slots[a].appended, 0);
    }

    #[test]
    fn a_recording_still_open_keeps_its_allocator_from_a_reset() {
        let mut ring = ring_with(1);
        let a = take(&mut ring).unwrap();
        ring.ended(a);
        let b = take(&mut ring).unwrap();
        assert_eq!(a, b);
        // The first recording is over; the second still records.
        assert!(ring.over(a).is_none(), "not reset under an open list");
        ring.ended(b);
        over(&mut ring, b);
        assert!(ring.empty.contains(&a));
    }

    #[test]
    fn a_slot_being_reset_is_nobody_elses() {
        let mut ring = ring_with(1);
        let a = take(&mut ring).unwrap();
        ring.ended(a);
        ring.over(a);
        assert!(ring.slots[a].resetting);
        assert!(take(&mut ring).is_none(), "neither open nor empty while it resets");
        ring.reset_done(a);
        assert_eq!(take(&mut ring), Some(a));
    }

    #[test]
    fn an_allocator_is_sealed_after_its_appends() {
        let mut ring = ring_with(1);
        let first = take(&mut ring).unwrap();
        ring.ended(first);
        for _ in 1..APPENDS {
            let at = take(&mut ring).unwrap();
            assert_eq!(at, first);
            ring.ended(at);
        }
        assert!(!ring.open.contains(&first), "sealed");
        assert!(take(&mut ring).is_none(), "nothing shared to take: one is to be made");
        for _ in 0..APPENDS {
            over(&mut ring, first);
        }
        assert!(ring.empty.contains(&first));
    }

    #[test]
    fn a_home_slot_is_nobody_elses_and_goes_with_its_owner() {
        let mut ring = ring_with(0);
        let home = ring.add(Slot::new(None, true));
        // Two recordings in a row before either is over (a prelude recorded
        // twice in one submission), as `begin_home` lets them.
        for _ in 0..2 {
            let slot = &mut ring.slots[home];
            slot.recording = true;
            slot.alive += 1;
            slot.appended += 1;
            ring.ended(home);
        }
        assert!(ring.open.is_empty(), "never lent");
        over(&mut ring, home);
        over(&mut ring, home);
        assert!(ring.empty.is_empty(), "kept for its owner");
        assert_eq!(ring.slots[home].appended, 0, "reset");
        // The owner goes while a recording in it runs: the slot goes after.
        ring.slots[home].alive = 1;
        ring.slots[home].forgotten = true;
        assert!(ring.settle(home).is_none());
        assert!(ring.gone.is_empty());
        over(&mut ring, home);
        assert_eq!(ring.gone, vec![home]);
    }
}

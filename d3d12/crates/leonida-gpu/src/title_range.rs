//! The addresses translated shaders reach, held for the title (`LEONIDA_TITLE_RANGE`).
//!
//! A shader that reads or writes title memory by address finds it through a directory of 64 KiB
//! pages below 2^37 (`leonida_shader`'s `MEMORY_PAGES`; its last page is the empty one an access
//! out of range lands on), so the title's memory (`xmem`'s `XMemVirtualAlloc`) and the lists' upload
//! arenas ([`crate::upload`]) have to lie in [4 GiB, 2^37 - 64 KiB). Nothing kept that range for
//! them, and a library in the process can take it: NVIDIA's `cuInit` reserves 68 GiB and 28 GiB
//! at the first free 4 GiB-aligned places from 8 GiB (a third-party frame generation unlocker calls
//! it on RTX 30 cards). Then the arenas fell from 29 to 8, an upload came back null and the title
//! stopped while the world loaded (measured, 2 runs of 2).
//!
//! So at the start ([`keep`], before a library that reserves address space loads) every free
//! place of the range is reserved with no access, in pieces of at most [`STEP`] that end on its
//! multiples: nothing is committed, and a reservation of anyone else goes elsewhere. A request of the title or
//! for an arena takes the lowest place held that fits: the pieces under it are released and the
//! request is made inside them at once; what it leaves of them is reserved again, as is what the
//! title frees later. Between the release and the request another thread can take the place; the
//! request is then made in the next place, [`ATTEMPTS`] times at most. Where it cannot be placed
//! in the range, the caller says so in the log and makes the request as before.
//! `LEONIDA_TITLE_RANGE=0`: nothing is held, as before (the arenas' end before the directory's
//! empty page and their heap fallback, [`crate::upload`], stay: they are right either way).
//!
//! The same is done for the 32-bit window, [2 GiB, 4 GiB) ([`keep_low_window`],
//! `LEONIDA_XMEM_LOW_WINDOW=0`: nothing is held there): per console behaviour a request for 32-bit
//! memory gets an address in it and nothing else of the process lies there, while here the images,
//! heaps and drivers of the process take it first (a 185 MB request of the title was refused with
//! a 27.8 MiB free run left). It is held at the start like the range above, with whatever of it is
//! still free, and `xmem` serves the 32-bit requests of the title from it.
//!
//! Plain reservations, not placeholders: a placeholder could be split and replaced in place, with
//! no moment where the place is free, but write-watched memory made in one (the arenas, most of
//! the title's) cannot be turned back into a placeholder when it is freed (the host refuses it,
//! `ERROR_INVALID_PARAMETER`, measured on Windows 11), and the title makes placeholders of its own
//! in the range.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;

use windows_sys::Win32::System::Memory::{
    MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc,
    VirtualFree, VirtualQuery,
};

/// The range's first address: the title's 32-bit memory lies below.
pub const LOW: usize = 1 << 32;
/// The range's end: the directory's last page, the empty one, is left out.
pub const HIGH: usize = (1 << 37) - GRANULE;
/// The window the console keeps for 32-bit requests: [2 GiB, 4 GiB) (`LEONIDA_XMEM_LOW_WINDOW`).
pub const LOW_WINDOW: (usize, usize) = (2 << 30, LOW);
/// What reservations start on (and a directory page).
const GRANULE: usize = 64 << 10;
/// The largest piece held; pieces end on its multiples.
const STEP: usize = 1 << 30;
/// Places tried for one request when another thread takes them first.
const ATTEMPTS: usize = 4;

/// Places of an address range held with no access, until a request takes them.
pub struct Range {
    lo: usize,
    hi: usize,
    /// The pieces held, start to end.
    pieces: BTreeMap<usize, usize>,
}

/// Where a request goes.
#[derive(Clone, Copy, Debug)]
pub enum Where {
    /// In [lowest, highest] (the request's own bounds): the lowest place first, or with `top_down`
    /// the highest.
    Anywhere {
        lowest: usize,
        highest: usize,
        top_down: bool,
    },
    /// At this address.
    At(usize),
}

/// Why a request was not placed in the range (the caller then asks the host as before).
#[derive(Debug, PartialEq, Eq)]
pub enum Miss {
    /// The range is not held, or the request is not for it.
    NotOurs,
    /// No place held fits.
    Full,
    /// Every place tried was taken by another thread first.
    Taken,
    /// The request failed in a place still free (refused for itself, as a commit past the limit).
    Refused,
}

impl Range {
    /// Holds every free place of [lo, hi).
    pub fn reserve(lo: usize, hi: usize) -> Range {
        let mut range = Range {
            lo,
            hi,
            pieces: BTreeMap::new(),
        };
        range.hold(lo, hi);
        range
    }

    /// Bytes held.
    pub fn held(&self) -> usize {
        self.pieces.iter().map(|(start, end)| end - start).sum()
    }

    /// Places a request of `size` bytes on `align` (0: 64 KiB): releases the pieces under the
    /// place, and `alloc(from, to)` makes the request in [from, to) (for [`Where::Anywhere`] a
    /// whole number of 64 KiB, as address requirements want); it gives the address, or 0.
    pub fn take(
        &mut self,
        size: usize,
        align: usize,
        at: Where,
        mut alloc: impl FnMut(usize, usize) -> usize,
    ) -> Result<usize, Miss> {
        let len = up(size.max(1)).ok_or(Miss::NotOurs)?;
        let ours = match at {
            Where::Anywhere {
                lowest, highest, ..
            } => lowest < self.hi && highest >= self.lo,
            Where::At(at) => self.overlaps(at, at.saturating_add(len)),
        };
        if !ours {
            return Err(Miss::NotOurs);
        }
        for _ in 0..ATTEMPTS {
            let start = match at {
                Where::At(at) => at,
                Where::Anywhere {
                    lowest,
                    highest,
                    top_down,
                } => {
                    let end = highest.saturating_add(1);
                    fit(&self.pieces, len, align.max(GRANULE), lowest, end, top_down)
                        .ok_or(Miss::Full)?
                }
            };
            let stop = start.saturating_add(len);
            let (from, to) = self.release(start, stop);
            let got = alloc(start, stop);
            if got != 0 {
                self.hold(from, got);
                self.hold(up(got.saturating_add(size)).unwrap_or(usize::MAX), to);
                return Ok(got);
            }
            let free = free_at(start, stop);
            self.hold(from, to);
            // A place still free refused the request itself; one taken by another thread is
            // looked for again.
            if free || matches!(at, Where::At(_)) {
                return Err(Miss::Refused);
            }
        }
        Err(Miss::Taken)
    }

    /// `at` was freed: the free place there is held again.
    pub fn give_back(&mut self, at: usize) {
        if (self.lo..self.hi).contains(&at) {
            self.hold(at, free_end(at));
        }
    }

    fn overlaps(&self, from: usize, to: usize) -> bool {
        self.pieces
            .range(..to)
            .next_back()
            .is_some_and(|(_, &end)| end > from)
    }

    /// Releases the pieces that overlap [from, to); the span they covered (empty if none).
    fn release(&mut self, from: usize, to: usize) -> (usize, usize) {
        let mut span: Option<(usize, usize)> = None;
        while let Some((&start, &end)) = self.pieces.range(..to).next_back() {
            if end <= from {
                break;
            }
            self.pieces.remove(&start);
            // SAFETY: a whole reservation of ours, with no access and nothing committed.
            if unsafe { VirtualFree(start as *mut c_void, 0, MEM_RELEASE) } == 0 {
                let error = std::io::Error::last_os_error();
                tracing::warn!(
                    at = format_args!("{start:#x}"),
                    %error,
                    "a held piece of the title's range would not be released"
                );
            }
            span = Some((start, span.map_or(end, |s| s.1)));
        }
        span.unwrap_or((from, from))
    }

    /// Reserves the free places of [from, to) (within the range), in pieces that end on
    /// multiples of [`STEP`]. Where a piece is refused (another thread took part of it meanwhile),
    /// the host is asked again what is free there, once; what another thread took is left to it.
    fn hold(&mut self, from: usize, to: usize) {
        let to = to.min(self.hi) / GRANULE * GRANULE;
        let Some(mut at) = up(from.max(self.lo)) else {
            return;
        };
        let mut refused = None;
        while at < to {
            let end = free_end(at).min(to) / GRANULE * GRANULE;
            if end <= at {
                at = up(next_region(at)).unwrap_or(usize::MAX);
                continue;
            }
            let stop = ((at / STEP + 1) * STEP).min(end);
            // SAFETY: a fresh reservation with no access at an address of ours to choose.
            let got =
                unsafe { VirtualAlloc(at as *const c_void, stop - at, MEM_RESERVE, PAGE_NOACCESS) };
            if got as usize == at {
                self.pieces.insert(at, stop);
                at = stop;
            } else if refused == Some(at) {
                at = stop;
            } else {
                refused = Some(at);
            }
        }
    }
}

impl Drop for Range {
    fn drop(&mut self) {
        for &start in self.pieces.keys() {
            // SAFETY: a whole reservation of ours.
            unsafe { VirtualFree(start as *mut c_void, 0, MEM_RELEASE) };
        }
    }
}

/// `n` up to a whole number of 64 KiB.
fn up(n: usize) -> Option<usize> {
    n.checked_next_multiple_of(GRANULE)
}

/// What the host says of the pages at `at`.
fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: plain data, filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size; nothing at `at` is touched.
    let n = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    (n != 0).then_some(info)
}

/// The end of the free pages from `at` (`at` itself if its page is not free).
fn free_end(at: usize) -> usize {
    match query(at) {
        Some(info) if info.State == MEM_FREE => {
            (info.BaseAddress as usize).saturating_add(info.RegionSize)
        }
        _ => at,
    }
}

/// The end of the pages from `at` that are alike (one page on, if the host will not say).
fn next_region(at: usize) -> usize {
    query(at).map_or(at + 4096, |info| {
        (info.BaseAddress as usize)
            .saturating_add(info.RegionSize)
            .max(at + 4096)
    })
}

/// Whether [from, to) is all free.
fn free_at(from: usize, to: usize) -> bool {
    free_end(from) >= to
}

/// The place of `len` bytes on `align` in [lowest, end) that lies in pieces side by side: the
/// lowest, or with `top_down` the highest.
fn fit(
    pieces: &BTreeMap<usize, usize>,
    len: usize,
    align: usize,
    lowest: usize,
    end: usize,
    top_down: bool,
) -> Option<usize> {
    // The pieces side by side, as runs.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&start, &stop) in pieces {
        match runs.last_mut() {
            Some(run) if run.1 == start => run.1 = stop,
            _ => runs.push((start, stop)),
        }
    }
    let place = |&(start, stop): &(usize, usize)| {
        let (start, stop) = (start.max(lowest), stop.min(end));
        if top_down {
            let at = stop.checked_sub(len)? / align * align;
            (at >= start).then_some(at)
        } else {
            let at = start.checked_next_multiple_of(align)?;
            (at.checked_add(len)? <= stop).then_some(at)
        }
    };
    if top_down {
        runs.iter().rev().find_map(place)
    } else {
        runs.iter().find_map(place)
    }
}

static KEPT: Mutex<Option<Range>> = Mutex::new(None);
static LOW_KEPT: Mutex<Option<Range>> = Mutex::new(None);

/// The range [`keep`] holds, if it does.
pub fn kept() -> &'static Mutex<Option<Range>> {
    &KEPT
}

/// The 32-bit window [`keep_low_window`] holds, if it does.
pub fn low_kept() -> &'static Mutex<Option<Range>> {
    &LOW_KEPT
}

/// The held range an address belongs to: the 32-bit window below 4 GiB, the title's range above.
pub fn kept_at(address: usize) -> &'static Mutex<Option<Range>> {
    if address < LOW { &LOW_KEPT } else { &KEPT }
}

/// Holds what the run needs of the address space, before a library that reserves address space
/// has loaded: the title's range and the 32-bit window.
pub fn keep() {
    keep_range();
    keep_low_window();
}

/// Holds the free places of the 32-bit window [2 GiB, 4 GiB) for the run
/// (`LEONIDA_XMEM_LOW_WINDOW=0`: not). What it does not get is left to others and said in one
/// line; the 32-bit requests are then served with what was held, and past it by the host as before.
fn keep_low_window() {
    if !wanted(std::env::var_os("LEONIDA_XMEM_LOW_WINDOW").as_deref()) {
        tracing::info!(
            "32-bit window not held (LEONIDA_XMEM_LOW_WINDOW=0): 32-bit requests are made anywhere \
             below 4 GiB"
        );
        return;
    }
    let (lo, hi) = LOW_WINDOW;
    let range = Range::reserve(lo, hi);
    let (held, of) = (range.held(), hi - lo);
    if held < of {
        tracing::warn!(
            held_mb = held >> 20,
            of_mb = of >> 20,
            "32-bit window: only part of [2 GiB, 4 GiB) was free to hold (something loaded with the \
             process lies in it); 32-bit requests are served from what was held, then from the host"
        );
    } else {
        tracing::info!(
            held_mb = held >> 20,
            "32-bit window held: [2 GiB, 4 GiB) reserved with no access for the title's 32-bit \
             requests (LEONIDA_XMEM_LOW_WINDOW)"
        );
    }
    *LOW_KEPT.lock().unwrap_or_else(|e| e.into_inner()) = Some(range);
}

/// Holds the range for the run (`LEONIDA_TITLE_RANGE=0`: not).
fn keep_range() {
    if !wanted(std::env::var_os("LEONIDA_TITLE_RANGE").as_deref()) {
        tracing::info!(
            "title range not held (LEONIDA_TITLE_RANGE=0): other libraries can take the addresses \
             shaders reach"
        );
        return;
    }
    let range = Range::reserve(LOW, HIGH);
    if range.held() < (HIGH - LOW) / 16 * 15 {
        tracing::warn!(
            held_mb = range.held() >> 20,
            of_mb = (HIGH - LOW) >> 20,
            "title range: much of it was taken before it was held (a library loaded with the \
             process?)"
        );
    }
    tracing::info!(
        held_mb = range.held() >> 20,
        pieces = range.pieces.len(),
        "title range held: the free places of [4 GiB, 128 GiB - 64 KiB) reserved with no access, \
         for the title's memory and the lists' upload arenas (LEONIDA_TITLE_RANGE)"
    );
    *KEPT.lock().unwrap_or_else(|e| e.into_inner()) = Some(range);
}

/// A switch (`LEONIDA_TITLE_RANGE`, `LEONIDA_XMEM_LOW_WINDOW`): on unless `0`.
fn wanted(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// [`Range::take`] in `range`, if it is held.
pub fn place(
    range: &Mutex<Option<Range>>,
    size: usize,
    align: usize,
    at: Where,
    alloc: impl FnMut(usize, usize) -> usize,
) -> Result<usize, Miss> {
    range
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .map_or(Err(Miss::NotOurs), |r| r.take(size, align, at, alloc))
}

/// [`Range::give_back`] in `range`, if it is held.
pub fn freed(range: &Mutex<Option<Range>>, at: usize) {
    if let Some(r) = range.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        r.give_back(at);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MemExtendedParameterAddressRequirements,
        VirtualAlloc2,
    };

    const G: usize = 1 << 30;
    const MIB: usize = 1 << 20;

    /// A no-access reservation of `len` bytes anywhere in [from, to), as a library makes one where
    /// it finds room (CUDA's `cuInit`, from 8 GiB): its address, or 0.
    pub(crate) fn reserve_within(from: usize, to: usize, len: usize) -> usize {
        let mut requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: from as *mut _,
            HighestEndingAddress: (to - 1) as *mut _,
            Alignment: 0,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        // SAFETY: a fresh reservation; the parameter points at `requirements`, which outlives
        // the call.
        unsafe {
            VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null(),
                len,
                MEM_RESERVE,
                PAGE_NOACCESS,
                &mut parameter,
                1,
            ) as usize
        }
    }

    /// A reservation at `at` exactly: whether it was made (it is released at once).
    pub(crate) fn foreign_fits_at(at: usize, len: usize) -> bool {
        // SAFETY: a fresh reservation, released at once if made.
        let p = unsafe { VirtualAlloc(at as *const c_void, len, MEM_RESERVE, PAGE_NOACCESS) };
        // SAFETY: ours, if made.
        !p.is_null() && unsafe { VirtualFree(p, 0, MEM_RELEASE) } != 0
    }

    pub(crate) fn release(at: usize) {
        // SAFETY: a whole allocation the test made.
        assert_ne!(unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) }, 0);
    }

    /// A range of `size` bytes held at the first free place from `near` (each test its own `near`,
    /// far above the memory other tests take from 4 GiB up), and its start.
    pub(crate) fn test_range(size: usize, near: usize) -> (Range, usize) {
        let at = reserve_within(near, near + 16 * G, size);
        assert_ne!(at, 0, "no free place for a test range");
        release(at);
        let range = Range::reserve(at, at + size);
        assert_eq!(
            range.held(),
            size,
            "another thread took part of the test range"
        );
        (range, at)
    }

    fn pieces(list: &[(usize, usize)]) -> BTreeMap<usize, usize> {
        list.iter().copied().collect()
    }

    #[test]
    fn the_range_ends_where_the_directory_does() {
        assert_eq!(LOW, 1 << 32);
        // The directory has `MEMORY_PAGES` pages of 64 KiB; the last is the empty one.
        let pages = leonida_shader::emit::MEMORY_PAGES as usize;
        assert_eq!(
            HIGH,
            (pages - 1) * GRANULE,
            "the range must stop before the directory's empty page"
        );
    }

    #[test]
    fn the_lowest_place_that_fits_is_found() {
        let p = pieces(&[(10 * G, 11 * G), (12 * G, 13 * G), (13 * G, 14 * G)]);
        assert_eq!(fit(&p, G / 2, GRANULE, 0, usize::MAX, false), Some(10 * G));
        // Pieces side by side make one place.
        assert_eq!(fit(&p, 2 * G, GRANULE, 0, usize::MAX, false), Some(12 * G));
        // Within the request's own bounds, on its alignment.
        assert_eq!(
            fit(&p, GRANULE, 2 * MIB, 10 * G + 1, usize::MAX, false),
            Some(10 * G + 2 * MIB)
        );
        // Never past the end.
        assert_eq!(fit(&p, 2 * G, GRANULE, 0, 14 * G - 1, false), None);
        assert_eq!(fit(&p, 3 * G, GRANULE, 0, usize::MAX, false), None);
    }

    #[test]
    fn top_down_finds_the_highest_place() {
        let p = pieces(&[(10 * G, 11 * G), (12 * G, 13 * G), (13 * G, 14 * G)]);
        assert_eq!(
            fit(&p, G / 2, GRANULE, 0, usize::MAX, true),
            Some(14 * G - G / 2)
        );
        assert_eq!(fit(&p, G, 2 * MIB, 0, 13 * G + GRANULE, true), Some(12 * G));
        assert_eq!(fit(&p, G, GRANULE, 0, 12 * G, true), Some(10 * G));
    }

    #[test]
    fn a_held_range_keeps_other_reservations_out_until_dropped() {
        let (range, lo) = test_range(2 * G, 64 * G);
        assert_eq!(range.held(), 2 * G);
        // As CUDA's `cuInit` asks: at a given place, and anywhere from a given place.
        assert!(
            !foreign_fits_at(lo + G, G),
            "a reservation at a held place was not refused"
        );
        assert_eq!(
            reserve_within(lo, lo + 2 * G, 256 * MIB),
            0,
            "a reservation in the held range was not refused"
        );
        drop(range);
        assert!(
            foreign_fits_at(lo + G, G),
            "the range was not released when dropped"
        );
    }

    #[test]
    fn a_request_takes_the_lowest_place_and_the_rest_stays_held() {
        let (mut range, lo) = test_range(2 * G, 80 * G);
        let anywhere = Where::Anywhere {
            lowest: 0,
            highest: usize::MAX,
            top_down: false,
        };
        let at = range.take(64 * MIB, 0, anywhere, |from, to| {
            reserve_within(from, to, 64 * MIB)
        });
        assert_eq!(
            at,
            Ok(lo),
            "the request was not placed at the lowest place held"
        );
        assert_eq!(
            range.held(),
            2 * G - 64 * MIB,
            "what the request left of its piece is not held again"
        );
        assert!(
            !foreign_fits_at(lo + 64 * MIB, GRANULE),
            "the rest of the piece was left to others"
        );
        // Too big for the range: not placed, and nothing is asked of the host.
        assert_eq!(
            range.take(3 * G, 0, anywhere, |_, _| unreachable!()),
            Err(Miss::Full)
        );
        release(lo);
        range.give_back(lo);
        assert_eq!(
            range.held(),
            2 * G,
            "what the title freed is not held again"
        );
        assert!(
            !foreign_fits_at(lo, GRANULE),
            "what the title freed was left to others"
        );
    }

    #[test]
    fn a_request_at_a_held_address_is_made_there() {
        let (mut range, lo) = test_range(G, 96 * G);
        let at = lo + 256 * MIB;
        let placed = range.take(MIB, 0, Where::At(at), |_, _| {
            // SAFETY: a fresh reservation at the address asked for.
            unsafe { VirtualAlloc(at as *const c_void, MIB, MEM_RESERVE, PAGE_NOACCESS) as usize }
        });
        assert_eq!(placed, Ok(at));
        assert_eq!(range.held(), G - MIB);
        release(at);
    }

    #[test]
    fn a_place_taken_first_by_another_thread_is_tried_again_elsewhere() {
        let (mut range, lo) = test_range(2 * G, 112 * G);
        let anywhere = Where::Anywhere {
            lowest: 0,
            highest: usize::MAX,
            top_down: false,
        };
        let (mut calls, mut thief) = (0, 0);
        let at = range.take(64 * MIB, 0, anywhere, |from, to| {
            calls += 1;
            if calls == 1 {
                // Another thread reserves the whole released place before the request is made.
                thief = reserve_within(from, to, to - from);
            }
            reserve_within(from, to, 64 * MIB)
        });
        assert_ne!(thief, 0);
        assert_eq!(calls, 2, "the request was not made again in another place");
        let at = at.expect("placed in another place");
        assert!(at != thief && (lo..lo + 2 * G).contains(&at), "{at:#x}");
        release(thief);
        release(at);
    }

    #[test]
    fn a_request_refused_in_a_free_place_is_not_made_elsewhere() {
        let (mut range, _) = test_range(2 * G, 72 * G);
        let anywhere = Where::Anywhere {
            lowest: 0,
            highest: usize::MAX,
            top_down: false,
        };
        let mut calls = 0;
        // As a commit past the system's limit: refused in a free place.
        let placed = range.take(64 * MIB, 0, anywhere, |_, _| {
            calls += 1;
            0
        });
        assert_eq!(placed, Err(Miss::Refused));
        assert_eq!(
            calls, 1,
            "a request refused for itself was tried in other places"
        );
        assert_eq!(range.held(), 2 * G, "the place was not held again");
    }

    /// The caller says a refusal at the title's own address with its error: what the range does
    /// between the refusal and the answer must not change it.
    #[test]
    fn a_refusal_at_an_address_keeps_its_error() {
        let (mut range, lo) = test_range(G, 76 * G);
        let at = lo + 256 * MIB;
        let mut squatter = 0;
        let placed = range.take(MIB, 0, Where::At(at), |from, to| {
            // Another thread takes a place beside the request meanwhile, and the request is
            // refused for itself (ERROR_COMMITMENT_LIMIT).
            squatter = reserve_within(to, to + GRANULE, GRANULE);
            assert_eq!((from, squatter), (at, to));
            // SAFETY: plain thread state.
            unsafe { SetLastError(1455) };
            0
        });
        assert_eq!(placed, Err(Miss::Refused));
        // SAFETY: plain thread state.
        let error = unsafe { GetLastError() };
        assert_eq!(error, 1455, "the request's own error was lost");
        release(squatter);
    }

    #[test]
    fn the_32_bit_window_is_the_console_s_2_to_4_gib() {
        assert_eq!(LOW_WINDOW, (2 << 30, 4 << 30));
        // It ends where the title's range starts, and its pieces end on multiples of `STEP`.
        assert_eq!(LOW_WINDOW.1, LOW);
        assert_eq!(LOW_WINDOW.0 % STEP, 0);
    }

    #[test]
    fn an_address_below_4_gib_is_held_in_the_window_and_above_in_the_range() {
        assert!(std::ptr::eq(kept_at(0), low_kept()));
        assert!(std::ptr::eq(kept_at(LOW_WINDOW.0 + 1), low_kept()));
        assert!(std::ptr::eq(kept_at(LOW - 1), low_kept()));
        assert!(std::ptr::eq(kept_at(LOW), kept()));
        assert!(std::ptr::eq(kept_at(1 << 40), kept()));
    }

    /// A window something took part of before it was held: what is free is held, and the rest is
    /// left alone (the shortfall `keep_low_window` says in a line).
    #[test]
    fn a_window_partly_taken_holds_what_is_free() {
        let at = reserve_within(120 * G, 136 * G, 4 * MIB);
        assert_ne!(at, 0);
        release(at);
        // SAFETY: a fresh reservation at a free place of the test's own.
        let squatter =
            unsafe { VirtualAlloc((at + 2 * MIB) as *const c_void, MIB, MEM_RESERVE, PAGE_NOACCESS) };
        assert_eq!(squatter as usize, at + 2 * MIB, "another thread took the place");
        let range = Range::reserve(at, at + 4 * MIB);
        assert_eq!(range.held(), 3 * MIB);
        assert!(!foreign_fits_at(at, GRANULE), "the free part before it was not held");
        assert!(!foreign_fits_at(at + 3 * MIB, GRANULE), "the free part after it was not held");
        drop(range);
        release(squatter as usize);
    }

    #[test]
    fn the_switch_is_on_unless_0() {
        assert!(wanted(None));
        assert!(wanted(Some("1".as_ref())));
        assert!(
            !wanted(Some("0".as_ref())),
            "LEONIDA_TITLE_RANGE=0 must leave the range free"
        );
    }
}

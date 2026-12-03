//! Memory nobody touches leaves the working set, a little at a time
//! (`LEONIDA_ROLL_TRIM=<seconds>`: one turn through the process's memory in
//! that time; off by default).
//!
//! Windows takes pages nobody touches only when memory is short, and then at
//! once. Here each turn lets go of steps of memory that were not in use at the
//! turn before; what is let go and wanted again comes back with a soft fault (it
//! still lies on the standby or the modified list), or from the page file
//! or the mapped file when it was written out meanwhile. The commit stays
//! as it is: only the working set, and so the memory other programs and the
//! file cache can have, changes.
//!
//! A step is at most [`STEP`] bytes of committed memory, cut at multiples of
//! it, so that it is the same step at the next turn however the protection of
//! its pages changes. The thread sleeps between bundles of steps, and after some
//! queries of where the memory lies. A step that was let go at the turn before
//! and of which at least half of the pages looked at (one in 64 KiB, another
//! one each turn) is there again is in use, and left alone for [`REST`] turns;
//! one of which less is there goes again as a whole. One of which nothing is
//! there costs no call.
//!
//! Off where the pipeline library's file is closed after mapping
//! (`LEONIDA_LIBRARY_HANDLE=0`): pages of it that left the working set read as
//! zeros then ([`crate::pipeline`]). It is part of the host's sweep, so with
//! `LEONIDA_SWEEP=0` it does not run.

use std::collections::HashMap;
use std::sync::OnceLock;

use windows_sys::Win32::Foundation::{ERROR_NOT_LOCKED, GetLastError};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_IMAGE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, PAGE_WRITECOMBINE,
    VirtualLock, VirtualQuery, VirtualUnlock,
};
use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
};

/// Bytes of one step.
const STEP: usize = 4 << 20;
/// Turns a step in use is left alone.
const REST: u8 = 4;
/// Pages looked at of a step, and how many bytes apart.
const APART: usize = 64 << 10;
const PAGE: usize = 4096;
/// Queries of where the memory lies between two sleeps.
const QUERIES: usize = 256;

/// A step as it was left at the turn before.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Left {
    /// Nothing was there.
    Empty,
    /// It was let go.
    Went,
    /// In use: left alone this many turns more, the last of which lets it go.
    Rests(u8),
}

/// The seconds of a turn; `None`: off.
fn turn(value: Option<&str>) -> Option<u64> {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&s| s > 0)
}

/// How long to sleep after a step so that a turn of `steps` takes `seconds`.
fn pause_us(seconds: u64, steps: u64) -> u64 {
    seconds.saturating_mul(1_000_000) / steps.max(1)
}

/// The committed parts of the process's memory that are taken: where and how long. Parts that touch and lie in one
/// allocation are one, whatever their protection. Locks nothing, but the system's lock on the address space is held
/// in each query: a sleep after some of them.
fn parts(sleep: bool) -> Vec<(usize, usize)> {
    let mut found: Vec<(usize, usize, usize)> = Vec::new();
    let mut at = 0usize;
    for asked in 1.. {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let (base, len, owner) = (
            m.BaseAddress as usize,
            m.RegionSize,
            m.AllocationBase as usize,
        );
        // (Mapped images stay: there is little of them. So does what is write-combined, which the card reads.)
        if m.State == MEM_COMMIT
            && m.Type != MEM_IMAGE
            && m.Protect & (PAGE_GUARD | PAGE_NOACCESS | PAGE_WRITECOMBINE) == 0
        {
            match found.last_mut() {
                Some((last, long, theirs)) if *last + *long == base && *theirs == owner => {
                    *long += len
                }
                _ => found.push((base, len, owner)),
            }
        }
        let next = base.saturating_add(len);
        if next <= at {
            break;
        }
        at = next;
        if sleep && asked % QUERIES == 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    found
        .into_iter()
        .map(|(base, len, _)| (base, len))
        .collect()
}

/// The steps of a part: cut at multiples of [`STEP`].
fn steps(part: (usize, usize)) -> impl Iterator<Item = (usize, usize)> {
    let (base, end) = (part.0, part.0 + part.1);
    let mut at = base;
    std::iter::from_fn(move || {
        (at < end).then(|| {
            let from = at;
            at = (from / STEP + 1).saturating_mul(STEP).min(end);
            (from, at - from)
        })
    })
}

/// Pages of `[at, at + len)` looked at, how many of them are in the working set, and whether one of them is locked
/// there (the driver's, an overlay's: whoever locked it counts on it). Another page of each
/// [`APART`] bytes at each `turn`: a page the process reads to find out whether it can is not always the one.
fn there(at: usize, len: usize, turn: u64) -> Option<(usize, usize, bool)> {
    let page = (turn as usize % (APART / PAGE)) * PAGE;
    let n = len.div_ceil(APART).min(STEP / APART);
    let mut asked: [[usize; 2]; STEP / APART] =
        std::array::from_fn(|i| [at + (i * APART + page).min(len.saturating_sub(1)), 0]);
    // SAFETY: our own process; entries of two words each, as the call fills them in; any address is taken.
    let done = unsafe {
        K32QueryWorkingSetEx(
            GetCurrentProcess(),
            asked.as_mut_ptr().cast(),
            (n * 16) as u32,
        )
    };
    // (Of the second word: bit 0 says it is there, bit 22 that it is locked.)
    let inside = |a: &&[usize; 2]| a[1] & 1 != 0;
    (done != 0).then(|| {
        let asked = &asked[..n];
        (
            n,
            asked.iter().filter(inside).count(),
            asked.iter().filter(inside).any(|a| a[1] >> 22 & 1 != 0),
        )
    })
}

/// What becomes of a step of which `there` of the `looked` pages are in the working set, given how it was left (`None`:
/// new): whether it goes now, and how it is left.
fn judge(left: Option<Left>, looked: usize, there: usize) -> (bool, Left) {
    match left {
        // (The last turn of its rest lets it go: at the next one it shows whether it is still in use.)
        Some(Left::Rests(n @ 2..)) => (false, Left::Rests(n - 1)),
        Some(Left::Went) if there * 2 >= looked => (false, Left::Rests(REST)),
        _ if there > 0 => (true, Left::Went),
        _ => (false, Left::Empty),
    }
}

/// [`judge`] of what [`there`] tells. A step of which nothing is told, or that has a locked page, is left alone and as
/// it was: what is known of it counts again once that is over.
fn decide(before: Option<Left>, seen: Option<(usize, usize, bool)>) -> (bool, Left) {
    match seen {
        Some((looked, inside, false)) => judge(before, looked, inside),
        Some((_, _, true)) | None => (false, before.unwrap_or(Left::Empty)),
    }
}

/// How a step that was to be let go is left once `VirtualUnlock` returned (`left`: as judged): what was not let go
/// is judged anew at the next turn (`None`), not as a step that came back; what was locked rests.
fn after(unlocked: bool, error: u32, left: Option<Left>) -> Option<Left> {
    match (unlocked, error) {
        (true, _) => Some(Left::Rests(REST)),
        (false, ERROR_NOT_LOCKED) => left,
        (false, _) => None,
    }
}

/// How long to sleep after a bundle, and when the next is due: late, a least pause and no catching up.
fn next_due(
    due: std::time::Instant,
    now: std::time::Instant,
    bundle: std::time::Duration,
) -> (std::time::Duration, std::time::Instant) {
    const LEAST: std::time::Duration = std::time::Duration::from_millis(1);
    let due = due + bundle;
    if due < now + LEAST {
        (LEAST, now + LEAST)
    } else {
        (due - now, due)
    }
}

fn one_turn(seconds: u64, turn: u64, steps_before: &mut HashMap<usize, Left>) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    let mut states = HashMap::with_capacity(steps_before.len());
    let (mut went, mut failed, mut locked) = (0u64, 0u64, 0u64);
    let parts = parts(true);
    let count: u64 = parts.iter().map(|&part| steps(part).count() as u64).sum();
    let pause = std::time::Duration::from_micros(pause_us(seconds, count));
    // Windows' timer sleeps a millisecond at least, 16 at worst: steps in bundles of about 20 ms.
    let bundle = (20_000 / pause_us(seconds, count).max(1)).max(1);
    let began = std::time::Instant::now();
    let mut due = began;
    let (mut done, mut bytes, mut spent) = (0u64, 0u64, 0u64);
    for (at, len) in parts.into_iter().flat_map(steps) {
        let asked = std::time::Instant::now();
        let before = steps_before.get(&at).copied();
        let seen = there(at, len, turn);
        locked += u64::from(seen.is_some_and(|(_, _, locked)| locked));
        let (go, left) = decide(before, seen);
        let mut left = Some(left);
        if go {
            // SAFETY: unlocking pages that are not locked fails, as expected, and takes them out of the working set;
            // memory that went meanwhile is an error code.
            let unlocked = unsafe { VirtualUnlock(at as *const _, len) } != 0;
            // SAFETY: the calling thread's own last error.
            let error = if unlocked {
                0
            } else {
                unsafe { GetLastError() }
            };
            left = after(unlocked, error, left);
            if !unlocked && error == ERROR_NOT_LOCKED {
                went += 1;
            } else {
                failed += 1;
                if unlocked {
                    // Locked all through, and none of the pages looked at said so: as it was again.
                    // SAFETY: memory of ours; what is locked already is locked again.
                    unsafe { VirtualLock(at as *const _, len) };
                    WARNED.call_once(|| {
                        tracing::warn!("rolling trim: memory at {at:#x} was locked, and is again")
                    });
                }
            }
        }
        // (A step with no state is new at the next turn.)
        if let Some(left) = left {
            states.insert(at, left);
        }
        spent += asked.elapsed().as_micros() as u64;
        bytes += len as u64;
        done += 1;
        if done.is_multiple_of(bundle) {
            let (sleep, next) = next_due(due, std::time::Instant::now(), pause * bundle as u32);
            due = next;
            std::thread::sleep(sleep);
        }
    }
    let resting = states
        .values()
        .filter(|left| matches!(left, Left::Rests(_)))
        .count();
    *steps_before = states;
    tracing::info!(
        "rolling trim (LEONIDA_ROLL_TRIM): {} MB committed gone through in {:.0} s, {:.0} ms of it in the calls; of {count} steps \
         {went} let go ({failed} failed, {locked} locked), {resting} in use and left alone",
        bytes >> 20,
        began.elapsed().as_secs_f64(),
        spent as f64 / 1000.0
    );
}

/// Starts it, once, if it is on. Called by the host's sweep.
pub(crate) fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let value = std::env::var("LEONIDA_ROLL_TRIM").ok();
        let Some(seconds) = turn(value.as_deref()) else {
            if value.as_deref().is_some_and(|v| v.trim() != "0") {
                tracing::warn!(value, "LEONIDA_ROLL_TRIM is not a number of seconds: off");
            }
            return;
        };
        if std::env::var_os("LEONIDA_LIBRARY_HANDLE").is_some_and(|v| v == "0") {
            tracing::warn!("LEONIDA_ROLL_TRIM: off, the pipeline library's file is closed (LEONIDA_LIBRARY_HANDLE=0)");
            return;
        }
        let work = move || {
            // Below the game's threads (a lock it holds can still be waited for).
            // SAFETY: this thread's own handle.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            let mut steps = HashMap::new();
            let mut number = 0u64;
            loop {
                let began = std::time::Instant::now();
                one_turn(seconds, number, &mut steps);
                number += 1;
                // (A turn that had few steps took less than its time.)
                std::thread::sleep(std::time::Duration::from_secs(seconds).saturating_sub(began.elapsed()));
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        };
        if let Err(error) = std::thread::Builder::new().name("leonida-roll-trim".into()).spawn(work) {
            tracing::warn!(%error, "LEONIDA_ROLL_TRIM: no thread, off");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_unless_a_turn_is_given() {
        assert_eq!(turn(None), None);
        assert_eq!(turn(Some("0")), None);
        assert_eq!(turn(Some("on")), None);
        assert_eq!(turn(Some(" 120 ")), Some(120));
    }

    #[test]
    fn what_is_in_use_is_left_alone() {
        use Left::{Empty, Rests, Went};
        assert_eq!(
            judge(None, 64, 64),
            (true, Went),
            "new: what the load read goes"
        );
        assert_eq!(judge(None, 64, 0), (false, Empty), "nothing there");
        assert_eq!(
            judge(Some(Went), 64, 31),
            (true, Went),
            "less than half came back"
        );
        assert_eq!(judge(Some(Went), 64, 32), (false, Rests(REST)), "in use");
        assert_eq!(
            judge(Some(Empty), 64, 64),
            (true, Went),
            "just loaded, never let go: says nothing about use"
        );
        assert_eq!(judge(Some(Rests(REST)), 64, 64), (false, Rests(REST - 1)));
        assert_eq!(
            judge(Some(Rests(1)), 64, 64),
            (true, Went),
            "its rest is over: it goes, and the next turn tells"
        );
        // Four turns rest in all: the one that judged it, and three more.
        let mut left = judge(Some(Went), 64, 64).1;
        let mut rested = 1;
        while let (false, next) = judge(Some(left), 64, 64) {
            (left, rested) = (next, rested + 1);
        }
        assert_eq!(rested, REST);
    }

    #[test]
    fn a_lock_seen_for_a_turn_does_not_forget_the_step() {
        let locked = Some((64, 64, true));
        for before in [
            None,
            Some(Left::Empty),
            Some(Left::Went),
            Some(Left::Rests(3)),
        ] {
            let left = before.unwrap_or(Left::Empty);
            assert_eq!(
                decide(before, locked),
                (false, left),
                "{before:?}: left alone and as it was"
            );
            assert_eq!(
                decide(before, None),
                (false, left),
                "{before:?}: nothing told"
            );
        }
        // The step rests on where it was, and one that came back is in use, not taken as new.
        assert_eq!(
            decide(Some(Left::Rests(3)), Some((64, 64, false))),
            (false, Left::Rests(2))
        );
        let after_lock = decide(Some(Left::Went), locked).1;
        assert_eq!(
            decide(Some(after_lock), Some((64, 64, false))),
            (false, Left::Rests(REST))
        );
    }

    #[test]
    fn what_was_not_let_go_is_tried_again() {
        use windows_sys::Win32::Foundation::ERROR_INVALID_ADDRESS;
        let left = judge(None, 64, 64).1;
        assert_eq!(left, Left::Went);
        assert_eq!(
            after(false, ERROR_NOT_LOCKED, Some(left)),
            Some(Left::Went),
            "let go"
        );
        let failed = after(false, ERROR_INVALID_ADDRESS, Some(left));
        assert_eq!(failed, None);
        assert_eq!(
            judge(failed, 64, 64),
            (true, Left::Went),
            "still there because it never went: tried again"
        );
        assert_eq!(
            judge(after(false, ERROR_NOT_LOCKED, Some(left)), 64, 64),
            (false, Left::Rests(REST)),
            "came back"
        );
        assert_eq!(
            after(true, 0, Some(left)),
            Some(Left::Rests(REST)),
            "locked: left alone"
        );
    }

    #[test]
    fn steps_are_cut_at_the_same_places() {
        let of = |base, len| steps((base, len)).collect::<Vec<_>>();
        assert_eq!(of(STEP, 2 * STEP), [(STEP, STEP), (2 * STEP, STEP)]);
        assert_eq!(
            of(STEP + 4096, STEP),
            [(STEP + 4096, STEP - 4096), (2 * STEP, 4096)]
        );
        assert_eq!(of(STEP + 4096, 8192), [(STEP + 4096, 8192)]);
        // A part that begins elsewhere (its front was let go of) has the same steps further on.
        assert_eq!(of(STEP + 4096, 2 * STEP)[1], of(STEP + 65536, 2 * STEP)[1]);
    }

    #[test]
    fn late_it_does_not_catch_up() {
        use std::time::{Duration, Instant};
        let (now, bundle) = (Instant::now(), Duration::from_millis(20));
        assert_eq!(next_due(now, now, bundle), (bundle, now + bundle));
        assert_eq!(
            next_due(now, now + Duration::from_millis(5), bundle),
            (Duration::from_millis(15), now + bundle)
        );
        let late = now + Duration::from_secs(30);
        let (sleep, due) = next_due(now, late, bundle);
        assert_eq!(
            (sleep, due),
            (Duration::from_millis(1), late + Duration::from_millis(1))
        );
        assert_eq!(
            next_due(due, late + sleep, bundle).0,
            bundle,
            "then the pace as before"
        );
    }

    #[test]
    fn a_part_is_one_whatever_its_protection() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect,
        };
        const LEN: usize = 16 * 4096;
        // SAFETY: an allocation of our own, freed at the end.
        unsafe {
            let at = VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            );
            assert!(!at.is_null());
            let mut was = 0;
            assert_ne!(
                VirtualProtect(
                    at.cast::<u8>().add(4096).cast(),
                    4096,
                    PAGE_READONLY,
                    &mut was
                ),
                0
            );
            let one = |there: &[(usize, usize)]| {
                there
                    .iter()
                    .filter(|&&(base, len)| {
                        base < at as usize + LEN && at as usize <= base + len - 1
                    })
                    .count()
            };
            assert_eq!(one(&parts(false)), 1, "read-only pages in the middle");
            VirtualFree(at, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn pages_there_are_seen() {
        let block: Vec<u8> = vec![1; STEP];
        let (looked, inside, locked) =
            there(block.as_ptr() as usize, block.len(), 0).expect("a query of our own memory");
        assert_eq!(looked, STEP / APART);
        assert!(inside > 0, "just written");
        assert!(!locked);
        assert_eq!(there(block.as_ptr() as usize, 1, 5).expect("the same").0, 1);
    }

    #[test]
    fn what_is_locked_is_seen_and_stays() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: an allocation of our own, freed at the end.
        unsafe {
            let at = VirtualAlloc(
                std::ptr::null(),
                4 * APART,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!at.is_null());
            for page in 0..4 * APART / PAGE {
                at.add(page * PAGE).write(1);
            }
            assert!(!there(at as usize, 4 * APART, 0).expect("our own memory").2);
            let held = at.add(2 * APART);
            assert_ne!(
                VirtualLock(held.cast(), 2 * PAGE),
                0,
                "the working set's limit allows it"
            );
            assert!(
                there(at as usize, 4 * APART, 0).expect("our own memory").2,
                "a locked page is told"
            );
            // A step with locked pages between others: the others go, the locked ones stay.
            assert_eq!(VirtualUnlock(at.cast(), 4 * APART), 0);
            assert!(
                there(held as usize, 2 * PAGE, 0).expect("our own memory").2,
                "still locked"
            );
            assert_ne!(
                VirtualUnlock(held.cast(), 2 * PAGE),
                0,
                "a lock that is there goes with one call"
            );
            VirtualFree(at.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn a_turn_takes_the_time_it_was_given() {
        assert_eq!(pause_us(100, 1000), 100_000);
        assert_eq!(pause_us(1, 0), 1_000_000);
    }

    #[test]
    fn memory_keeps_its_bytes_and_leaves_the_working_set() {
        let block: Vec<u8> = (0..1 << 20).map(|i| (i % 251) as u8).collect();
        let at = block.as_ptr() as usize;
        assert!(
            parts(false)
                .iter()
                .any(|&(base, len)| base <= at && at + block.len() <= base + len)
        );
        // SAFETY: a block of ours; its pages leave the working set and nothing else.
        unsafe { VirtualUnlock(block.as_ptr().cast(), block.len()) };
        let (_, inside, _) = there(at, block.len(), 0).expect("a query of our own memory");
        assert!(inside <= 1, "{inside} pages still there");
        assert!(block.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8));
    }

    /// The title's memory is write-watched (`crate::watch`, the xmem module): what was written and then left the
    /// working set must still be told, and what was not written must not be.
    #[test]
    fn writes_are_still_told_after_the_pages_left() {
        use windows_sys::Win32::System::Memory::{
            GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, ResetWriteWatch,
            VirtualAlloc, VirtualFree,
        };
        const PAGES: usize = 64;
        // SAFETY: an allocation of our own, write-watched, freed at the end.
        unsafe {
            let at = VirtualAlloc(
                std::ptr::null(),
                PAGES * 4096,
                MEM_RESERVE | MEM_COMMIT | 0x20_0000,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!at.is_null());
            let written = |reset: u32| {
                let mut pages = [std::ptr::null_mut(); PAGES];
                let (mut count, mut grain) = (PAGES, 0u32);
                assert_eq!(
                    GetWriteWatch(
                        reset,
                        at.cast(),
                        PAGES * 4096,
                        pages.as_mut_ptr(),
                        &mut count,
                        &mut grain
                    ),
                    0
                );
                pages[..count]
                    .iter()
                    .map(|p| (*p as usize - at as usize) / 4096)
                    .collect::<Vec<_>>()
            };
            for page in 0..PAGES {
                at.add(page * 4096).write(1);
            }
            assert_eq!(ResetWriteWatch(at.cast(), PAGES * 4096), 0);
            // Written, let go, then asked; and let go without a write.
            at.add(5 * 4096).write(2);
            at.add(40 * 4096).write(3);
            VirtualUnlock(at.cast(), PAGES * 4096);
            assert_eq!(written(0), [5, 40], "written before they left");
            assert_eq!(written(1), [5, 40], "told again, and reset");
            VirtualUnlock(at.cast(), PAGES * 4096);
            assert_eq!(written(0), [] as [usize; 0], "nothing written since");
            at.add(7 * 4096).write(4);
            assert_eq!(written(0), [7], "written after they left");
            VirtualFree(at.cast(), 0, MEM_RELEASE);
        }
    }
}

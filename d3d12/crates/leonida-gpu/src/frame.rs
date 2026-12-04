//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//! With the cap off, each event completes without waiting for a tick.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);
const CAP_UNREAD: i64 = -2;
const CAP_NONE: i64 = -1;

/// `LEONIDA_FPS_CAP` is live. Unset uses the title's interval, `0` skips pacing, and a positive rate has
/// a frame interval in microseconds. Internally, zero means the title's interval.
static CAP_US: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(CAP_UNREAD);

fn parse_cap(value: Option<&str>) -> i64 {
    match value.map(str::trim).and_then(|v| v.parse::<u32>().ok()) {
        None => 0,
        Some(0) => CAP_NONE,
        Some(n) => (1_000_000 / i64::from(n)).max(500),
    }
}

/// The interval ticks are apart: the title's, or the cap's when one is set.
fn capped(asked: Duration) -> Duration {
    let mut us = CAP_US.load(Ordering::Relaxed);
    if us == CAP_UNREAD {
        us = parse_cap(std::env::var("LEONIDA_FPS_CAP").ok().as_deref());
        CAP_US.store(us, Ordering::Relaxed);
    }
    match us {
        CAP_NONE => Duration::ZERO,
        0 => asked,
        us => Duration::from_micros(us as u64),
    }
}

/// The cap changed (the F1 menu): the clock goes on from now with the new interval.
#[allow(dead_code)]
pub(crate) fn set_cap(value: &str) {
    let mut clock = clock();
    CAP_US.store(
        parse_cap(Some(value).filter(|v| !v.is_empty())),
        Ordering::Relaxed,
    );
    if let Some(c) = clock.as_mut() {
        c.start = Instant::now();
        c.first = last_tick();
        c.interval = capped(c.asked);
        tracing::info!(asked = ?c.asked, interval = ?c.interval, "frame interval: the cap changed");
    }
}

struct Clock {
    start: Instant,
    /// What the title asked for.
    asked: Duration,
    /// What ticks are apart ([`capped`]), or zero when there's no cap.
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate. Its meaning is not measured (it may be a divisor
/// of the rate: 30 a second as a period of 2 at 60 Hz), so it is only
/// logged, once per value (`LEONIDA_FRAME_PERIOD_LOG=0` does not).
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    period: u32,
    flags: u32,
) -> HRESULT {
    log_period(length, period, flags);
    let asked = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    let mut clock = clock();
    let interval = capped(asked);
    tracing::info!(
        ?asked,
        ?interval,
        "frame interval (LEONIDA_FPS_CAP: unset the title's, 0 none, n frames a second)"
    );
    // A new interval starts from now, after the last tick handed out.
    *clock = Some(Clock {
        start: Instant::now(),
        asked,
        interval,
        first: last_tick(),
    });
    S_OK
}

/// Device method: events are scheduled at every tick. The handles the title
/// lists are set once, at the next tick of the kind (`LEONIDA_FRAME_HANDLES=0`:
/// ignored, as before); they are not kept after (a handle the title closed
/// may be another object's by then).
pub(crate) extern "system" fn schedule(
    _: This,
    kind: u32,
    _offset: u32,
    list: *const u8,
    flags: u32,
) -> HRESULT {
    if let Some(l) = read_list(list) {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                kind,
                flags,
                handles = l.handles.len(),
                "frame event schedule: the title passed a handle list"
            );
        }
        if handles_on() {
            arm_handles(kind, l.handles);
        }
    }
    S_OK
}

fn handles_on() -> bool {
    crate::toggled!("LEONIDA_FRAME_HANDLES")
}

fn log_period(length: u32, period: u32, flags: u32) {
    static LAST_LOGGED: AtomicU64 = AtomicU64::new(u64::MAX);
    if !crate::toggled!("LEONIDA_FRAME_PERIOD_LOG") {
        return;
    }
    let key = u64::from(period) << 32 | u64::from(flags & 0xffff);
    if LAST_LOGGED.swap(key, Ordering::Relaxed) != key {
        tracing::info!(
            length,
            period,
            flags,
            "frame interval: the title's period (its meaning is not measured)"
        );
    }
}

/// The most handles one wait takes (`MAXIMUM_WAIT_OBJECTS`).
const LIST_MAX: usize = 64;
/// Wait flag: all the handles (and the frame event), not one.
const ALL_OBJECTS: u32 = 1;
/// The longest an all-wait waits for the handles after the event.
const ALL_LIMIT: Duration = Duration::from_secs(10);

/// The title's list of handles in a schedule or a wait: a count (u32 at 0)
/// and the handles (a pointer at 8). The layout is the one XCL's public code
/// gives (`D3D12XBOX_SCHEDULE_FRAME_OBJECT_LIST`, noted in
/// docs/d3d12_xs_surface.md under the call shapes): not measured. Where it
/// has a third field (at 0x10, what a wait hands back) it is neither read
/// nor written, until a run shows what it is.
struct List {
    handles: Vec<usize>,
}

/// Reads title memory (a page that is not there reads as false).
fn read_title(src: *const u8, dst: &mut [u8]) -> bool {
    #[cfg(windows)]
    {
        crate::host::read_into(src, dst)
    }
    #[cfg(not(windows))]
    {
        // SAFETY: tests only, of memory of their own.
        unsafe { std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) };
        true
    }
}

fn read_list(list: *const u8) -> Option<List> {
    if list.is_null() {
        return None;
    }
    let mut head = [0u8; 16];
    if !read_title(list, &mut head) {
        return None;
    }
    let count = u32::from_le_bytes(head[..4].try_into().ok()?) as usize;
    let objects = usize::from_le_bytes(head[8..].try_into().ok()?);
    if count == 0 || count > LIST_MAX || objects == 0 {
        return None;
    }
    let mut raw = vec![0u8; count * 8];
    if !read_title(objects as *const u8, &mut raw) {
        return None;
    }
    let handles: Vec<usize> = raw
        .chunks_exact(8)
        .map(|c| usize::from_le_bytes(c.try_into().unwrap_or([0; 8])))
        .collect();
    // A null handle cannot be waited for: the list is left alone.
    if handles.contains(&0) {
        return None;
    }
    Some(List { handles })
}

/// Handles to set at a time, once.
static PENDING: Mutex<Vec<(Instant, Vec<usize>)>> = Mutex::new(Vec::new());
static PENDING_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Sets `handles` (events) at the next tick of `kind`, by the one thread of
/// ours that does it (made at the first).
fn arm_handles(kind: u32, handles: Vec<usize>) {
    static WORKER: std::sync::Once = std::sync::Once::new();
    static WORKER_MADE: AtomicBool = AtomicBool::new(false);
    let (_, until) = next_tick(kind);
    WORKER.call_once(|| {
        let made = std::thread::Builder::new()
            .name("frame-handles".into())
            .spawn(set_when_due);
        match made {
            Ok(_) => WORKER_MADE.store(true, Ordering::Relaxed),
            Err(e) => {
                tracing::warn!(%e, "frame handles: no thread to set them; they are left alone")
            }
        }
    });
    enqueue(
        WORKER_MADE.load(Ordering::Relaxed),
        Instant::now() + until,
        handles,
    );
}

/// Queues `handles` for the worker; with no worker nothing is queued (it
/// would only grow), and the handles are left alone, as before.
fn enqueue(worker: bool, at: Instant, handles: Vec<usize>) -> bool {
    if !worker {
        return false;
    }
    PENDING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((at, handles));
    PENDING_MOVED.notify_one();
    true
}

fn set_when_due() {
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let now = Instant::now();
        let mut due = Vec::new();
        pending.retain(|(at, handles)| {
            let is_due = *at <= now;
            if is_due {
                due.extend_from_slice(handles);
            }
            !is_due
        });
        if !due.is_empty() {
            drop(pending);
            set_handles(&due);
            pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            continue;
        }
        pending = match pending.iter().map(|(at, _)| *at).min() {
            Some(at) => PENDING_MOVED.wait_timeout(pending, at.saturating_duration_since(now)),
            None => PENDING_MOVED.wait_timeout(pending, Duration::from_secs(3600)),
        }
        .unwrap_or_else(|e| e.into_inner())
        .0;
    }
}

fn set_handles(handles: &[usize]) {
    for &h in handles {
        crate::fence::set_event_handle(h);
    }
}

/// Waits for one of `handles` (or all of them), up to `limit`; the index of
/// the one that ended it. Without handles to wait on (not Windows) it only sleeps.
fn wait_handles(handles: &[usize], all: bool, limit: Duration) -> Option<usize> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{INFINITE, WaitForMultipleObjects};
        let ms = u32::try_from(limit.as_millis())
            .ok()
            .filter(|&m| m != INFINITE)
            .unwrap_or(INFINITE);
        let raw: Vec<*mut std::ffi::c_void> = handles.iter().map(|&h| h as *mut _).collect();
        // SAFETY: the title's event handles, at most 64 of them.
        let r =
            unsafe { WaitForMultipleObjects(raw.len() as u32, raw.as_ptr(), i32::from(all), ms) };
        // (WAIT_OBJECT_0 is 0; WAIT_TIMEOUT is 0x102.)
        if r < raw.len() as u32 {
            return Some(r as usize);
        }
        if r != 0x102 {
            // The wait itself failed (a handle that is not waitable): it
            // took no time, so the time is slept, as without handles.
            std::thread::sleep(limit);
        }
        None
    }
    #[cfg(not(windows))]
    {
        let _ = (handles, all);
        std::thread::sleep(limit);
        None
    }
}

/// Frames begun so far (frame waits that ended).
pub(crate) fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// For tests of what is done once a frame.
#[cfg(test)]
pub(crate) fn test_advance() {
    FRAME.fetch_add(1, Ordering::Relaxed);
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last_tick() -> u64 {
    LAST.iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0)
}

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), and how long until it.
fn next_tick(kind: u32) -> (u64, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        asked: SIXTIETH,
        interval: capped(SIXTIETH),
        first: 0,
    });
    if c.interval.is_zero() {
        return (
            last(kind).fetch_add(1, Ordering::Relaxed) + 1,
            Duration::ZERO,
        );
    }
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval.as_nanos();
    let tick =
        (c.first + (elapsed / interval + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
    )
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    let origin = kind == ORIGIN;
    // The title's handles beside the frame event: one of them ends the wait
    // (it is only logged: where the title wants its index is not measured), or all of them with the event (flag 1).
    let list = read_list(list);
    if let Some(l) = &list {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                kind,
                timeout_ms,
                flags,
                handles = l.handles.len(),
                "frame event wait: the title passed a handle list"
            );
        }
    }
    let list = list.filter(|_| handles_on());
    let any = list.as_ref().filter(|_| flags & ALL_OBJECTS == 0);
    let (mut tick, mut wait) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (run 58: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    // `LEONIDA_LATE_WAITS=1` sleeps to the next tick, as before.
    static SLEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*SLEEP.get_or_init(|| std::env::var_os("LEONIDA_LATE_WAITS").is_some_and(|v| v == "1"))
        && limit >= wait
        && tick > last(kind).load(Ordering::Relaxed) + 1
    {
        tick -= 1;
        wait = Duration::ZERO;
    }
    let _called = crate::timeline::span("the title's frame wait");
    // (A handle already set ends the wait even when the tick is due.)
    let mut woke = None;
    let mut hr = if wait > limit {
        match any {
            Some(l) => woke = wait_handles(&l.handles, false, limit),
            None => std::thread::sleep(limit),
        }
        if woke.is_some() { S_OK } else { TIMEOUT }
    } else {
        match any {
            Some(l) => woke = wait_handles(&l.handles, false, wait),
            None if !wait.is_zero() => std::thread::sleep(wait),
            None => {}
        }
        if woke.is_none() {
            last(kind).fetch_max(tick, Ordering::Relaxed);
        }
        S_OK
    };
    if let Some(i) = woke {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                kind,
                index = i,
                "frame event wait: a listed handle ended it"
            );
        }
        return S_OK;
    }
    if hr == S_OK
        && let Some(l) = list.as_ref().filter(|_| flags & ALL_OBJECTS != 0)
    {
        // The handles of an all-wait are waited for in what is left of the
        // time, at most [`ALL_LIMIT`] when that is infinite (or nearly).
        let left = limit.saturating_sub(wait).min(ALL_LIMIT);
        if wait_handles(&l.handles, true, left).is_none() {
            hr = TIMEOUT;
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Leonida: with frame generation, where the title begins a frame Reflex's frame may begin
        // (its sleep and simulation start with `LEONIDA_FG_MARKERS=1`).
        #[cfg(windows)]
        crate::fg::frame_begins();
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::debug!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_end_on_ticks_and_count_frames() {
        let null = std::ptr::null();
        set_cap("");
        assert_eq!(set_interval(null, null, 2_000, 1, 0), S_OK);
        let mut first = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut first), S_OK);
        let before = Instant::now();
        let mut second = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut second), S_OK);
        assert!(second > first);
        // At the tick, not at the time-out (a busy PC may wake it late).
        assert!(before.elapsed() <= Duration::from_millis(500));
        assert_eq!(wait(null, 0, 0, std::ptr::null(), 0, &mut second), TIMEOUT);
        // Tokens count frames, a frame started early on a time-out too.
        let mut early = 0;
        let flags = TOKEN_ON_TIMEOUT;
        assert_eq!(
            wait(null, 0, 0, std::ptr::null(), flags, &mut early),
            TIMEOUT
        );
        let mut next = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut next), S_OK);
        assert!(early == second + 1 && next == early + 1);
        assert!(LAST[0].load(Ordering::Relaxed) >= 2);

        // The title's loop (the clock is global, so in the same test): an
        // origin poll that times out (and starts the frame), then a
        // blocking flip wait. Each flip takes its own tick.
        const FLIP: u32 = 2;
        // (The ticks are far apart, and it may take a few tries: a busy PC
        // wakes a wait tens of milliseconds late at times.)
        assert_eq!(set_interval(null, null, 60_000, 3, 0), S_OK);
        let mut token = 0;
        let mut four = || -> Vec<u64> {
            (0..4)
                .map(|_| {
                    let _ = wait(null, 0, 0, std::ptr::null(), TOKEN_ON_TIMEOUT, &mut token);
                    assert_eq!(
                        wait(null, FLIP, u32::MAX, std::ptr::null(), 0, &mut token),
                        S_OK
                    );
                    LAST[2].load(Ordering::Relaxed)
                })
                .collect()
        };
        let mut flips = four();
        for _ in 0..10 {
            if flips.windows(2).all(|w| w[1] == w[0] + 1) {
                break;
            }
            flips = four();
        }
        assert!(flips.windows(2).all(|w| w[1] == w[0] + 1), "{flips:?}");
        // Even when a flip wait begins on the tick another just ended on.
        let (tick, _) = next_tick(FLIP);
        assert!(tick > flips[3]);

        // None makes the event immediately available even for a poll. Each origin wait still gives a new token.
        set_cap("0");
        let list = std::ptr::null();
        assert_eq!(wait(null, ORIGIN, 0, list, 0, &mut token), S_OK);
        let first_uncapped = token;
        assert_eq!(wait(null, FLIP, 0, list, 0, &mut token), S_OK);
        assert_eq!(token, first_uncapped);
        assert_eq!(wait(null, ORIGIN, 0, list, 0, &mut token), S_OK);
        assert_eq!(token, first_uncapped + 1);

        // Changing back to the title's cap resumes waits from the most recent event.
        set_cap("");
        assert_eq!(wait(null, FLIP, 0, list, 0, &mut token), TIMEOUT);
        assert!(next_tick(FLIP).0 > flips[3]);
    }

    /// A title's block: count, handles, and the field after them (not read).
    fn block_of(handles: &[usize]) -> Vec<u64> {
        vec![handles.len() as u64, handles.as_ptr() as u64, 0]
    }

    #[test]
    fn nothing_is_queued_without_a_worker() {
        // A handle value of its own, found in no other test.
        let mine = 0x7f7f_0001usize;
        assert!(!enqueue(false, Instant::now(), vec![mine]));
        let has = |h: usize| PENDING.lock().unwrap().iter().any(|(_, v)| v.contains(&h));
        assert!(!has(mine));
    }

    #[test]
    fn an_empty_list_is_left_alone() {
        assert!(read_list(std::ptr::null()).is_none());
        let none: [usize; 0] = [];
        let block = block_of(&none);
        assert!(read_list(block.as_ptr().cast()).is_none());
        // A null handle in it cannot be waited for either.
        let with_null = [0usize, 5];
        let block = block_of(&with_null);
        assert!(read_list(block.as_ptr().cast()).is_none());
        let some = [4usize, 8];
        let block = block_of(&some);
        let l = read_list(block.as_ptr().cast()).unwrap();
        assert_eq!(l.handles, [4, 8]);
    }

    #[cfg(windows)]
    mod handles {
        use super::*;
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{
            CreateEventW, ResetEvent, SetEvent, WaitForSingleObject,
        };

        fn event() -> usize {
            // SAFETY: a manual-reset event.
            let e = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
            assert!(!e.is_null());
            e as usize
        }
        fn is_set(e: usize) -> bool {
            // SAFETY: ours.
            unsafe { WaitForSingleObject(e as *mut _, 0) == WAIT_OBJECT_0 }
        }

        #[test]
        fn a_wait_for_one_gives_the_index_and_ends_the_wait() {
            let (a, b) = (event(), event());
            let handles = [a, b];
            assert_eq!(
                wait_handles(&handles, false, Duration::from_millis(20)),
                None
            );
            // SAFETY: ours.
            unsafe { SetEvent(b as *mut _) };
            assert_eq!(
                wait_handles(&handles, false, Duration::from_millis(20)),
                Some(1)
            );
            // All: not while one is down.
            assert_eq!(
                wait_handles(&handles, true, Duration::from_millis(20)),
                None
            );
            // SAFETY: ours.
            unsafe { SetEvent(a as *mut _) };
            assert!(wait_handles(&handles, true, Duration::from_millis(20)).is_some());
            // SAFETY: ours.
            unsafe { ResetEvent(a as *mut _) };
            // Through the title's wait: the set handle ends it, whatever the clock does.
            let block = block_of(&handles);
            let mut token = 0;
            let hr = wait(
                std::ptr::null(),
                1,
                u32::MAX,
                block.as_ptr().cast(),
                0,
                &mut token,
            );
            assert_eq!(hr, S_OK);
            // SAFETY: ours.
            unsafe {
                CloseHandle(a as *mut _);
                CloseHandle(b as *mut _);
            }
        }

        #[test]
        fn a_failed_wait_still_takes_the_time() {
            // Not a handle at all: the wait fails at once.
            let began = Instant::now();
            assert_eq!(
                wait_handles(&[0x1235], false, Duration::from_millis(60)),
                None
            );
            assert!(began.elapsed() >= Duration::from_millis(50));
        }

        #[test]
        fn a_wait_for_all_waits_for_the_handles() {
            let a = event();
            let handles = [a];
            let block = block_of(&handles);
            let mut token = 0;
            // Not set: the wait times out (the event alone would not).
            let hr = wait(
                std::ptr::null(),
                1,
                150,
                block.as_ptr().cast(),
                ALL_OBJECTS,
                &mut token,
            );
            assert_eq!(hr, TIMEOUT);
            let setter = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(60));
                // SAFETY: ours, still open.
                unsafe { SetEvent(a as *mut _) };
            });
            let hr = wait(
                std::ptr::null(),
                1,
                5_000,
                block.as_ptr().cast(),
                ALL_OBJECTS,
                &mut token,
            );
            setter.join().unwrap();
            assert_eq!(hr, S_OK);
            // SAFETY: ours.
            unsafe { CloseHandle(a as *mut _) };
        }

        #[test]
        fn a_schedule_sets_the_listed_handles() {
            let a = event();
            let handles = [a];
            let block = block_of(&handles);
            assert!(!is_set(a));
            assert_eq!(
                schedule(std::ptr::null(), 2, 0, block.as_ptr().cast(), 0),
                S_OK
            );
            // SAFETY: ours.
            let r = unsafe { WaitForSingleObject(a as *mut _, 5_000) };
            assert_eq!(r, WAIT_OBJECT_0, "the handle was not set at the tick");
            // Once: it is not set again at later ticks.
            // SAFETY: ours.
            unsafe { ResetEvent(a as *mut _) };
            std::thread::sleep(Duration::from_millis(80));
            assert!(!is_set(a), "the handle was kept and set again");
            assert!(
                PENDING.lock().unwrap().iter().all(|(_, h)| !h.contains(&a)),
                "the handle was kept"
            );
            // SAFETY: ours.
            unsafe { CloseHandle(a as *mut _) };
        }
    }
}

//! Instructions the console's CPU (Zen 2) has and an Intel PC's lacks, emulated: the title's
//! code raises STATUS_ILLEGAL_INSTRUCTION on them (the title zeroes memory with a `clzero` loop at
//! its first frames), and the vectored handler steps over them here.
//!
//! Ported from XCL (github.com/ivall/xcl, GPL-2.0-only): `insn.rs` (decoder, as
//! `console_insn_decode.rs`, unchanged) and `eh.rs` `emulate_console_only`.

#[path = "console_insn_decode.rs"]
mod decode;

use decode::ConsoleOnly;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;

const CONTINUE_EXECUTION: i32 = -1;

/// Whether what Windows said about memory is remembered per thread (the regions it found
/// writable, the code bytes it found readable) and not asked again at every emulated
/// instruction. A query walks the pages of the region it answers for: asked from outside, it
/// took 2-9 ms in the title's heaps of 0.6-2.2 GB and 89 ms in its 6.2 GB page pool (run 30),
/// and the title zeroes blocks of them with `clzero` loops all through a frame: six of its
/// threads spent 25-78 % of their time inside that query (runs 29 and 30), about 27 s of
/// processor time in Windows per 9 s frame. On by default; `LEONIDA_CLZERO_ASK=1` asks every
/// time, as before.
fn remembers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_CLZERO_ASK").is_none_or(|v| v != "1"))
}

/// Answers a remembered region gives before Windows is asked about it again: one freed or
/// protected meanwhile is forgotten then.
const ANSWERS: u32 = 4096;

thread_local! {
    /// The regions Windows last said are committed and writable (start, end), newest first,
    /// and the answers they gave since they were emptied.
    static WRITABLE: Cell<([(usize, usize); 4], u32)> = const { Cell::new(([(0, 0); 4], 0)) };
    /// Faulting addresses and the code bytes found readable there, newest first.
    static CODE: Cell<[(usize, usize); 8]> = const { Cell::new([(0, 0); 8]) };
}

/// Instructions emulated, the times Windows was asked about memory for them, and the bytes
/// `clzero` loops zeroed, since the start.
static EMULATED: AtomicU64 = AtomicU64::new(0);
static ASKED: AtomicU64 = AtomicU64::new(0);
static ZEROED: AtomicU64 = AtomicU64::new(0);

/// Whether `monitorx` and `mwaitx` are replaced in the title's code the first time they fault
/// (`monitorx` by a 3-byte no-op, `mwaitx` by `pause` and a no-op), so that they never fault
/// again. Emulated, each pass of such a wait loop is two trips into Windows and back, through
/// every vectored handler, and no lighter a wait for it: the emulation does no more than
/// `pause` either, and the loop looks at its value again after it. On by default;
/// `LEONIDA_PATCH_WAITS=0` emulates each time, as before.
fn patches_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_PATCH_WAITS").is_none_or(|v| v != "0"))
}

/// `LEONIDA_MWAITX_WAIT=1`: an emulated `mwaitx` sleeps on the address `monitorx` armed, 1 ms at most, instead of
/// spinning (`=2`: in steps, and the waits are not replaced by `pause`, see [`wait_mode`]); off by default. Whether `mwaitx` really waits: `monitorx` notes the address (and the 4 or 8 bytes there)
/// and `mwaitx` sleeps on it with `WaitOnAddress` for at most [`WAIT_MAX_MS`] (less when the
/// instruction's own timer, `ecx` bit 1 and `ebx`, is shorter: then the thread only yields),
/// and returns at once if the value changed since `monitorx`, so a wake-up is not missed. A
/// plain store does not wake a `WaitOnAddress` sleeper (the title does not call the wake
/// function), so a wait ends at its timeout unless the value was already different: the loop
/// that wraps `mwaitx` costs at most ~1 000 passes a second instead of ~214 000 (run of
/// 04/12, RTX 3090: one core, 17.8 ms of processor per frame, in the emulation of a wait loop
/// whose instructions are never replaced, see [`patch`]). Only the instructions that stay
/// emulated wait: those that were replaced (3 bytes, no prefix, inside 16 aligned bytes) keep
/// their `nop` and `pause`. Off by default: a title that expected the wake-up of a store the
/// emulation cannot see waits up to a timer tick (~1 ms) more than a spin did. A `monitorx`
/// that was replaced arms nothing, so a `mwaitx` that was not replaced then only spins.
fn waits_wait() -> bool {
    #[cfg(test)]
    if FORCED.with(Cell::get) {
        return true;
    }
    wait_mode() >= 1
}

/// `LEONIDA_MWAITX_WAIT=2`: as `1`, and the waits are not replaced by a `pause` either: each
/// `monitorx` and `mwaitx` stays emulated, and `mwaitx` waits in steps ([`adaptive_wait`]): a
/// burst of `pause` of [`BURST_US`] microseconds that sees a store at once, a few yields, then
/// sleeps on the address. A replaced `mwaitx` is 3 bytes (`pause` and a no-op), too few for a
/// jump or a call to code of ours and the neighbouring instructions are not ours to move, so
/// the way to reach this code is to leave the instruction as it is and take its fault; that
/// costs two trips into Windows a pass. A pass that finds its value unchanged waits (a sleep
/// of up to a millisecond once the thread has been through [`YIELDS_BEFORE_SLEEP`] of them
/// on that address), so a loop that really waits makes about a thousand passes a second
/// instead of the ~214 000 of the spin. A pass that finds the value already changed returns
/// at once and is as cheap as the fault: a contended counter that changes between the
/// `monitorx` and the `mwaitx` can still make many passes a second, as many as the
/// title's loop makes; the counters in the report (`changed at once`, `saw the store in the
/// burst or a yield`, `slept`) show which of the two a run is. Off by default (`0`, or
/// unset: replaced, as before).
fn wait_mode() -> u8 {
    #[cfg(test)]
    {
        let forced = FORCED_MODE.with(Cell::get);
        if forced != 0 {
            return forced;
        }
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LEONIDA_MWAITX_WAIT").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// How long [`adaptive_wait`] spins on `pause` first, in microseconds: about what the host's own
/// wake-up of a sleeper costs between two cores, so a store that comes sooner is seen without a
/// sleep and a later one is not spun for.
const BURST_US: u64 = 15;

/// Passes of one thread that ended unchanged, one after the other: the first few only yield,
/// the later ones sleep. Plain data, no destructor.
const YIELDS_BEFORE_SLEEP: u32 = 3;

/// A thread that waits again on the address it waited on, within this many milliseconds of
/// the end of that wait, is still in the same loop of the title (the loop that exited would
/// have gone elsewhere): it keeps its place among the passes, a change of the value does not
/// send it back to yielding.
const SAME_LOOP_MS: u128 = 10;

/// The longest one `mwaitx` sleeps, in milliseconds. The loader asks Windows for 1 ms timers
/// (`timeBeginPeriod(1)`), so a sleep of N ms ends after N to N+1 ms.
const WAIT_MAX_MS: u32 = 1;

/// Highest clock rate assumed when `ebx` of a timed `mwaitx` is turned into time: the sleep
/// asked for is never rounded up past what `ebx` says at that rate (a tick of the Windows
/// timer, ~1 ms, may still be added at the end).
const MAX_CYCLES_PER_MS: u64 = 5_000_000;

#[cfg(test)]
thread_local! {
    /// A test turns the wait on for its own thread.
    static FORCED: Cell<bool> = const { Cell::new(false) };
    /// A test turns a wait mode on for its own thread (0: as set by the environment).
    static FORCED_MODE: Cell<u8> = const { Cell::new(0) };
    /// Sleeps of the stepped wait made by this thread: the counter of the report is shared by
    /// the tests that run at the same time.
    static SLEPT_HERE: Cell<u64> = const { Cell::new(0) };
    /// The same for the waits that ended by their timeout.
    static TIMEOUTS_HERE: Cell<u64> = const { Cell::new(0) };
}

thread_local! {
    /// The address `monitorx` armed (4-byte aligned), its value (8 bytes when it is 8-aligned,
    /// else the low 4) and the size compared; address 0 for none.
    static MONITOR: Cell<(usize, u64, usize)> = const { Cell::new((0, 0, 0)) };
    /// The region Windows last said is committed and readable (start, end), and the answers
    /// it gave since: a query walks the pages of the region it answers for.
    static READABLE: Cell<(usize, usize, u32)> = const { Cell::new((0, 0, 0)) };
    /// Waits of this thread that ended with the value unchanged, one after the other.
    static UNCHANGED: Cell<u32> = const { Cell::new(0) };
    /// The address of this thread's last stepped wait and when it ended.
    static LAST_WAIT: Cell<(usize, Option<std::time::Instant>)> = const { Cell::new((0, None)) };
}

/// `mwaitx` calls that waited, the time they spent in `WaitOnAddress` or yielding (ns), the
/// ones that ended by their timeout, and the ones that returned at once (value changed or no
/// address armed).
static WAIT_CALLS: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);
static WAIT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static WAIT_AT_ONCE: AtomicU64 = AtomicU64::new(0);
/// Stepped waits ([`adaptive_wait`]) that saw the store during the `pause` burst or a yield, and
/// the ones that had to sleep.
static WAIT_BURST_HITS: AtomicU64 = AtomicU64::new(0);
static WAIT_SLEPT: AtomicU64 = AtomicU64::new(0);
/// Stepped waits whose value had already changed when `mwaitx` looked.
static WAIT_CHANGED_AT_ONCE: AtomicU64 = AtomicU64::new(0);

/// Whether `bytes` at `va` are readable, asking Windows once for a region and remembering it
/// per thread (as [`writable_to`] does) for [`ANSWERS`] answers.
fn readable_cached(va: usize, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let Some(end) = va.checked_add(bytes) else { return false };
    let (from, to, answers) = READABLE.with(Cell::get);
    if from <= va && end <= to {
        READABLE.with(|r| r.set(if answers >= ANSWERS { (0, 0, 0) } else { (from, to, answers + 1) }));
        return true;
    }
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    if !found || m.State != MEM_COMMIT || m.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 {
        return false;
    }
    let region_end = (m.BaseAddress as usize).saturating_add(m.RegionSize);
    READABLE.with(|r| r.set((m.BaseAddress as usize, region_end, 0)));
    end <= region_end
}

/// `monitorx`: the address is `rax` (`eax` with an address-size prefix).
fn arm_monitor(ctx: &CONTEXT, a32: bool) {
    let at = (if a32 { ctx.Rax & 0xFFFF_FFFF } else { ctx.Rax } as usize) & !3;
    let size = if at & 7 == 0 { 8 } else { 4 };
    let armed = if at != 0 && readable_cached(at, size) {
        // SAFETY: `size` committed, readable bytes at an address aligned to `size`.
        let value = unsafe {
            if size == 8 { std::ptr::read_volatile(at as *const u64) } else { u64::from(std::ptr::read_volatile(at as *const u32)) }
        };
        (at, value, size)
    } else {
        (0, 0, 0)
    };
    MONITOR.with(|m| m.set(armed));
}

/// How long `mwaitx` sleeps for a timer setting: `None` yields the processor only (the
/// instruction's own timer is shorter than a millisecond), `Some(ms)` sleeps on the address.
fn wait_plan(ecx: u64, ebx: u64) -> Option<u32> {
    if ecx & 2 == 0 {
        return Some(WAIT_MAX_MS);
    }
    let ms = ((ebx & 0xFFFF_FFFF) / MAX_CYCLES_PER_MS) as u32;
    (ms > 0).then_some(ms.min(WAIT_MAX_MS))
}

/// `mwaitx`: sleeps on the armed address while it still holds what `monitorx` read.
fn wait_monitor(ctx: &CONTEXT) {
    use windows_sys::Win32::System::Threading::{SwitchToThread, WaitOnAddress};
    let (at, value, size) = MONITOR.with(|m| m.replace((0, 0, 0)));
    WAIT_CALLS.fetch_add(1, Relaxed);
    if at == 0 {
        WAIT_AT_ONCE.fetch_add(1, Relaxed);
        std::hint::spin_loop();
        return;
    }
    let start = std::time::Instant::now();
    if wait_mode() == 2 {
        adaptive_wait(at, value, size, wait_plan(ctx.Rcx, ctx.Rbx), burst_us(ctx.Rcx, ctx.Rbx));
        WAIT_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        wait_report();
        return;
    }
    match wait_plan(ctx.Rcx, ctx.Rbx) {
        Some(ms) => {
            // SAFETY: `at` was readable when armed and holds `size` bytes; `value` is a local
            // whose first `size` bytes (little-endian) are what was read.
            let woke = unsafe { WaitOnAddress(at as *const _, (&raw const value).cast(), size, ms) };
            if woke == 0 {
                WAIT_TIMEOUTS.fetch_add(1, Relaxed);
                #[cfg(test)]
                TIMEOUTS_HERE.with(|n| n.set(n.get() + 1));
            }
        }
        None => {
            // SAFETY: no preconditions.
            unsafe { SwitchToThread() };
        }
    }
    WAIT_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    wait_report();
}

/// Whether the armed word no longer holds what `monitorx` read.
fn changed(at: usize, value: u64, size: usize) -> bool {
    // SAFETY: `at` was readable when armed, with `size` bytes at an address aligned to `size`.
    let now = unsafe {
        if size == 8 { std::ptr::read_volatile(at as *const u64) } else { u64::from(std::ptr::read_volatile(at as *const u32)) }
    };
    now != value
}

/// Whether the word, after a wait of up to a millisecond, no longer holds what `monitorx` read:
/// its page may have been freed meanwhile, so Windows is asked again first, without the
/// remembered region (`monitorx` has just filled it): once for each sleep, so a thousand
/// times a second at most (an unreadable word counts as changed, and the title's own read faults where
/// it should).
fn changed_after_wait(at: usize, value: u64, size: usize) -> bool {
    !readable(at, size) || changed(at, value, size)
}

/// The microseconds of `pause` before a stepped wait yields or sleeps: [`BURST_US`], or less when
/// the instruction's own timer (`ecx` bit 1, `ebx` in cycles) is shorter, at [`MAX_CYCLES_PER_MS`]
/// the most cycles a millisecond (so never longer than the title asked for).
fn burst_us(ecx: u64, ebx: u64) -> u64 {
    if ecx & 2 == 0 {
        return BURST_US;
    }
    ((ebx & 0xFFFF_FFFF) / (MAX_CYCLES_PER_MS / 1000)).min(BURST_US)
}

/// A `mwaitx` that waits in steps, so that a loop around it stops burning a core: a burst of `pause`
/// for [`BURST_US`] (a store that comes within it ends the wait at once), then, for the first
/// [`YIELDS_BEFORE_SLEEP`] unchanged passes of the thread, a yield to a ready thread, and after
/// those a sleep on the address (`plan` is `wait_plan`: `None` when the instruction's own timer is
/// shorter than a millisecond, which only yields). A store does not wake the sleeper (nobody calls
/// the wake function), so a sleep ends at its timeout, 1 ms at most: that is the most a
/// hand-over of a lock can be late by, after the burst missed it.
fn adaptive_wait(at: usize, value: u64, size: usize, plan: Option<u32>, burst_us: u64) {
    use windows_sys::Win32::System::Threading::{SwitchToThread, WaitOnAddress};
    let burst = std::time::Duration::from_micros(burst_us);
    let start = std::time::Instant::now();
    // the same loop of the title as the last wait of this thread, or another one
    let (last_at, last_end) = LAST_WAIT.with(Cell::get);
    if last_at != at || last_end.is_none_or(|t| t.elapsed().as_millis() > SAME_LOOP_MS) {
        UNCHANGED.with(|u| u.set(0));
    }
    let done = || LAST_WAIT.with(|l| l.set((at, Some(std::time::Instant::now()))));
    let mut spins = 0u32;
    loop {
        if changed(at, value, size) {
            if spins == 0 {
                WAIT_CHANGED_AT_ONCE.fetch_add(1, Relaxed);
            } else {
                WAIT_BURST_HITS.fetch_add(1, Relaxed);
            }
            done();
            return;
        }
        if burst_us == 0 {
            break;
        }
        std::hint::spin_loop();
        spins += 1;
        // the clock is read every 16th pass: it costs more than a `pause`
        if spins.is_multiple_of(16) && start.elapsed() >= burst {
            break;
        }
    }
    let unchanged = UNCHANGED.with(Cell::get);
    let mut slept = false;
    match plan {
        Some(ms) if unchanged >= YIELDS_BEFORE_SLEEP => {
            slept = true;
            WAIT_SLEPT.fetch_add(1, Relaxed);
            #[cfg(test)]
            SLEPT_HERE.with(|n| n.set(n.get() + 1));
            // SAFETY: as in `wait_monitor`: `at` was readable when armed and `value` holds what was read.
            let woke = unsafe { WaitOnAddress(at as *const _, (&raw const value).cast(), size, ms) };
            if woke == 0 {
                WAIT_TIMEOUTS.fetch_add(1, Relaxed);
                #[cfg(test)]
                TIMEOUTS_HERE.with(|n| n.set(n.get() + 1));
            }
        }
        _ => {
            // SAFETY: no preconditions.
            unsafe { SwitchToThread() };
        }
    }
    // a yield is too short to free a page, a sleep is not
    if if slept { changed_after_wait(at, value, size) } else { changed(at, value, size) } {
        WAIT_BURST_HITS.fetch_add(1, Relaxed);
    } else {
        UNCHANGED.with(|u| u.set(unchanged.saturating_add(1)));
    }
    done();
}

/// `monitorx` / `mwaitx` at `rip`: replaced in the title's code when they can be (3 bytes, no
/// prefix, inside 16 aligned bytes: the next pass does not fault); when they cannot be and
/// `wait` is on, a real wait; otherwise a pause, as before.
fn wait_insn(ctx: &CONTEXT, what: ConsoleOnly, code: &[u8], len: usize, rip: usize, wait: bool) {
    if len == 3
        && patches_waits()
        && wait_mode() != 2
        && let Some(new) = wait_patch(what)
        // SAFETY: the title's code, where the instruction just faulted; both replacements
        // are waits that wait for nothing, as the emulation is.
        && unsafe { patch(rip, [code[0], code[1], code[2]], new) }
    {
        #[cfg(feature = "diagnostics")]
        sites::patched();
    } else if wait {
        if what == ConsoleOnly::Monitorx {
            arm_monitor(ctx, code[..len - 3].contains(&0x67));
        } else {
            wait_monitor(ctx);
        }
        return;
    }
    std::hint::spin_loop();
}

/// A line every five seconds: calls a second, time waited a second, timeouts and returns at once.
fn wait_report() {
    static LAST: std::sync::Mutex<Option<(std::time::Instant, [u64; 7])>> = std::sync::Mutex::new(None);
    let Ok(mut last) = LAST.try_lock() else { return };
    let now = [
        WAIT_CALLS.load(Relaxed),
        WAIT_NS.load(Relaxed),
        WAIT_TIMEOUTS.load(Relaxed),
        WAIT_AT_ONCE.load(Relaxed),
        WAIT_BURST_HITS.load(Relaxed),
        WAIT_SLEPT.load(Relaxed),
        WAIT_CHANGED_AT_ONCE.load(Relaxed),
    ];
    let (since, before) = last.get_or_insert_with(|| (std::time::Instant::now(), [0; 7]));
    let s = since.elapsed().as_secs_f64();
    if s < 5.0 {
        return;
    }
    let d = |i: usize| (now[i] - before[i]) as f64 / s;
    tracing::info!(
        "mwaitx waits, a second: {:.0} calls, {:.1} ms waited, {:.0} ended by timeout, {:.0} returned at once, {:.0} saw the store in the burst or a yield, {:.0} slept, {:.0} changed at once",
        d(0),
        d(1) / 1e6,
        d(2),
        d(3),
        d(4),
        d(5),
        d(6)
    );
    *last = Some((std::time::Instant::now(), now));
}

/// What replaces the 3 bytes of a wait instruction.
fn wait_patch(what: ConsoleOnly) -> Option<[u8; 3]> {
    match what {
        ConsoleOnly::Monitorx => Some([0x0f, 0x1f, 0x00]),
        ConsoleOnly::Mwaitx => Some([0xf3, 0x90, 0x90]),
        _ => None,
    }
}

/// Whether a `clzero` loop ([`ConsoleOnly::ClzeroLoop`]) is replaced the first time it faults
/// by a jump to the same loop with plain stores ([`clzero_stub`]). Run cpu-5 (the dorm): 25,000
/// exceptions a second, 2,100 a frame, at five such loops of one function of the title, for
/// some kilobytes each; ten times what the wait instructions raised. On by default;
/// `LEONIDA_PATCH_CLZERO=0` emulates each time, as before.
fn patches_clzero() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_PATCH_CLZERO").is_none_or(|v| v != "0"))
}

/// `jmp rel32` at `at` to `to`, if it reaches.
pub(crate) fn jump(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// The `clzero` loop of 12 bytes at `at` with plain stores, as code at `stub`: every register
/// and the flags come out as the loop leaves them. `cmp` is its `cmp rax, reg` (3 bytes, the
/// register not `rax`), `None` for another form. (The scratch register is saved on the stack
/// and back before the compare, whose register it may be.)
fn clzero_stub(at: usize, stub: usize, cmp: [u8; 3]) -> Option<Vec<u8>> {
    if !matches!(cmp[0], 0x48 | 0x4c) || cmp[1] != 0x39 || cmp[2] & 0xc7 != 0xc0 || (cmp[0] == 0x48 && cmp[2] == 0xc0) {
        return None;
    }
    let mut code = vec![
        0x51, // push rcx
        0x48, 0x89, 0xc1, // mov rcx, rax
        0x48, 0x83, 0xe1, 0xc0, // and rcx, -64
    ];
    for k in 0..8 {
        code.extend([0x48, 0xc7, 0x41, k * 8, 0, 0, 0, 0]); // mov qword [rcx + 8k], 0
    }
    code.push(0x59); // pop rcx
    code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 0x40
    code.extend(cmp);
    let back = -(code.len() as i64 + 2);
    code.extend([0x72, i8::try_from(back).ok()? as u8]); // jb the start
    let end = stub + code.len();
    code.extend(jump(end, at + 12)?);
    Some(code)
}

/// Room for [`clzero_stub`]s near the title's code: where it is and the bytes used.
static STUBS: std::sync::Mutex<Option<(usize, usize)>> = std::sync::Mutex::new(None);
pub(crate) const STUBS_LEN: usize = 64 << 10;

/// Memory for code within reach of a `jmp rel32` at `at`.
pub(crate) fn near(at: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000).step_by(0x10_0000).flat_map(|d| [at.checked_sub(d), at.checked_add(d)]).flatten().find_map(|place| {
        // SAFETY: reserves free memory at that address or fails.
        let got = unsafe { VirtualAlloc(place as *const _, STUBS_LEN, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
        (got != 0).then_some(got)
    })
}

/// Replaces the `clzero` loop at `at`, whose 12 bytes are `code`: whether it did.
///
/// No thread is ever inside the loop's other instructions (the emulation does the whole loop
/// in one), so the five bytes of the jump may take the place of two of them.
///
/// # Safety
/// `at` is in the title's code, which stays mapped.
unsafe fn patch_clzero(at: usize, code: &[u8]) -> bool {
    let &[a, b, c, d, e, _, _, x, y, z, 0x72, 0xf4] = code else {
        return false;
    };
    let mut stubs = STUBS.lock().unwrap_or_else(|e| e.into_inner());
    if stubs.is_none() {
        *stubs = near(at).map(|place| (place, 0));
    }
    let Some((place, used)) = stubs.as_mut() else {
        return false;
    };
    let stub = *place + *used;
    let (Some(body), Some(jump)) = (clzero_stub(at, stub, [x, y, z]), jump(at, stub)) else {
        return false;
    };
    if *used + body.len() > STUBS_LEN || (at & 15) + 5 > 16 {
        return false;
    }
    // SAFETY: inside the memory made for it, which nothing runs yet; then the title's code.
    unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len());
        *used += body.len().next_multiple_of(16);
        patch(at, [a, b, c, d, e], jump)
    }
}

/// The aligned 16 bytes `word` around address `at` with the bytes at `at` replaced; `None`
/// where they do not all lie in those 16. (16 and not 8: the title's busiest one lies over the
/// end of its 8 and took 28,000 exceptions a second, run cpu-6.)
fn with_patch(word: u128, at: usize, patch: &[u8]) -> Option<u128> {
    let offset = at & 15;
    if offset + patch.len() > 16 {
        return None;
    }
    let mut bytes = word.to_le_bytes();
    bytes[offset..offset + patch.len()].copy_from_slice(patch);
    Some(u128::from_le_bytes(bytes))
}

/// One thread at a time changes code: a second one would take the first one's loosened
/// protection for the page's own.
static PATCHING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Replaces the bytes at `at`, which are `was`, by `patch`, in one store that other threads
/// see whole: whether they are replaced now (not where they cross 16 aligned bytes, or the page
/// cannot be written).
///
/// # Safety
/// `at` is in code that stays mapped, and `patch` does for it what `was` does.
unsafe fn patch<const N: usize>(at: usize, was: [u8; N], patch: [u8; N]) -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if (at & 15) + N > 16 || !std::is_x86_feature_detected!("cmpxchg16b") {
        return false;
    }
    let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
    let word = (at & !15) as *mut u128;
    let here = (at & 15)..(at & 15) + N;
    let mut old = 0u32;
    // SAFETY: the aligned 16 bytes around the instruction lie in one page of mapped code, made
    // writable for the store and put back; the processor has the instruction (asked above).
    unsafe {
        if VirtualProtect(word.cast(), 16, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        // What is there (zeros are replaced by zeros).
        let mut now = std::arch::x86_64::cmpxchg16b(word, 0, 0, SeqCst, SeqCst);
        let done = loop {
            let bytes = &now.to_le_bytes()[here.clone()];
            if bytes == patch {
                // (Another thread's fault at the same place: done already.)
                break true;
            }
            let Some(new) = (bytes == was).then(|| with_patch(now, at, &patch)).flatten() else {
                break false;
            };
            let there = std::arch::x86_64::cmpxchg16b(word, now, new, SeqCst, SeqCst);
            if there == now {
                break true;
            }
            now = there;
        };
        VirtualProtect(word.cast(), 16, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), word.cast(), 16);
        done
    }
}

/// Diagnostics: how often each place in the title's code raises one of these exceptions, the
/// busiest logged every five seconds.
#[cfg(feature = "diagnostics")]
mod sites {
    use super::{AtomicU64, Relaxed};
    use std::sync::atomic::AtomicUsize;

    /// Address, what is there (an index into [`NAMES`]), exceptions since the last line.
    static SITES: [(AtomicUsize, AtomicUsize, AtomicU64); 512] =
        [const { (AtomicUsize::new(0), AtomicUsize::new(0), AtomicU64::new(0)) }; 512];
    const NAMES: [&str; 8] = ["other", "clwb", "monitorx", "mwaitx", "clzero", "clzero loop", "rdpru", "extrq/insertq"];
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    static PATCHED: AtomicU64 = AtomicU64::new(0);

    pub(super) fn patched() {
        PATCHED.fetch_add(1, Relaxed);
    }

    pub(super) fn count(at: usize, what: super::ConsoleOnly) {
        use super::ConsoleOnly as C;
        let kind = match what {
            C::Clwb => 1,
            C::Monitorx => 2,
            C::Mwaitx => 3,
            C::Clzero => 4,
            C::ClzeroLoop { .. } => 5,
            C::Rdpru => 6,
            C::Extrq { .. } | C::Insertq { .. } => 7,
            _ => 0,
        };
        let mut i = (at ^ at >> 9) % SITES.len();
        for _ in 0..8 {
            let s = &SITES[i];
            let there = s.0.compare_exchange(0, at, Relaxed, Relaxed).unwrap_or_else(|there| there);
            if there == 0 || there == at {
                s.1.store(kind, Relaxed);
                s.2.fetch_add(1, Relaxed);
                break;
            }
            i = (i + 1) % SITES.len();
        }
        // Now and then: is a line due? Never waited for.
        if let Ok(mut last) = LAST.try_lock() {
            let since = *last.get_or_insert_with(std::time::Instant::now);
            if since.elapsed().as_secs() >= 5 {
                let s = since.elapsed().as_secs_f64();
                *last = Some(std::time::Instant::now());
                drop(last);
                line(s);
            }
        }
    }

    fn line(seconds: f64) {
        let mut all: Vec<(u64, usize, usize)> =
            SITES.iter().map(|s| (s.2.swap(0, Relaxed), s.0.load(Relaxed), s.1.load(Relaxed))).filter(|s| s.0 > 0).collect();
        all.sort_unstable_by_key(|s| std::cmp::Reverse(s.0));
        let mut kinds = [0u64; NAMES.len()];
        for s in &all {
            kinds[s.2] += s.0;
        }
        let kinds: Vec<String> = NAMES
            .iter()
            .zip(kinds)
            .filter(|(_, n)| *n > 0)
            .map(|(name, n)| format!("{name} {:.0}", n as f64 / seconds))
            .collect();
        let top: Vec<String> =
            all.iter().take(8).map(|s| format!("{:#x} {} {:.0}", s.1, NAMES[s.2], s.0 as f64 / seconds)).collect();
        tracing::info!(
            "console CPU instructions that fault, a second: {}; places replaced so far: {}; the busiest places: {}",
            kinds.join(", "),
            PATCHED.load(Relaxed),
            top.join(", ")
        );
    }
}

fn readable(va: usize, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let Some(end) = va.checked_add(bytes) else {
        return false;
    };
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    found
        && m.State == MEM_COMMIT
        && m.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0
        && (m.BaseAddress as usize).checked_add(m.RegionSize).is_some_and(|region_end| region_end >= end)
}

fn writable(va: usize, bytes: usize) -> bool {
    let Some(end) = va.checked_add(bytes) else {
        return false;
    };
    writable_to(va, end) == Some(end)
}

/// Where the committed, writable memory that `va` lies in ends, at most `end`; None if `va`
/// is not in such memory. A region found is remembered ([`remembers`]).
/// shortcut: a remembered region that was freed or protected since is written all the same
/// for up to [`ANSWERS`] answers: the write then faults inside the handler, which the guard
/// on view memory opens as it does any write, and which is a crash otherwise (as the
/// unchecked single-line emulation behind this one already is).
fn writable_to(va: usize, end: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualQuery};
    let remember = remembers();
    if remember {
        let (regions, answers) = WRITABLE.with(Cell::get);
        if let Some(&(_, to)) = regions.iter().find(|&&(from, to)| from <= va && va < to) {
            let next = if answers >= ANSWERS { ([(0, 0); 4], 0) } else { (regions, answers + 1) };
            WRITABLE.with(|w| w.set(next));
            return Some(to.min(end));
        }
    }
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    if !found || m.State != MEM_COMMIT || m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) == 0 {
        return None;
    }
    let (from, to) = (m.BaseAddress as usize, m.BaseAddress as usize + m.RegionSize);
    if remember {
        WRITABLE.with(|w| {
            let (mut regions, answers) = w.get();
            regions.rotate_right(1);
            regions[0] = (from, to);
            w.set((regions, answers));
        });
    }
    Some(to.min(end))
}

/// An illegal instruction at `ctx.Rip`: a console-only one is emulated and stepped over
/// (`CONTINUE_EXECUTION`); anything else returns 0 (the crash report and the title's handlers
/// see it).
///
/// # Safety
/// `ctx` is the faulting thread's context, from the exception being dispatched.
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> i32 {
    let rip = ctx.Rip as usize;
    // The same few instructions fault again and again: their bytes are asked about once.
    let known = if remembers() { CODE.with(Cell::get) } else { [(0, 0); 8] };
    let n = match known.iter().find(|&&(at, n)| at == rip && n > 0) {
        Some(&(_, n)) => n,
        None => {
            if !readable(rip, 1) {
                return 0;
            }
            let n = (1..=16).rev().find(|&n| readable(rip, n)).unwrap_or(0);
            if remembers() {
                let mut known = known;
                known.rotate_right(1);
                known[0] = (rip, n);
                CODE.with(|c| c.set(known));
            }
            n
        }
    };
    // SAFETY: `n` bytes at `rip` are readable.
    let code = unsafe { std::slice::from_raw_parts(rip as *const u8, n) };
    let Some((what, len)) = decode::decode(code) else { return 0 };
    static SEEN: std::sync::Mutex<Vec<std::mem::Discriminant<ConsoleOnly>>> = std::sync::Mutex::new(Vec::new());
    if let Ok(mut seen) = SEEN.lock()
        && !seen.contains(&std::mem::discriminant(&what))
    {
        seen.push(std::mem::discriminant(&what));
        if what != ConsoleOnly::Ud2 {
            tracing::warn!(instruction = ?what, at = format_args!("{rip:#x}"), "a console CPU instruction this CPU lacks: emulated (logged once)");
        }
    }
    #[cfg(feature = "diagnostics")]
    if what != ConsoleOnly::Ud2 {
        sites::count(rip, what);
    }
    match what {
        ConsoleOnly::Ud2 => return 0,
        ConsoleOnly::Clwb => {
            // nothing to write back on the PC: patched to NOPs, no exception next time
            use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
            let mut old = 0u32;
            let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the instruction's own bytes, made writable for the patch and restored.
            unsafe {
                if VirtualProtect(rip as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) != 0 {
                    std::slice::from_raw_parts_mut(rip as *mut u8, len).fill(0x90);
                    VirtualProtect(rip as *const _, len, old, &mut old);
                }
            }
        }
        ConsoleOnly::Monitorx | ConsoleOnly::Mwaitx => {
            wait_insn(ctx, what, code, len, rip, waits_wait());
        }
        ConsoleOnly::Clzero => {
            // with an address-size prefix (0x67) the line is at EAX, zero-extended
            let a32 = code[..len - 3].contains(&0x67);
            let line = (if a32 { ctx.Rax & 0xFFFF_FFFF } else { ctx.Rax } as usize) & !63;
            if !writable(line, 64) {
                return 0; // the real instruction faults there too
            }
            // SAFETY: the 64-byte line is committed and writable.
            unsafe { std::ptr::write_bytes(line as *mut u8, 0, 64) };
        }
        ConsoleOnly::ClzeroLoop { end_reg } => {
            // the whole `clzero; add rax,40h; cmp rax,end; jb` loop at once
            // (and not again: the next time it is plain stores)
            if len == 12
                && patches_clzero()
                // SAFETY: the title's code, where the loop's first instruction just faulted.
                && unsafe { patch_clzero(rip, &code[..12]) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            let regs: [u64; 16] = [
                ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi, ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15,
            ];
            let end = regs[end_reg as usize & 15] as usize;
            let start = ctx.Rax as usize;
            // A pass zeroes the whole line `rax` is in, wherever in it, and the test comes
            // after it: lines are zeroed past an `end` inside one, and one is for an `end`
            // not above the start. (The bytes from `start` to `end` were, `rax` came out as
            // `end`, and the flags stayed what they were.)
            const MOST: usize = (2 << 30) / 64;
            let wanted = if end > start { (end - start).div_ceil(64) } else { 1 };
            let passes = wanted.min(MOST);
            let first = start & !63;
            let Some(stop) = first.checked_add(passes * 64) else { return 0 };
            // Region by region: a block may lie across several (the title's pages are
            // mapped one view each), and one answer for all of it was a refusal, after
            // which every 64-byte line took an exception of its own.
            let mut at = first;
            while at < stop {
                let Some(to) = writable_to(at, stop) else { break };
                // SAFETY: committed and writable from `at` to `to`.
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, to - at) };
                at = to;
            }
            let done = (at - first) / 64;
            if done == 0 {
                return 0;
            }
            ZEROED.fetch_add((done * 64) as u64, Relaxed);
            ctx.Rax = ctx.Rax.wrapping_add((done * 64) as u64);
            if done < wanted {
                // What follows is not writable (or the block is huge): the loop goes on
                // there (the same instruction again), where the real one faults too.
                return CONTINUE_EXECUTION;
            }
            ctx.EFlags = ctx.EFlags & !crate::crash::CMP_FLAGS | crate::crash::cmp_flags(ctx.Rax, end as u64);
        }
        ConsoleOnly::Rdpru => {
            let mut v = 0i64;
            // SAFETY: a valid out pointer.
            unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut v) };
            let v = if ctx.Rcx as u32 <= 1 { v as u64 } else { 0 };
            ctx.Rax = v & 0xFFFF_FFFF;
            ctx.Rdx = v >> 32;
        }
        ConsoleOnly::Rdpid(r) => {
            // SAFETY: no preconditions.
            let cpu = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() } as u64;
            let regs: [&mut u64; 16] = [
                &mut ctx.Rax, &mut ctx.Rcx, &mut ctx.Rdx, &mut ctx.Rbx, &mut ctx.Rsp, &mut ctx.Rbp, &mut ctx.Rsi, &mut ctx.Rdi, &mut ctx.R8, &mut ctx.R9, &mut ctx.R10, &mut ctx.R11, &mut ctx.R12, &mut ctx.R13,
                &mut ctx.R14, &mut ctx.R15,
            ];
            *regs[r as usize & 15] = cpu;
        }
        // the low quadword changes; the high one is zeroed, as a Zen 5 does
        ConsoleOnly::Extrq { dst, src, len, idx } => {
            // SAFETY: the context's XMM registers (CONTEXT_FLOATING_POINT is captured for exceptions).
            let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (len, idx) = match src {
                Some(s) => {
                    let c = x[s as usize & 15].Low;
                    (c as u8, (c >> 8) as u8)
                }
                None => (len, idx),
            };
            let d = &mut x[dst as usize & 15];
            d.Low = decode::extrq(d.Low, len, idx);
            d.High = 0;
        }
        ConsoleOnly::Insertq { dst, src, reg, len, idx } => {
            // SAFETY: as above.
            let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let s = x[src as usize & 15];
            let (len, idx) = if reg { (s.High as u8, (s.High >> 8) as u8) } else { (len, idx) };
            let d = &mut x[dst as usize & 15];
            d.Low = decode::insertq(d.Low, s.Low, len, idx);
            d.High = 0;
        }
    }
    ctx.Rip += len as u64;
    // How often this runs at all (each one is an exception: a trip into Windows and back).
    let emulated = EMULATED.fetch_add(1, Relaxed) + 1;
    if emulated >= 1 << 16 && emulated.is_power_of_two() {
        tracing::info!(
            emulated,
            asked = ASKED.load(Relaxed),
            zeroed_mb = ZEROED.load(Relaxed) >> 20,
            "console CPU instructions emulated so far, the times Windows was asked about memory for them, and what clzero loops zeroed"
        );
    }
    CONTINUE_EXECUTION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_instructions_are_replaced_inside_sixteen_aligned_bytes() {
        let word = u128::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 0x0f, 0x01, 0xfb, 11, 12, 13, 14, 15, 16]);
        let new = with_patch(word, 0x1007, &[0xf3, 0x90, 0x90]).unwrap();
        assert_eq!(new.to_le_bytes(), [1, 2, 3, 4, 5, 6, 7, 0xf3, 0x90, 0x90, 11, 12, 13, 14, 15, 16]);
        assert!(with_patch(word, 0x100d, &[0; 3]).is_some());
        assert!(with_patch(word, 0x100e, &[0; 3]).is_none(), "crosses into the next sixteen");
    }

    #[test]
    fn a_timed_mwaitx_is_not_rounded_up_past_what_ebx_says_at_5_ghz() {
        assert_eq!(wait_plan(0, 0), Some(WAIT_MAX_MS), "no timer: the short default");
        assert_eq!(wait_plan(2, 0), None, "a timer of zero yields only");
        assert_eq!(wait_plan(2, 1_000_000), None, "under a millisecond even at 5 GHz");
        assert_eq!(wait_plan(2, 5_000_000), Some(1));
        assert_eq!(wait_plan(3, 500_000_000), Some(WAIT_MAX_MS), "capped");
        assert_eq!(wait_plan(2, 0xFFFF_FFFF_0000_0000), None, "only ebx counts");
    }

    /// The value read at `monitorx` is compared by Windows at the wait: a store in between
    /// ends it at once, an unchanged one at the timeout; no address armed is a spin.
    #[test]
    fn mwaitx_sleeps_on_the_armed_address_and_misses_no_store() {
        let mut word = Box::new(0u32);
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rax = &raw mut *word as u64;
        arm_monitor(&ctx, false);
        let t = std::time::Instant::now();
        wait_monitor(&ctx);
        assert!(t.elapsed().as_millis() < 20, "bounded by the 1 ms timeout, plus a tick");
        // changed between monitorx and mwaitx: returns at once (well under the 1 ms cap)
        arm_monitor(&ctx, false);
        // SAFETY: our own word.
        unsafe { std::ptr::write_volatile(&raw mut *word, 7) };
        let (calls, timeouts) = (WAIT_CALLS.load(Relaxed), TIMEOUTS_HERE.with(Cell::get));
        wait_monitor(&ctx);
        assert!(WAIT_CALLS.load(Relaxed) > calls);
        assert_eq!(TIMEOUTS_HERE.with(Cell::get), timeouts, "no timeout: the change was seen");
        // nothing armed: a spin, counted as at once
        let once = WAIT_AT_ONCE.load(Relaxed);
        wait_monitor(&ctx);
        assert!(WAIT_AT_ONCE.load(Relaxed) > once);
    }

    #[test]
    fn monitorx_arms_nothing_on_an_unreadable_address_and_compares_8_bytes_when_aligned() {
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rax = 0x10;
        arm_monitor(&ctx, false);
        assert_eq!(MONITOR.with(Cell::get), (0, 0, 0));
        #[repr(align(8))]
        struct Pair([u32; 2]);
        let pair = Pair([1, 2]);
        let at = pair.0.as_ptr() as usize;
        ctx.Rax = at as u64 + 1; // inside the first 4 bytes: rounded down, 8-aligned
        arm_monitor(&ctx, false);
        assert_eq!(MONITOR.with(Cell::get), (at, 1 | 2 << 32, 8));
        ctx.Rax = at as u64 + 4;
        arm_monitor(&ctx, false);
        assert_eq!(MONITOR.with(Cell::get), (at + 4, 2, 4));
        // a high half in rax is dropped with the address-size prefix: 0x10 is unreadable
        ctx.Rax = 0x1_0000_0010;
        arm_monitor(&ctx, true);
        assert_eq!(MONITOR.with(Cell::get), (0, 0, 0));
        // a word that changes in its upper 4 bytes ends the wait at once
        arm_monitor(&ContextAt::of(at), false);
        let timeouts = WAIT_TIMEOUTS.load(Relaxed);
        // SAFETY: our own word, written through a raw pointer.
        unsafe { std::ptr::write_volatile((at + 4) as *mut u32, 9) };
        wait_monitor(&ctx);
        assert_eq!(WAIT_TIMEOUTS.load(Relaxed), timeouts);
    }

    struct ContextAt;
    impl ContextAt {
        fn of(at: usize) -> CONTEXT {
            // SAFETY: plain data.
            let mut c: CONTEXT = unsafe { std::mem::zeroed() };
            c.Rax = at as u64;
            c
        }
    }

    /// Mode 2: the burst sees a store made before it, unchanged passes yield first and then
    /// sleep (bounded by the 1 ms timeout), and the counters move.
    #[test]
    fn stepped_wait_returns_on_a_change_then_yields_then_sleeps() {
        let mut word = Box::new(0u32);
        let at = &raw mut *word as usize;
        let hits = WAIT_CHANGED_AT_ONCE.load(Relaxed);
        // SAFETY: our own word.
        unsafe { std::ptr::write_volatile(&raw mut *word, 5) };
        adaptive_wait(at, 0, 4, Some(1), BURST_US);
        assert!(WAIT_CHANGED_AT_ONCE.load(Relaxed) > hits, "the change was seen at the first look");
        assert_eq!(UNCHANGED.with(Cell::get), 0);
        // unchanged: the first passes yield, the later sleep
        let slept = SLEPT_HERE.with(Cell::get);
        for _ in 0..YIELDS_BEFORE_SLEEP {
            adaptive_wait(at, 5, 4, Some(1), BURST_US);
            assert_eq!(SLEPT_HERE.with(Cell::get), slept, "the first unchanged passes only yield");
        }
        assert_eq!(UNCHANGED.with(Cell::get), YIELDS_BEFORE_SLEEP);
        let t = std::time::Instant::now();
        adaptive_wait(at, 5, 4, Some(1), BURST_US);
        assert!(t.elapsed().as_millis() < 50, "bounded by the 1 ms timeout, plus a tick");
        assert!(SLEPT_HERE.with(Cell::get) > slept, "the fourth unchanged pass slept");
        // a timer shorter than a millisecond only yields, however many passes came before
        let slept = SLEPT_HERE.with(Cell::get);
        adaptive_wait(at, 5, 4, None, BURST_US);
        assert_eq!(SLEPT_HERE.with(Cell::get), slept);
        UNCHANGED.with(|u| u.set(0));
    }

    /// A change seen between two passes of the same loop does not send the thread back to
    /// yielding; another address does.
    #[test]
    fn the_sleeping_pass_is_kept_while_the_loop_goes_on() {
        let mut word = Box::new(0u32);
        let at = &raw mut *word as usize;
        for _ in 0..=YIELDS_BEFORE_SLEEP {
            adaptive_wait(at, 0, 4, Some(1), BURST_US);
        }
        let kept = UNCHANGED.with(Cell::get);
        assert!(kept > YIELDS_BEFORE_SLEEP);
        // the value changed since monitorx: back at once, the place is kept
        adaptive_wait(at, 9, 4, Some(1), BURST_US);
        assert_eq!(UNCHANGED.with(Cell::get), kept);
        let slept = SLEPT_HERE.with(Cell::get);
        adaptive_wait(at, 0, 4, Some(1), BURST_US);
        assert!(SLEPT_HERE.with(Cell::get) > slept, "still sleeping, not yielding again");
        // another address: another loop
        let other = Box::new(0u32);
        adaptive_wait(&raw const *other as usize, 0, 4, Some(1), BURST_US);
        assert_eq!(UNCHANGED.with(Cell::get), 1);
        UNCHANGED.with(|u| u.set(0));
    }

    /// The burst never outlasts the instruction's own timer.
    #[test]
    fn the_burst_is_bounded_by_the_timer_of_the_instruction() {
        assert_eq!(burst_us(0, 0), BURST_US);
        assert_eq!(burst_us(2, 0), 0);
        assert_eq!(burst_us(2, 10_000), 2);
        assert_eq!(burst_us(2, 100_000_000), BURST_US);
        assert_eq!(burst_us(0, 10_000), BURST_US, "no timer: ebx means nothing");
        let word = Box::new(0u32);
        let at = &raw const *word as usize;
        let t = std::time::Instant::now();
        adaptive_wait(at, 0, 4, None, 0);
        assert!(t.elapsed().as_millis() < 50, "no burst at all: a look and a yield");
    }

    /// Mode 2 leaves a wait that could have been replaced as it is: no `pause` is written in.
    #[test]
    fn mode_two_does_not_replace_the_waits() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: memory of our own.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE).cast::<u8>();
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping([0x0f, 0x01, 0xfa].as_ptr(), page, 3);
            std::ptr::copy_nonoverlapping([0x0f, 0x01, 0xfb].as_ptr(), page.add(16), 3);
            let word = Box::new(0u64);
            let mut ctx: CONTEXT = std::mem::zeroed();
            ctx.Rax = &raw const *word as u64;
            FORCED_MODE.with(|f| f.set(2));
            for (rip, what) in [(page as usize, ConsoleOnly::Monitorx), (page as usize + 16, ConsoleOnly::Mwaitx)] {
                let code = std::slice::from_raw_parts(rip as *const u8, 3);
                wait_insn(&ctx, what, code, 3, rip, true);
            }
            FORCED_MODE.with(|f| f.set(0));
            assert_eq!(std::slice::from_raw_parts(page, 3), [0x0f, 0x01, 0xfa]);
            assert_eq!(std::slice::from_raw_parts(page.add(16), 3), [0x0f, 0x01, 0xfb]);
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    /// A wait that stays emulated (it straddles its 16 bytes) is not replaced when waiting is
    /// on, `rip` moves past it, and the address-size prefix is read as 32 bits.
    #[test]
    fn with_waiting_on_a_wait_that_stays_emulated_waits_and_is_not_replaced() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: memory of our own.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE).cast::<u8>();
            assert!(!page.is_null());
            // monitorx at 46 and mwaitx at 62: each crosses the end of its sixteen
            std::ptr::copy_nonoverlapping([0x0f, 0x01, 0xfa].as_ptr(), page.add(46), 3);
            std::ptr::copy_nonoverlapping([0x0f, 0x01, 0xfb].as_ptr(), page.add(62), 3);
            let both = || (std::slice::from_raw_parts(page.add(46), 3).to_vec(), std::slice::from_raw_parts(page.add(62), 3).to_vec());
            let straddling = both();
            let word = Box::new(0u64);
            let mut ctx: CONTEXT = std::mem::zeroed();
            ctx.Rax = &raw const *word as u64;
            let at = page as usize + 46;
            let calls = WAIT_CALLS.load(Relaxed);
            let run = |ctx: &mut CONTEXT, rip: usize, what: ConsoleOnly| {
                let code = std::slice::from_raw_parts(rip as *const u8, 3);
                wait_insn(ctx, what, code, 3, rip, true);
            };
            run(&mut ctx, at, ConsoleOnly::Monitorx);
            run(&mut ctx, at + 16, ConsoleOnly::Mwaitx);
            assert!(WAIT_CALLS.load(Relaxed) > calls, "mwaitx waited (other tests count too)");
            assert_eq!(both(), straddling, "nothing replaced");
            // the whole path, from the fault: rip moves on, the bytes stay
            let mut ctx: CONTEXT = std::mem::zeroed();
            ctx.Rip = at as u64 + 16;
            ctx.Rax = &raw const *word as u64;
            FORCED.with(|f| f.set(true));
            assert_eq!(emulate(&mut ctx), CONTINUE_EXECUTION);
            assert_eq!(ctx.Rip, at as u64 + 19);
            assert_eq!(both(), straddling);
            FORCED.with(|f| f.set(false));
            // with the prefix, the high half of rax is not part of the address
            let mut ctx: CONTEXT = std::mem::zeroed();
            ctx.Rax = 0x1_0000_0000 | (&raw const *word as u64 & 0xFFFF_FFFF);
            let code = [0x67, 0x0f, 0x01, 0xfa];
            wait_insn(&ctx, ConsoleOnly::Monitorx, &code, 4, at, true);
            let armed = MONITOR.with(Cell::get);
            assert_eq!(armed.0 == (&raw const *word as usize), (&raw const *word as usize) >> 32 == 0);
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    /// `monitorx; mwaitx; ret` in a page of its own: each is replaced at its first fault,
    /// and the page is protected as before.
    #[test]
    fn a_wait_faults_once_and_the_page_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect, VirtualQuery,
        };
        // SAFETY: memory of our own, read, written and run within its page.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE).cast::<u8>();
            assert!(!page.is_null());
            let code = [0x0f, 0x01, 0xfa, 0x0f, 0x01, 0xfb, 0xc3];
            // The first over the end of its aligned eight bytes, as the title's is; and one
            // over the end of its sixteen (at 46), which is left alone.
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(6), code.len());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(46), code.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut old), 0);
            let at = page as usize;
            let mut context: CONTEXT = std::mem::zeroed();
            for rip in [at + 6, at + 9, at + 46] {
                context.Rip = rip as u64;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!(context.Rip, rip as u64 + 3);
            }
            if patches_waits() {
                let now = std::slice::from_raw_parts(page.add(6), 7);
                assert_eq!(now, [0x0f, 0x1f, 0x00, 0xf3, 0x90, 0x90, 0xc3]);
                // They run now.
                let run: extern "system" fn() = std::mem::transmute(page.add(6));
                run();
                // A second thread that faulted at the same place meanwhile.
                assert!(patch(at + 6, [0x0f, 0x01, 0xfa], [0x0f, 0x1f, 0x00]));
                assert!(!patch(at + 46, [0x0f, 0x01, 0xfa], [0x0f, 0x1f, 0x00]), "crosses its sixteen bytes");
            }
            assert_eq!(std::slice::from_raw_parts(page.add(46), 3), [0x0f, 0x01, 0xfa]);
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(page.cast(), &mut m, size_of_val(&m));
            assert_eq!(m.Protect, PAGE_EXECUTE_READ);
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    /// `clzero` loops run as plain stores: the lines they name are zero and no other byte,
    /// and the pointer, the scratch register and the flags come out as from the loop.
    #[test]
    fn a_clzero_loop_becomes_plain_stores() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        // Against rdx (rm rax, reg rdx) and against rcx, the scratch register.
        for (cmp, by) in [([0x48, 0x39, 0xd0], 2), ([0x48, 0x39, 0xc8], 1), ([0x4c, 0x39, 0xc0], 8)] {
            // SAFETY: memory of our own, written and run inside it.
            unsafe {
                let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
                assert_ne!(page, 0);
                // A function of (start, end): the start in rax, the end in its register, the
                // loop at 16, and what rax became.
                let mut head = vec![0x48, 0x89, 0xc8]; // mov rax, rcx
                match by {
                    1 => head.extend([0x48, 0x89, 0xd1]),  // mov rcx, rdx
                    8 => head.extend([0x49, 0x89, 0xd0]),  // mov r8, rdx
                    _ => {}
                }
                head.resize(16, 0x90);
                let mut code = head;
                code.extend([0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40]);
                code.extend(cmp);
                code.extend([0x72, 0xf4]);
                code.push(0xc3);
                std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
                let mut context: CONTEXT = std::mem::zeroed();
                let mut block = vec![0xaau8; 64 * 8 + 64];
                let base = block.as_mut_ptr() as usize;
                let first = base.next_multiple_of(64);
                // The fault itself: emulated whole, and replaced.
                context.Rip = page as u64 + 16;
                context.Rax = first as u64;
                context.Rdx = first as u64 + 128;
                context.Rcx = context.Rdx;
                context.R8 = context.Rdx;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!((context.Rip, context.Rax), (page as u64 + 28, first as u64 + 128));
                if patches_clzero() {
                    assert_eq!(*((page + 16) as *const u8), 0xe9, "a jump");
                    block.fill(0xaa);
                    let run: extern "system" fn(usize, usize) -> usize = std::mem::transmute(page);
                    // From inside a line to inside the third: whole lines, one past the end.
                    assert_eq!(run(first + 8, first + 130), first + 8 + 128);
                    let at = first - base;
                    assert!(block[at..at + 128].iter().all(|&b| b == 0));
                    assert!(block[..at].iter().chain(&block[at + 128..]).all(|&b| b == 0xaa));
                    // An end at the start: one line.
                    block.fill(0xaa);
                    assert_eq!(run(first, first), first + 64);
                    assert!(block[at..at + 64].iter().all(|&b| b == 0) && block[at + 64] == 0xaa);
                }
                VirtualFree(page as *mut _, 0, MEM_RELEASE);
            }
        }
        assert!(clzero_stub(0x1000, 0x2000, [0x48, 0x39, 0xc0]).is_none(), "against rax itself");
        assert!(jump(0x1000, 0x9000_0000_0000).is_none(), "out of reach");
    }

    /// A range that runs past the top of the address space is neither
    /// readable nor writable, and asking does not overflow: inside the
    /// exception handler an overflow panic takes the process down, and a
    /// wrapped end let the range check pass. A `clzero` with RAX at the top
    /// is left to fault as it would. After ahmetbagci's fix in
    /// TaynanGT/Vice-Tay (c2f2b5b).
    #[test]
    fn ranges_past_the_top_of_the_address_space_do_not_overflow() {
        assert!(!readable(usize::MAX - 4, 16));
        assert!(!writable(usize::MAX & !63, 64));
        let mut code = [0u8; 16];
        code[..3].copy_from_slice(&[0x0f, 0x01, 0xfc]); // clzero
        // SAFETY: `CONTEXT` is plain data and `code` is readable.
        unsafe {
            let mut context: CONTEXT = std::mem::zeroed();
            context.Rip = code.as_ptr() as u64;
            context.Rax = u64::MAX;
            assert_eq!(emulate(&mut context), 0);
        }
    }
}

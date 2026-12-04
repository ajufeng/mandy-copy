//! What is recorded, and when.
//!
//! Timed mode writes into one preallocated append-only buffer: a write takes a
//! place in it (one atomic addition) and nothing else, so it can be done
//! anywhere, the handler of write faults included.
//!
//! Stall mode (`LEONIDA_TIMELINE_STALL_MS`) feeds the same events into a
//! preallocated rolling `VecDeque` (`ROLLING_CAPACITY` entries, ~4 MiB on x64)
//! behind a non-blocking `Mutex::try_lock()` producer path guarded by a
//! plain-data thread-local reentrancy flag (`IN_RECORDER`). The first
//! qualifying interval between consecutive title-side presents freezes the
//! rolling buffer once, disables recording, detaches ownership of the buffer
//! and writes the Chrome trace and text summary on a background thread.

use std::cell::Cell;
use std::collections::VecDeque;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering,
};
use std::sync::{Mutex, OnceLock, TryLockError};
use std::time::Instant;

/// What an event is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    /// A span of ours.
    Span,
    /// A run of list calls: `a` calls, `b` ticks inside them.
    Calls,
    /// A wait on the object `a` (an address, or a handle's value); `b`: the
    /// value of the host's fence it stands for (0: none, [`COPY_QUEUE`]).
    Wait,
    /// The object `a` is signalled or released.
    Wake,
    /// A call of the kernel's that took long; `a` its bytes.
    Kernel,
    /// Lists went to the card: `a` the value signalled behind them, `b` the
    /// place of their timestamps plus one.
    Sent,
    /// A present came back: a frame ends.
    Frame,
    /// The title is told something: `b` is stored at `a` (a fence, or what
    /// a list writes when it has run).
    Told,
    /// The title asked a fence (`a`) for its value and got `b`, again and
    /// again from the beginning to the end.
    Poll,
    /// Where a thread of the title's was: `a` the instruction, the stack
    /// what on its stack may be return addresses.
    Sample,
}

/// The `b` of a wait for the card's copy queue.
pub(super) const COPY_QUEUE: u64 = u64::MAX;

#[derive(Clone, Copy, Debug)]
pub(super) struct Event {
    pub(super) t0: u64,
    pub(super) t1: u64,
    pub(super) a: u64,
    pub(super) b: u64,
    pub(super) name: &'static str,
    pub(super) thread: u32,
    /// Its place among the stacks, plus one (0: none).
    pub(super) stack: u32,
    pub(super) cpu: u16,
    pub(super) kind: Kind,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<Event>() == 64);

struct Slot {
    event: std::cell::UnsafeCell<std::mem::MaybeUninit<Event>>,
    written: AtomicBool,
}

/// Events kept in timed mode, and stacks.
const EVENTS: usize = 1 << 20;
const STACKS: usize = 1 << 16;
/// Events kept in stall mode's rolling history (65,536 * 64 B = 4 MiB on x64).
pub(super) const ROLLING_CAPACITY: usize = 65_536;
/// Return addresses of a stack.
pub(super) const DEPTH: usize = 14;

const MODE_OFF: u8 = 0;
const MODE_TIMED: u8 = 1;
const MODE_STALL: u8 = 2;

static MODE: AtomicU8 = AtomicU8::new(MODE_OFF);
static SLOTS: AtomicPtr<Slot> = AtomicPtr::new(std::ptr::null_mut());
static NEXT: AtomicUsize = AtomicUsize::new(0);
static STACK: AtomicPtr<[usize; DEPTH]> = AtomicPtr::new(std::ptr::null_mut());
static NEXT_STACK: AtomicUsize = AtomicUsize::new(0);
static ROLLING: RollingBuffer = RollingBuffer::new();
static STALL_DONE: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// True while this thread is inside the timeline recorder itself. Plain
    /// data (`Cell<bool>`) so no thread-exit destructor is registered.
    static IN_RECORDER: Cell<bool> = const { Cell::new(false) };
}

/// Whether this thread is currently inside timeline recording or freeze logic.
#[inline(always)]
pub(super) fn in_recorder() -> bool {
    IN_RECORDER.with(Cell::get)
}

/// Stack-scoped reentrancy guard for recorder and trigger code paths.
struct RecorderGuard(bool);

impl RecorderGuard {
    #[inline(always)]
    fn enter() -> Option<Self> {
        IN_RECORDER.with(|flag| {
            if flag.get() {
                None
            } else {
                flag.set(true);
                Some(RecorderGuard(true))
            }
        })
    }
}

impl Drop for RecorderGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if self.0 {
            IN_RECORDER.with(|flag| flag.set(false));
        }
    }
}

/// [`ticks`] per second.
pub(super) fn frequency() -> u64 {
    static TICKS: OnceLock<u64> = OnceLock::new();
    *TICKS.get_or_init(|| {
        let mut ticks = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut ticks) };
        ticks.max(1) as u64
    })
}

/// The performance counter: the clock the card's is calibrated against.
pub(crate) fn ticks() -> u64 {
    let mut ticks = 0;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut ticks) };
    ticks as u64
}

pub(super) fn micros(ticks: u64) -> u64 {
    ticks.saturating_mul(1_000_000) / frequency()
}

/// Whether events are recorded now (timed or stall mode).
#[inline(always)]
pub(crate) fn on() -> bool {
    MODE.load(Ordering::Relaxed) != MODE_OFF
}

/// Whether timed mode is recording now (used to gate GPU stamps and stack capture).
#[inline(always)]
pub(crate) fn timed_on() -> bool {
    MODE.load(Ordering::Relaxed) == MODE_TIMED
}

fn current_cpu() -> u16 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() as u16 }
}

pub(super) fn thread() -> u32 {
    thread_local!(static ID: Cell<u32> = const { Cell::new(0) });
    ID.with(|id| {
        if id.get() == 0 {
            // SAFETY: a plain query.
            id.set(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() });
        }
        id.get()
    })
}

/// Records an event of this thread.
pub(super) fn put(kind: Kind, name: &'static str, t: (u64, u64), a: u64, b: u64, stack: u32) {
    put_of(thread(), kind, name, t, a, b, stack);
}

/// Records an event of `thread`.
fn put_of(thread: u32, kind: Kind, name: &'static str, (t0, t1): (u64, u64), a: u64, b: u64, stack: u32) {
    let mode = MODE.load(Ordering::Acquire);
    if mode == MODE_OFF {
        return;
    }
    let Some(_guard) = RecorderGuard::enter() else {
        return;
    };
    let cpu = current_cpu();
    let t1 = t1.max(t0);
    match mode {
        MODE_TIMED => put_timed(Event {
            t0,
            t1,
            a,
            b,
            name,
            thread,
            stack,
            cpu,
            kind,
        }),
        MODE_STALL => {
            ROLLING.try_push(Event {
                t0,
                t1,
                a,
                b,
                name,
                thread,
                stack: 0,
                cpu,
                kind,
            });
        }
        _ => {}
    }
}

fn put_timed(event: Event) {
    let slots = SLOTS.load(Ordering::Acquire);
    if slots.is_null() {
        return;
    }
    let at = NEXT.fetch_add(1, Ordering::Relaxed);
    if at >= EVENTS {
        return;
    }
    // SAFETY: within the buffer, and this place was given to this call alone.
    unsafe {
        let slot = &*slots.add(at);
        (*slot.event.get()).write(event);
        slot.written.store(true, Ordering::Release);
    }
}

/// The caller's stack: its place, plus one. Timed mode only.
fn stack() -> u32 {
    if !timed_on() {
        return 0;
    }
    let stacks = STACK.load(Ordering::Acquire);
    if stacks.is_null() {
        return 0;
    }
    let at = NEXT_STACK.fetch_add(1, Ordering::Relaxed);
    if at >= STACKS {
        return 0;
    }
    let mut frames = [0usize; DEPTH];
    // SAFETY: room for `DEPTH` return addresses; the place was given to this
    // call alone.
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
            1,
            DEPTH as u32,
            frames.as_mut_ptr().cast(),
            std::ptr::null_mut(),
        );
        stacks.add(at).write(frames);
    }
    at as u32 + 1
}

/// Shorter spans of ours are not kept (microseconds).
const SHORTEST: u64 = 5;
/// The stack of a wait or a list call this long is kept (microseconds).
const DEEP: u64 = 50;

/// A span of ours: from where it is made until it is dropped.
pub struct Span {
    name: &'static str,
    /// When it began (0: nothing is recorded).
    began: u64,
}

/// A span named `name`.
#[inline(always)]
pub fn span(name: &'static str) -> Span {
    Span {
        name,
        began: if on() && !in_recorder() { ticks() } else { 0 },
    }
}

impl Span {
    /// The span ends here and another begins.
    #[inline(always)]
    pub fn next(&mut self, name: &'static str) {
        self.close();
        (self.name, self.began) = (name, if on() && !in_recorder() { ticks() } else { 0 });
    }

    /// The span ends here.
    #[inline(always)]
    pub fn end(self) {}

    fn close(&mut self) {
        let began = std::mem::take(&mut self.began);
        if began != 0 {
            let now = ticks();
            if micros(now.saturating_sub(began)) >= SHORTEST {
                put(Kind::Span, self.name, (began, now), 0, 0, 0);
            }
        }
    }
}

impl Drop for Span {
    #[inline(always)]
    fn drop(&mut self) {
        if self.began != 0 {
            self.close();
        }
    }
}

/// List calls closer than this (microseconds) are one event.
const RUN_GAP: u64 = 10;

thread_local! {
    /// The run under way: from, to, calls, ticks inside them.
    static LIST_RUN: Cell<(u64, u64, u64, u64)> = const { Cell::new((0, 0, 0, 0)) };
}

/// The `[BeginAddress, EndAddress)` virtual-address range of the `.pdata`
/// runtime function entry covering `pc`, or `None` when no unwind entry exists.
#[cfg(target_arch = "x86_64")]
fn function_entry_range(pc: u64) -> Option<(u64, u64)> {
    if pc == 0 {
        return None;
    }
    let mut image = 0u64;
    // SAFETY: pure lookup of the `.pdata` runtime function entry covering `pc`.
    let entry = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry(
            pc,
            &mut image,
            std::ptr::null_mut(),
        )
    };
    if entry.is_null() {
        return None;
    }
    // SAFETY: non-null `entry` points into `image`'s `.pdata` directory and
    // holds RVAs relative to `image`.
    let (begin, end) = unsafe { ((*entry).BeginAddress, (*entry).EndAddress) };
    Some((image + u64::from(begin), image + u64::from(end)))
}

#[cfg(not(target_arch = "x86_64"))]
fn function_entry_range(_pc: u64) -> Option<(u64, u64)> {
    None
}

/// Resolves the caller return site for a slow list call from a captured
/// backtrace (`frames[0]` is `called_from_list` itself), using `.pdata`
/// function ranges rather than fixed frame-skip counts:
/// 1. Find the first frame whose call site (`frame - 1`) falls inside any
///    `anchor_ranges` (the `list.rs` entry point and any shared inner/outer
///    wrapper), step past any contiguous boundary frames (e.g. `reset_inner` ->
///    `reset` or `run_external` -> `external` when not inlined), and take the
///    immediate caller frame (`frames[i + 1]`).
/// 2. If no anchor frame appears on the stack (e.g. the entry function was
///    inlined into `thin::translate` or tail-called `recorded_op`), find
///    `recorded_op_range` and take its immediate caller (`frames[i + 1]`).
/// 3. If unwind metadata is absent or no range matches, fall back cleanly
///    without assuming stack depth.
fn resolve_list_caller_in(
    frames: &[u64],
    anchor_ranges: &[Option<(u64, u64)>],
    recorded_op_range: Option<(u64, u64)>,
) -> u64 {
    let in_range = |frame: u64, range: Option<(u64, u64)>| -> bool {
        let Some((start, end)) = range else {
            return false;
        };
        let site = frame.saturating_sub(1);
        site >= start && site < end
    };
    let is_anchor = |frame: u64| anchor_ranges.iter().any(|&r| in_range(frame, r));

    if let Some(mut idx) = frames.iter().position(|&f| is_anchor(f)) {
        while idx + 1 < frames.len() && is_anchor(frames[idx + 1]) {
            idx += 1;
        }
        if let Some(&caller) = frames.get(idx + 1)
            && caller != 0
        {
            return caller;
        }
    }

    if let Some(idx) = frames.iter().position(|&f| in_range(f, recorded_op_range))
        && let Some(&caller) = frames.get(idx + 1)
        && caller != 0
    {
        return caller;
    }

    frames
        .get(3)
        .copied()
        .filter(|&f| f != 0)
        .or_else(|| frames.get(2).copied().filter(|&f| f != 0))
        .or_else(|| frames.get(1).copied().filter(|&f| f != 0))
        .or_else(|| frames.first().copied())
        .unwrap_or(0)
}

/// A command list call (`op`) that took `took` has returned, carrying the
/// list's bound title `pipeline` pointer (`0`: none), the `list.rs` entry
/// `anchors` (`[entry_fn, optional_wrapper_fn]`), and `recorded_op`'s address
/// for structural caller-site resolution on the slow path (`>= DEEP`).
#[inline(never)]
pub(crate) fn called_from_list(
    took: std::time::Duration,
    op: &'static str,
    pipeline: u64,
    anchors: [usize; 2],
    recorded_op: usize,
) {
    if !on() {
        return;
    }
    let inside = (took.as_nanos() as u64).saturating_mul(frequency()) / 1_000_000_000;
    let t1 = ticks();
    let t0 = t1.saturating_sub(inside);
    LIST_RUN.with(|run| {
        let (from, to, calls, sum) = run.get();
        if calls > 0 && micros(t0.saturating_sub(to)) < RUN_GAP {
            run.set((from, t1, calls + 1, sum + inside));
            return;
        }
        if calls > 0 {
            put(Kind::Calls, "list calls", (from, to), calls, sum, 0);
        }
        run.set((t0, t1, 1, inside));
    });
    if micros(inside) >= DEEP {
        // Capture a short stack walk on the stack without touching `STACK`
        // (keeps `Event::stack == 0` in stall mode and never exhausts `STACKS`),
        // then locate the caller structurally via `.pdata` function ranges.
        const WALK: usize = 16;
        let mut raw = [std::ptr::null_mut(); WALK];
        // SAFETY: `raw` is a valid stack buffer for `WALK` frame pointers.
        let count = unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
                0,
                WALK as u32,
                raw.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        } as usize;
        let len = count.min(WALK);
        let mut frames = [0u64; WALK];
        for i in 0..len {
            frames[i] = raw[i] as usize as u64;
        }
        let anchor_ranges = [
            function_entry_range(anchors[0] as u64),
            function_entry_range(anchors[1] as u64),
        ];
        let recorded_op_range = function_entry_range(recorded_op as u64);
        let caller = resolve_list_caller_in(&frames[..len], &anchor_ranges, recorded_op_range);
        let site = if timed_on() { stack() } else { 0 };
        put(Kind::Span, op, (t0, t1), caller, pipeline, site);
    }
}

thread_local! {
    /// What the wait this thread makes now stands for ([`card_wait`]).
    static CARD: Cell<u64> = const { Cell::new(0) };
}

/// While it lives, this thread's waits are for the card.
pub(crate) struct CardWait(());

/// This thread's waits are for the card to reach `fence` (`None`: for its
/// copy queue) until what comes back is dropped.
pub(crate) fn card_wait(fence: Option<u64>) -> CardWait {
    CARD.with(|c| c.set(fence.unwrap_or(COPY_QUEUE)));
    CardWait(())
}

impl Drop for CardWait {
    fn drop(&mut self) {
        CARD.with(|c| c.set(0));
    }
}

/// This thread waited on `object` with `name` since `t0`.
pub(super) fn waited(name: &'static str, object: u64, t0: u64) {
    let t1 = ticks();
    let us = micros(t1.saturating_sub(t0));
    if us >= 2 {
        let stack = if us >= DEEP && timed_on() { stack() } else { 0 };
        put(Kind::Wait, name, (t0, t1), object, CARD.with(Cell::get), stack);
    }
}

/// `object` is about to be signalled.
pub(super) fn woken(name: &'static str, object: u64) {
    let t = ticks();
    put(Kind::Wake, name, (t, t), object, 0, 0);
}

/// A call of the kernel's on `bytes` began at `t0`.
pub(super) fn kernel(name: &'static str, bytes: u64, t0: u64) {
    let t1 = ticks();
    if micros(t1.saturating_sub(t0)) >= 20 {
        put(Kind::Kernel, name, (t0, t1), bytes, 0, 0);
    }
}

/// Lists went to the card between `t0` ([`ticks`]) and now, the value
/// `fence` signalled behind them, with the timestamps at `stamp`.
pub(crate) fn sent(t0: u64, fence: u64, stamp: Option<usize>) {
    if on() {
        put(Kind::Sent, "ExecuteCommandLists", (t0, ticks()), fence, stamp.map_or(0, |s| s as u64 + 1), 0);
    }
}

/// `value` is being stored at `at`, where the title looks for it.
#[inline(always)]
pub(crate) fn told(name: &'static str, at: usize, value: u64) {
    if on() {
        let t = ticks();
        put(Kind::Told, name, (t, t), at as u64, value, 0);
    }
}

/// The title asked the fence at `at` for its value, which is `value`.
#[inline(always)]
pub(crate) fn polled(at: usize, value: u64) {
    if !on() {
        return;
    }
    thread_local! {
        /// The same answer, again and again: fence, value, from, to.
        static SAME: Cell<(usize, u64, u64, u64)> = const { Cell::new((0, 0, 0, 0)) };
    }
    let t = ticks();
    SAME.with(|same| {
        let (fence, was, from, to) = same.get();
        if (fence, was) == (at, value) && micros(t.saturating_sub(to)) < 1000 {
            same.set((at, value, from, t));
            return;
        }
        if fence != 0 && micros(to.saturating_sub(from)) >= 100 {
            put(Kind::Poll, "asks a fence", (from, to), fence as u64, was, 0);
        }
        same.set((at, value, t, t));
    });
}

/// Threads of the title's that submit or present.
static TITLES: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];

/// This thread is one of the title's that submit: what it does is sampled
/// (timed mode only).
#[inline(always)]
pub(crate) fn title_thread() {
    if !timed_on() {
        return;
    }
    let id = thread();
    for place in &TITLES {
        match place.load(Ordering::Relaxed) {
            there if there == id => return,
            0 if place.compare_exchange(0, id, Ordering::Relaxed, Ordering::Relaxed).is_ok() => return,
            _ => {}
        }
    }
}

/// Looks every quarter of a millisecond where the title's submitting threads
/// are, while the recording goes on: what they do outside our calls (a loop
/// on a value in memory has no event of its own).
fn sample() {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, CONTEXT_CONTROL_AMD64, GetThreadContext};
    use windows_sys::Win32::System::Threading::{
        OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SUSPEND_RESUME,
    };
    /// `GetThreadContext` wants a 16-byte aligned context.
    #[repr(C, align(16))]
    struct Aligned(CONTEXT);
    let mut open: Vec<(u32, *mut std::ffi::c_void)> = Vec::new();
    while timed_on() {
        for place in &TITLES {
            let id = place.load(Ordering::Relaxed);
            if id == 0 {
                continue;
            }
            let thread = match open.iter().find(|o| o.0 == id) {
                Some(o) => o.1,
                None => {
                    // SAFETY: a thread of our own process.
                    let handle = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, 0, id) };
                    open.push((id, handle));
                    handle
                }
            };
            if thread.is_null() {
                continue;
            }
            let mut words = [0usize; 64];
            // SAFETY: zeroed is a valid CONTEXT; the thread is another one of
            // this process and runs on before anything here allocates or
            // locks; its stack is read from its pointer to the end of that
            // page alone.
            let at = unsafe {
                let mut context = Aligned(std::mem::zeroed());
                context.0.ContextFlags = CONTEXT_CONTROL_AMD64;
                if SuspendThread(thread) == u32::MAX {
                    continue;
                }
                let known = GetThreadContext(thread, &mut context.0) != 0;
                if known {
                    let sp = context.0.Rsp as usize & !7;
                    let n = ((sp | 0xfff) + 1 - sp) / 8;
                    for (i, word) in words.iter_mut().enumerate().take(n) {
                        *word = (sp as *const usize).add(i).read_volatile();
                    }
                }
                ResumeThread(thread);
                if known { context.0.Rip as usize } else { 0 }
            };
            let t = ticks();
            // What lies near the instruction may be a return address; where
            // the instruction is the system's, all of it may tell something.
            let mut frames = [0usize; DEPTH];
            let near = words.iter().copied().filter(|w| *w != 0 && (at >> 40 == 0x7f || w.abs_diff(at) < 0x1000_0000));
            for (frame, word) in frames.iter_mut().zip(near) {
                *frame = word;
            }
            put_of(id, Kind::Sample, "a sample", (t, t), at as u64, 0, keep(frames));
        }
        let until = ticks() + frequency() / 4000;
        while ticks() < until {
            std::hint::spin_loop();
        }
    }
    for (_, handle) in open {
        // SAFETY: opened above.
        unsafe { CloseHandle(handle) };
    }
}

/// `frames` among the stacks: its place, plus one.
fn keep(frames: [usize; DEPTH]) -> u32 {
    let stacks = STACK.load(Ordering::Acquire);
    let at = NEXT_STACK.fetch_add(1, Ordering::Relaxed);
    if stacks.is_null() || at >= STACKS {
        return 0;
    }
    // SAFETY: the place was given to this call alone.
    unsafe { stacks.add(at).write(frames) };
    at as u32 + 1
}

/// Bounded preallocated ring buffer for stall-triggered rolling traces.
struct RollingInner {
    active: bool,
    capacity: usize,
    events: VecDeque<Event>,
    overwritten: u64,
}

pub(super) struct RollingBuffer {
    active: AtomicBool,
    dropped_contention: AtomicU64,
    inner: Mutex<RollingInner>,
}

/// Detached ownership of a frozen rolling buffer.
pub(super) struct FrozenRing {
    pub(super) events: VecDeque<Event>,
    pub(super) capacity: usize,
    pub(super) overwritten: u64,
    pub(super) dropped_contention: u64,
}

impl RollingBuffer {
    pub(super) const fn new() -> Self {
        RollingBuffer {
            active: AtomicBool::new(false),
            dropped_contention: AtomicU64::new(0),
            inner: Mutex::new(RollingInner {
                active: false,
                capacity: 0,
                events: VecDeque::new(),
                overwritten: 0,
            }),
        }
    }

    /// Preallocates `capacity` entries and activates rolling capture.
    pub(super) fn arm(&self, capacity: usize) {
        let capacity = capacity.max(1);
        let events = VecDeque::with_capacity(capacity);
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.events = events;
        inner.capacity = capacity;
        inner.overwritten = 0;
        inner.active = true;
        self.dropped_contention.store(0, Ordering::Release);
        drop(inner);
        self.active.store(true, Ordering::Release);
    }

    /// Non-blocking producer write: drops and counts contention if locked, and
    /// evicts the oldest event at capacity so `VecDeque` never reallocates.
    pub(super) fn try_push(&self, event: Event) -> bool {
        if !self.active.load(Ordering::Acquire) {
            return false;
        }
        let mut inner = match self.inner.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                if self.active.load(Ordering::Acquire) {
                    self.dropped_contention.fetch_add(1, Ordering::Relaxed);
                }
                return false;
            }
        };
        if !self.active.load(Ordering::Acquire) || !inner.active || inner.capacity == 0 {
            return false;
        }
        if inner.events.len() == inner.capacity {
            inner.events.pop_front();
            inner.overwritten += 1;
        }
        inner.events.push_back(event);
        true
    }

    /// Closes the producer gate without blocking on the ring mutex.
    pub(super) fn stop(&self) {
        self.active.store(false, Ordering::SeqCst);
    }

    /// Best-effort non-blocking cleanup if spawning the background writer fails.
    pub(super) fn try_discard(&self) {
        self.active.store(false, Ordering::SeqCst);
        if let Ok(mut inner) = self.inner.try_lock() {
            inner.active = false;
            inner.events = VecDeque::new();
            inner.capacity = 0;
            inner.overwritten = 0;
        }
    }

    /// Waits for any in-flight producer holding the ring mutex and transfers
    /// ownership of the buffered events out to the caller (run on the writer
    /// thread, off the present path).
    pub(super) fn detach(&self) -> FrozenRing {
        self.active.store(false, Ordering::SeqCst);
        let _guard = RecorderGuard::enter();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.active = false;
        let events = std::mem::take(&mut inner.events);
        let capacity = inner.capacity;
        let overwritten = inner.overwritten;
        inner.capacity = 0;
        inner.overwritten = 0;
        let dropped_contention = self.dropped_contention.load(Ordering::Acquire);
        drop(inner);
        FrozenRing {
            events,
            capacity,
            overwritten,
            dropped_contention,
        }
    }

    #[cfg(test)]
    fn has_event(&self, pred: impl Fn(&Event) -> bool) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.events.iter().rev().any(pred)
    }
}

/// One title-side `frame_ends` boundary in QPC ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PresentMark {
    pub(super) tick: u64,
    pub(super) thread: u32,
    pub(super) cpu: u16,
}

fn frame_event(mark: PresentMark) -> Event {
    Event {
        t0: mark.tick,
        t1: mark.tick,
        a: 0,
        b: 0,
        name: "present",
        thread: mark.thread,
        stack: 0,
        cpu: mark.cpu,
        kind: Kind::Frame,
    }
}

/// The qualifying interval that froze a one-shot stall capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StallTrigger {
    pub(super) start: PresentMark,
    pub(super) end: PresentMark,
    pub(super) threshold_ms: u64,
    pub(super) threshold_ticks: u64,
    pub(super) gap_ticks: u64,
}

/// Metadata describing a finalized one-shot stall capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StallMeta {
    pub(super) trigger: StallTrigger,
    pub(super) capacity: usize,
    pub(super) ring_events_retained: usize,
    pub(super) retained_range: Option<(u64, u64)>,
    pub(super) start_boundary_preserved: bool,
    pub(super) overwritten: u64,
    pub(super) dropped_contention: u64,
    pub(super) trimmed_after_cutoff: u64,
}

/// Finalized stall capture ready for report generation on the writer thread.
pub(super) struct StallData {
    pub(super) events: Vec<Event>,
    pub(super) meta: StallMeta,
}

/// Applies the trigger cutoff (`t0 <= trigger.end.tick && t1 <= trigger.end.tick`),
/// computes retained ring coverage before boundary re-injection, and guarantees
/// both delimiting `Kind::Frame` markers reach the report.
pub(super) fn finalize_stall(frozen: FrozenRing, trigger: StallTrigger) -> StallData {
    let cutoff = trigger.end.tick;
    let mut events = Vec::with_capacity(frozen.events.len() + 2);
    let mut trimmed_after_cutoff = 0u64;
    let mut retained_min = u64::MAX;
    let mut retained_max = 0u64;
    let mut has_start = false;
    let mut has_end = false;

    for event in frozen.events {
        if event.t0 > cutoff || event.t1 > cutoff {
            trimmed_after_cutoff += 1;
            continue;
        }
        retained_min = retained_min.min(event.t0);
        retained_max = retained_max.max(event.t1);
        if event.kind == Kind::Frame
            && event.t1 == trigger.start.tick
            && event.thread == trigger.start.thread
        {
            has_start = true;
        }
        if event.kind == Kind::Frame
            && event.t1 == trigger.end.tick
            && event.thread == trigger.end.thread
        {
            has_end = true;
        }
        events.push(event);
    }

    let ring_events_retained = events.len();
    let retained_range = (ring_events_retained > 0).then_some((retained_min, retained_max));
    let start_boundary_preserved = !has_start;
    if start_boundary_preserved {
        events.push(frame_event(trigger.start));
    }
    if !has_end {
        events.push(frame_event(trigger.end));
    }

    StallData {
        events,
        meta: StallMeta {
            trigger,
            capacity: frozen.capacity,
            ring_events_retained,
            retained_range,
            start_boundary_preserved,
            overwritten: frozen.overwritten,
            dropped_contention: frozen.dropped_contention,
            trimmed_after_cutoff,
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StallPhase {
    WaitingToArm,
    Armed { last: PresentMark },
    Stopped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StallAction {
    Ignored,
    Arm { baseline: PresentMark },
    Continue { mark: PresentMark },
    Trigger(StallTrigger),
}

/// Pure QPC-driven state machine for stall arming and one-shot triggering.
struct StallDetector {
    phase: StallPhase,
    started_ticks: u64,
    arm_after_ticks: u64,
    threshold_ms: u64,
    threshold_ticks: u64,
}

impl StallDetector {
    fn new(
        started_ticks: u64,
        arm_after_ticks: u64,
        threshold_ms: u64,
        threshold_ticks: u64,
    ) -> Self {
        StallDetector {
            phase: StallPhase::WaitingToArm,
            started_ticks,
            arm_after_ticks,
            threshold_ms,
            threshold_ticks,
        }
    }

    fn on_present(&mut self, mark: PresentMark) -> StallAction {
        match self.phase {
            StallPhase::WaitingToArm => {
                if mark.tick.saturating_sub(self.started_ticks) < self.arm_after_ticks {
                    return StallAction::Ignored;
                }
                self.phase = StallPhase::Armed { last: mark };
                StallAction::Arm { baseline: mark }
            }
            StallPhase::Armed { last } => {
                let gap = mark.tick.saturating_sub(last.tick);
                if gap >= self.threshold_ticks {
                    self.phase = StallPhase::Stopped;
                    StallAction::Trigger(StallTrigger {
                        start: last,
                        end: mark,
                        threshold_ms: self.threshold_ms,
                        threshold_ticks: self.threshold_ticks,
                        gap_ticks: gap,
                    })
                } else {
                    // Keep the baseline monotonic so out-of-order ticks cannot
                    // synthesize a false gap on the following present.
                    if mark.tick >= last.tick {
                        self.phase = StallPhase::Armed { last: mark };
                    }
                    StallAction::Continue { mark }
                }
            }
            StallPhase::Stopped => StallAction::Ignored,
        }
    }
}

/// Sibling `.txt` summary path for a Chrome trace `.json` output path.
pub(super) fn summary_path(file: &Path) -> PathBuf {
    file.with_extension("txt")
}

/// Case-folded Windows path key (preserving unpaired UTF-16 surrogates and
/// trimming Win32 trailing dots/spaces on non-verbatim paths) to detect whether
/// two output paths alias.
fn windows_alias_key(path: &Path) -> Vec<Result<char, u16>> {
    use std::os::windows::ffi::OsStrExt;
    let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    let verbatim = wide.starts_with(&[b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16]);
    let mut key = Vec::with_capacity(wide.len());
    for decoded in std::char::decode_utf16(wide) {
        match decoded {
            Ok('/') => key.push(Ok('\\')),
            Ok(c) => {
                for lower in c.to_lowercase() {
                    key.push(Ok(lower));
                }
            }
            Err(surrogate) => key.push(Err(surrogate.unpaired_surrogate())),
        }
    }
    if !verbatim {
        while matches!(key.last(), Some(Ok(' ' | '.'))) {
            key.pop();
        }
    }
    key
}

fn paths_alias_windows(a: &Path, b: &Path) -> bool {
    windows_alias_key(a) == windows_alias_key(b)
}

fn validate_stall_output_path(raw: &OsStr) -> Result<PathBuf, &'static str> {
    use std::os::windows::ffi::OsStrExt;
    if raw.is_empty() {
        return Err("LEONIDA_TIMELINE is empty");
    }
    let wide: Vec<u16> = raw.encode_wide().collect();
    if matches!(wide.last().copied(), Some(c) if c == b'/' as u16 || c == b'\\' as u16) {
        return Err("LEONIDA_TIMELINE must name a file, not a directory");
    }
    if raw.to_string_lossy().trim().is_empty() {
        return Err("LEONIDA_TIMELINE is blank");
    }
    let path = PathBuf::from(raw);
    let Some(file_name) = path.file_name() else {
        return Err("LEONIDA_TIMELINE must include a file name");
    };
    if file_name
        .to_string_lossy()
        .trim_end_matches([' ', '.'])
        .is_empty()
    {
        return Err("LEONIDA_TIMELINE has an invalid Windows file name");
    }
    let has_json_ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
    if !has_json_ext {
        return Err("LEONIDA_TIMELINE must end with a .json extension in stall mode");
    }
    let valid_stem = path
        .file_stem()
        .map(|s| s.to_string_lossy())
        .is_some_and(|s| !s.trim().is_empty());
    if !valid_stem {
        return Err("LEONIDA_TIMELINE must include a file name before .json");
    }
    let beside = summary_path(&path);
    if paths_alias_windows(&path, &beside) {
        return Err("LEONIDA_TIMELINE would alias its sibling .txt summary path");
    }
    Ok(path)
}

fn ms_to_ticks_ceil(ms: u64, freq: u64) -> Option<u64> {
    if ms == 0 || freq == 0 {
        return None;
    }
    let ticks = u128::from(ms)
        .checked_mul(u128::from(freq))?
        .div_ceil(1_000);
    u64::try_from(ticks).ok()
}

fn secs_to_ticks_ceil(secs: f64, freq: u64) -> Option<u64> {
    if !secs.is_finite() || secs < 0.0 || freq == 0 {
        return None;
    }
    let ticks = (secs * freq as f64).ceil();
    // 2^64 in f64 is exact (18446744073709551616.0); anything >= 2^64 overflows u64.
    const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;
    if !ticks.is_finite() || ticks < 0.0 || ticks >= TWO_POW_64 {
        return None;
    }
    Some(ticks as u64)
}

/// Inputs read from the environment (passed explicitly in tests).
struct EnvInputs<'a> {
    timeline: Option<&'a OsStr>,
    at: Option<&'a OsStr>,
    frames: Option<&'a OsStr>,
    stall_ms: Option<&'a OsStr>,
}

/// Timed capture configuration.
#[derive(Debug, PartialEq)]
struct TimedConfig {
    file: PathBuf,
    /// Seconds after which a recording begins, for each.
    after: Vec<f64>,
    frames: u64,
    started: Instant,
}

/// Stall-triggered capture configuration.
#[derive(Debug, PartialEq)]
struct StallConfig {
    file: PathBuf,
    threshold_ms: u64,
    threshold_ticks: u64,
    arm_after_secs: f64,
    arm_after_ticks: u64,
    started_ticks: u64,
}

/// What was asked for.
#[derive(Debug, PartialEq)]
enum Asked {
    Timed(TimedConfig),
    Stall(StallConfig),
}

/// `<from s>[+<from s>..],<frames>,<file>`, or a file alone.
fn parse(text: &str) -> (Option<(Vec<f64>, u64)>, &str) {
    let mut parts = text.splitn(3, ',');
    let three = (parts.next(), parts.next(), parts.next());
    if let (Some(from), Some(frames), Some(file)) = three
        && let Ok(from) = from.split('+').map(|f| f.trim().parse::<f64>()).collect::<Result<Vec<f64>, _>>()
        && let Ok(frames) = frames.trim().parse::<u64>()
    {
        return (Some((from, frames)), file);
    }
    (None, text)
}

fn parse_config(
    inputs: EnvInputs<'_>,
    freq: u64,
    started: Instant,
    started_ticks: u64,
) -> Result<Option<Asked>, String> {
    if let Some(raw_stall) = inputs.stall_ms {
        let stall_text = raw_stall
            .to_str()
            .ok_or_else(|| "LEONIDA_TIMELINE_STALL_MS is not valid UTF-8".to_string())?
            .trim();
        if stall_text.is_empty() || !stall_text.bytes().all(|b| b.is_ascii_digit()) {
            return Err(
                "LEONIDA_TIMELINE_STALL_MS must be a positive whole number of milliseconds".into(),
            );
        }
        let threshold_ms = stall_text
            .parse::<u64>()
            .map_err(|_| "LEONIDA_TIMELINE_STALL_MS overflows u64".to_string())?;
        if threshold_ms == 0 {
            return Err("LEONIDA_TIMELINE_STALL_MS must be greater than zero".into());
        }
        let threshold_ticks = ms_to_ticks_ceil(threshold_ms, freq)
            .ok_or_else(|| "LEONIDA_TIMELINE_STALL_MS overflows QPC tick range".to_string())?;

        let raw_file = inputs.timeline.ok_or_else(|| {
            "LEONIDA_TIMELINE must be set alongside LEONIDA_TIMELINE_STALL_MS".to_string()
        })?;
        let file = validate_stall_output_path(raw_file).map_err(str::to_string)?;

        let arm_after_secs = match inputs.at {
            None => 60.0,
            Some(raw_at) => {
                let at_text = raw_at
                    .to_str()
                    .ok_or_else(|| "LEONIDA_TIMELINE_AT is not valid UTF-8".to_string())?
                    .trim();
                if at_text.is_empty() || at_text.starts_with('-') {
                    return Err(
                        "LEONIDA_TIMELINE_AT must be a finite nonnegative number of seconds".into(),
                    );
                }
                let secs = at_text
                    .parse::<f64>()
                    .map_err(|_| "LEONIDA_TIMELINE_AT is not a valid number".to_string())?;
                if !secs.is_finite() || secs < 0.0 {
                    return Err(
                        "LEONIDA_TIMELINE_AT must be a finite nonnegative number of seconds".into(),
                    );
                }
                secs
            }
        };
        let arm_after_ticks = secs_to_ticks_ceil(arm_after_secs, freq)
            .ok_or_else(|| "LEONIDA_TIMELINE_AT overflows QPC tick range".to_string())?;

        return Ok(Some(Asked::Stall(StallConfig {
            file,
            threshold_ms,
            threshold_ticks,
            arm_after_secs,
            arm_after_ticks,
            started_ticks,
        })));
    }

    let Some(file_os) = inputs.timeline.filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let number = |raw: Option<&OsStr>| {
        raw.and_then(|v| v.to_str())
            .and_then(|v| v.trim().parse::<f64>().ok())
    };
    let text = file_os.to_string_lossy();
    let (when, parsed_file) = parse(&text);
    let file = match when {
        Some(_) => PathBuf::from(parsed_file),
        None => PathBuf::from(file_os),
    };
    let (after, frames) = when.unwrap_or_else(|| {
        (
            vec![number(inputs.at).unwrap_or(60.0)],
            number(inputs.frames).map_or(3, |n| n as u64),
        )
    });
    Ok(Some(Asked::Timed(TimedConfig {
        file,
        after,
        frames: frames.clamp(1, 60),
        started,
    })))
}

/// The variables, read once (before the title runs: its imports are bound
/// by them).
fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED
        .get_or_init(|| {
            let timeline: Option<OsString> = std::env::var_os("LEONIDA_TIMELINE");
            let at: Option<OsString> = std::env::var_os("LEONIDA_TIMELINE_AT");
            let frames: Option<OsString> = std::env::var_os("LEONIDA_TIMELINE_FRAMES");
            let stall_ms: Option<OsString> = std::env::var_os("LEONIDA_TIMELINE_STALL_MS");
            let inputs = EnvInputs {
                timeline: timeline.as_deref(),
                at: at.as_deref(),
                frames: frames.as_deref(),
                stall_ms: stall_ms.as_deref(),
            };
            match parse_config(inputs, frequency(), Instant::now(), ticks()) {
                Ok(asked) => asked,
                Err(reason) => {
                    tracing::warn!(
                        reason,
                        "invalid stall timeline configuration; timeline disabled"
                    );
                    None
                }
            }
        })
        .as_ref()
}

/// Whether a timeline was asked for.
pub(super) fn wanted() -> bool {
    asked().is_some()
}

/// Where the timed recording is.
struct Stage {
    ready: bool,
    began: bool,
    frames: u64,
    /// Recordings made, and whether one is being written.
    made: usize,
    writing: bool,
    before: Option<super::report::Threads>,
}

/// The title's present came back.
pub(crate) fn presented() {
    match asked() {
        Some(Asked::Timed(cfg)) => presented_timed(cfg),
        Some(Asked::Stall(cfg)) => presented_stall(cfg),
        None => {}
    }
}

fn presented_timed(asked: &TimedConfig) {
    static STAGE: Mutex<Stage> = Mutex::new(Stage {
        ready: false,
        began: false,
        frames: 0,
        made: 0,
        writing: false,
        before: None,
    });
    let mut stage = STAGE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(&after) = asked.after.get(stage.made) else {
        return;
    };
    if stage.writing || asked.started.elapsed().as_secs_f64() < after {
        return;
    }
    if !stage.ready {
        // The buffers, the card's lists and the threads' clocks take a
        // while: the recording begins two frames later.
        stage.ready = true;
        make_room();
        crate::host::timeline_ready();
        return;
    }
    if !stage.began {
        stage.began = true;
        stage.before = Some(super::report::Threads::now());
        tracing::info!(file = %asked.file.display(), frames = asked.frames, "the timeline begins (LEONIDA_TIMELINE)");
        begin();
        if std::thread::Builder::new().name("leonida-sample".into()).spawn(sample).is_err() {
            tracing::warn!("the timeline is without samples of the title's threads");
        }
        frame();
        return;
    }
    frame();
    stage.frames += 1;
    if stage.frames < asked.frames {
        return;
    }
    stage.writing = true;
    let before = stage.before.take().unwrap_or_default();
    // Several recordings: a file each.
    let file = match asked.after.len() {
        1 => asked.file.clone(),
        _ => {
            let end = asked.file.extension().map_or("json".into(), |e| e.to_string_lossy().into_owned());
            asked.file.with_extension(format!("{after:.0}.{end}"))
        }
    };
    drop(stage);
    let write = move || {
        let after = super::report::Threads::now();
        // The spans under way at the last present end first.
        std::thread::sleep(std::time::Duration::from_millis(250));
        let data = end();
        super::report::write(&file, data, &before, &after, crate::host::timeline_stamps());
        crate::host::timeline_restart();
        let mut stage = STAGE.lock().unwrap_or_else(|e| e.into_inner());
        (stage.began, stage.frames, stage.writing) = (false, 0, false);
        stage.made += 1;
    };
    if std::thread::Builder::new().name("leonida-timeline".into()).spawn(write).is_err() {
        tracing::warn!("no thread to write the timeline");
    }
}

#[allow(clippy::too_many_arguments)]
fn step_stall_present(
    done: &AtomicBool,
    detector_lock: &Mutex<Option<StallDetector>>,
    rolling: &RollingBuffer,
    cfg: &StallConfig,
    capacity: usize,
    mark: PresentMark,
    on_mode_change: impl FnOnce(u8),
    spawn_writer: impl FnOnce(PathBuf, StallTrigger) -> std::io::Result<()>,
) -> StallAction {
    if done.load(Ordering::Relaxed) {
        return StallAction::Ignored;
    }
    let Some(_guard) = RecorderGuard::enter() else {
        return StallAction::Ignored;
    };
    let mut state = detector_lock.lock().unwrap_or_else(|e| e.into_inner());
    let detector = state.get_or_insert_with(|| {
        StallDetector::new(
            cfg.started_ticks,
            cfg.arm_after_ticks,
            cfg.threshold_ms,
            cfg.threshold_ticks,
        )
    });
    let action = detector.on_present(mark);
    match action {
        StallAction::Ignored => {}
        StallAction::Arm { baseline } => {
            rolling.arm(capacity);
            rolling.try_push(frame_event(baseline));
            tracing::info!(
                file = %cfg.file.display(),
                threshold_ms = cfg.threshold_ms,
                arm_after_secs = cfg.arm_after_secs,
                capacity,
                "the stall timeline is armed (LEONIDA_TIMELINE_STALL_MS)"
            );
            on_mode_change(MODE_STALL);
        }
        StallAction::Continue { mark } => {
            drop(state);
            rolling.try_push(frame_event(mark));
        }
        StallAction::Trigger(trigger) => {
            // Close the producer gate immediately without taking the ring mutex
            // on the recovery present path; the background writer thread detaches
            // the buffer once any in-flight producer releases the ring lock.
            done.store(true, Ordering::Release);
            on_mode_change(MODE_OFF);
            rolling.stop();
            drop(state);
            if let Err(error) = spawn_writer(cfg.file.clone(), trigger) {
                rolling.try_discard();
                tracing::warn!(%error, file = %cfg.file.display(), "no thread to write the stall timeline");
            }
        }
    }
    action
}

fn presented_stall(cfg: &StallConfig) {
    if STALL_DONE.load(Ordering::Relaxed) {
        return;
    }
    static DETECTOR: Mutex<Option<StallDetector>> = Mutex::new(None);
    let mark = PresentMark {
        tick: ticks(),
        thread: thread(),
        cpu: current_cpu(),
    };
    let _ = step_stall_present(
        &STALL_DONE,
        &DETECTOR,
        &ROLLING,
        cfg,
        ROLLING_CAPACITY,
        mark,
        |mode| MODE.store(mode, Ordering::SeqCst),
        |file, trigger| {
            let write = move || {
                let frozen = ROLLING.detach();
                let data = finalize_stall(frozen, trigger);
                let threads = super::report::Threads::now();
                super::report::write_stall(&file, data, &threads);
            };
            std::thread::Builder::new()
                .name("leonida-stall-timeline".into())
                .spawn(write)
                .map(|_| ())
        },
    );
}

/// A frame ends now.
pub(super) fn frame() {
    let t = ticks();
    put(Kind::Frame, "present", (t, t), 0, 0, 0);
}

/// Makes the buffers (kept for good: a thread may be about to write).
pub(super) fn make_room() {
    if !SLOTS.load(Ordering::Acquire).is_null() {
        return;
    }
    fn zeroed<T>(n: usize) -> *mut T {
        let layout = std::alloc::Layout::array::<T>(n).expect("a small number");
        // SAFETY: not of no size.
        unsafe { std::alloc::alloc_zeroed(layout) }.cast()
    }
    STACK.store(zeroed(STACKS), Ordering::Release);
    SLOTS.store(zeroed(EVENTS), Ordering::Release);
}

/// Timed recording starts.
pub(super) fn begin() {
    MODE.store(MODE_TIMED, Ordering::SeqCst);
}

/// What was recorded, in no order.
pub(super) struct Data {
    pub(super) events: Vec<Event>,
    pub(super) stacks: Vec<[usize; DEPTH]>,
    /// Events there was no room for.
    pub(super) lost: usize,
}

/// Timed recording ends.
pub(super) fn end() -> Data {
    MODE.store(MODE_OFF, Ordering::SeqCst);
    // Those about to write do.
    std::thread::sleep(std::time::Duration::from_millis(20));
    let taken = NEXT.load(Ordering::SeqCst);
    TITLES.iter().for_each(|t| t.store(0, Ordering::SeqCst));
    let slots = SLOTS.load(Ordering::Acquire);
    let mut events = Vec::with_capacity(taken.min(EVENTS));
    for at in 0..taken.min(EVENTS) {
        // SAFETY: within the buffer; a written place is never written again.
        unsafe {
            let slot = &*slots.add(at);
            if slot.written.load(Ordering::Acquire) {
                events.push((*slot.event.get()).assume_init());
                slot.written.store(false, Ordering::Release);
            }
        }
    }
    NEXT.store(0, Ordering::SeqCst);
    let count = NEXT_STACK.swap(0, Ordering::SeqCst).min(STACKS);
    // SAFETY: that many were given out; each was written before the event
    // that names it.
    let stacks = unsafe { std::slice::from_raw_parts(STACK.load(Ordering::Acquire), count) }.to_vec();
    Data {
        events,
        stacks,
        lost: taken.saturating_sub(EVENTS),
    }
}

#[cfg(test)]
pub(super) static TEST_GLOBAL_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(super) struct GlobalStallGuard {
    active: bool,
}

#[cfg(test)]
impl GlobalStallGuard {
    pub(super) fn start(capacity: usize) -> Self {
        ROLLING.arm(capacity);
        MODE.store(MODE_STALL, Ordering::SeqCst);
        GlobalStallGuard { active: true }
    }

    pub(super) fn freeze(mut self) -> FrozenRing {
        self.active = false;
        MODE.store(MODE_OFF, Ordering::SeqCst);
        ROLLING.detach()
    }
}

#[cfg(test)]
impl Drop for GlobalStallGuard {
    fn drop(&mut self) {
        if self.active {
            MODE.store(MODE_OFF, Ordering::SeqCst);
            let _ = ROLLING.detach();
        }
    }
}

/// Objects threads stand at now, by a hash of theirs: releases of a lock
/// nobody waits for are not recorded.
static STOOD_AT: [AtomicU32; 4096] = [const { AtomicU32::new(0) }; 4096];

fn place(object: u64) -> &'static AtomicU32 {
    &STOOD_AT[(object.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52) as usize]
}

/// This thread is about to wait for `object`, until what comes back is
/// dropped.
pub(super) fn standing(object: u64) -> Standing {
    place(object).fetch_add(1, Ordering::SeqCst);
    Standing(object)
}

/// See [`standing`].
pub(super) struct Standing(u64);

impl Drop for Standing {
    fn drop(&mut self) {
        place(self.0).fetch_sub(1, Ordering::SeqCst);
    }
}

/// Whether a thread may wait for `object`.
pub(super) fn stood_at(object: u64) -> bool {
    place(object).load(Ordering::SeqCst) != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier, Condvar};

    fn test_event(
        kind: Kind,
        name: &'static str,
        thread: u32,
        t0: u64,
        t1: u64,
        a: u64,
        b: u64,
    ) -> Event {
        Event {
            t0,
            t1,
            a,
            b,
            name,
            thread,
            stack: 0,
            cpu: 0,
            kind,
        }
    }

    fn os(s: &str) -> &OsStr {
        OsStr::new(s)
    }

    #[test]
    fn a_timeline_is_asked_for_by_seconds_frames_and_a_file() {
        assert_eq!(parse("120,20,D:/a.json"), (Some((vec![120.0], 20)), "D:/a.json"));
        assert_eq!(parse("120+130.5,20,D:/a,b.json"), (Some((vec![120.0, 130.5], 20)), "D:/a,b.json"));
        assert_eq!(parse("D:/a,1,2.json"), (None, "D:/a,1,2.json"));
        assert_eq!(parse("D:/a.json"), (None, "D:/a.json"));
    }

    #[test]
    fn config_parsing_covers_unset_timed_and_valid_stall_modes() {
        let now = Instant::now();
        let freq = 10_000_000;

        // Unset -> disabled.
        let none = parse_config(
            EnvInputs {
                timeline: None,
                at: None,
                frames: None,
                stall_ms: None,
            },
            freq,
            now,
            1_000,
        )
        .unwrap();
        assert_eq!(none, None);

        // Existing timed mode: defaults and compact syntax preserved when stall_ms is absent.
        let timed_default = parse_config(
            EnvInputs {
                timeline: Some(os(r"C:\traces\timed.json")),
                at: None,
                frames: None,
                stall_ms: None,
            },
            freq,
            now,
            1_000,
        )
        .unwrap();
        assert_eq!(
            timed_default,
            Some(Asked::Timed(TimedConfig {
                file: PathBuf::from(r"C:\traces\timed.json"),
                after: vec![60.0],
                frames: 3,
                started: now,
            }))
        );

        let timed_compact = parse_config(
            EnvInputs {
                timeline: Some(os("120+130.5,20,D:/a,b.json")),
                at: Some(os("5")),
                frames: Some(os("1")),
                stall_ms: None,
            },
            freq,
            now,
            1_000,
        )
        .unwrap();
        assert_eq!(
            timed_compact,
            Some(Asked::Timed(TimedConfig {
                file: PathBuf::from("D:/a,b.json"),
                after: vec![120.0, 130.5],
                frames: 20,
                started: now,
            }))
        );

        // Valid stall mode: plain path with spaces, commas and Unicode; default 60s warm-up;
        // LEONIDA_TIMELINE_FRAMES ignored in stall mode.
        let unicode_path = r"C:\Users\demo\my traces\120,20,stall 日本語 01.json";
        let stall_default = parse_config(
            EnvInputs {
                timeline: Some(os(unicode_path)),
                at: None,
                frames: Some(os("99")),
                stall_ms: Some(os("250")),
            },
            freq,
            now,
            5_000,
        )
        .unwrap();
        assert_eq!(
            stall_default,
            Some(Asked::Stall(StallConfig {
                file: PathBuf::from(unicode_path),
                threshold_ms: 250,
                threshold_ticks: 2_500_000,
                arm_after_secs: 60.0,
                arm_after_ticks: 600_000_000,
                started_ticks: 5_000,
            }))
        );

        // Immediate arming with LEONIDA_TIMELINE_AT=0, uppercase .JSON extension,
        // and non-multiple-of-1000 frequency rounding up.
        let stall_zero = parse_config(
            EnvInputs {
                timeline: Some(os("stall-01.JSON")),
                at: Some(os("0")),
                frames: None,
                stall_ms: Some(os("250")),
            },
            1_003,
            now,
            42,
        )
        .unwrap();
        assert_eq!(
            stall_zero,
            Some(Asked::Stall(StallConfig {
                file: PathBuf::from("stall-01.JSON"),
                threshold_ms: 250,
                threshold_ticks: 251, // ceil(250 * 1003 / 1000)
                arm_after_secs: 0.0,
                arm_after_ticks: 0,
                started_ticks: 42,
            }))
        );
    }

    #[test]
    fn config_parsing_rejects_invalid_stall_settings_and_txt_aliases() {
        let now = Instant::now();
        let freq = 10_000_000;

        let invalid_cases: &[(&str, Option<&str>, Option<&str>, &str)] = &[
            ("missing output path", None, None, "250"),
            ("empty output path", Some(""), None, "250"),
            ("blank output path", Some("   "), None, "250"),
            ("trailing slash directory", Some(r"C:\traces\"), None, "250"),
            ("dot directory", Some("."), None, "250"),
            ("parent directory", Some(".."), None, "250"),
            (
                "missing json extension",
                Some(r"C:\traces\stall"),
                None,
                "250",
            ),
            (
                "non-json extension",
                Some(r"C:\traces\stall.trace"),
                None,
                "250",
            ),
            (
                "dotfile json without stem",
                Some(r"C:\traces\.json"),
                None,
                "250",
            ),
            (
                "blank stem before json",
                Some(r"C:\traces\   .json"),
                None,
                "250",
            ),
            (
                "trailing space after json",
                Some(r"C:\traces\stall.json "),
                None,
                "250",
            ),
            (
                "trailing dot after json",
                Some(r"C:\traces\stall.json."),
                None,
                "250",
            ),
            (
                "sibling txt alias lowercase",
                Some(r"C:\traces\stall.txt"),
                None,
                "250",
            ),
            (
                "sibling txt alias uppercase",
                Some(r"C:\traces\stall.TXT"),
                None,
                "250",
            ),
            (
                "sibling txt alias trailing space",
                Some(r"C:\traces\stall.txt "),
                None,
                "250",
            ),
            ("zero threshold", Some("stall.json"), None, "0"),
            ("empty threshold", Some("stall.json"), None, ""),
            ("negative threshold", Some("stall.json"), None, "-10"),
            ("plus-prefixed threshold", Some("stall.json"), None, "+250"),
            ("fractional threshold", Some("stall.json"), None, "250.5"),
            ("malformed threshold", Some("stall.json"), None, "250ms"),
            (
                "u64 parse overflow threshold",
                Some("stall.json"),
                None,
                "99999999999999999999999999",
            ),
            (
                "tick conversion overflow threshold",
                Some("stall.json"),
                None,
                "18446744073709551615",
            ),
            ("negative warmup", Some("stall.json"), Some("-1"), "250"),
            (
                "negative zero warmup",
                Some("stall.json"),
                Some("-0.0"),
                "250",
            ),
            ("empty warmup", Some("stall.json"), Some(""), "250"),
            ("nan warmup", Some("stall.json"), Some("NaN"), "250"),
            ("inf warmup", Some("stall.json"), Some("inf"), "250"),
            ("malformed warmup", Some("stall.json"), Some("90s"), "250"),
            (
                "overflowing warmup",
                Some("stall.json"),
                Some("1e300"),
                "250",
            ),
        ];

        for &(label, timeline, at, stall_ms) in invalid_cases {
            let result = parse_config(
                EnvInputs {
                    timeline: timeline.map(os),
                    at: at.map(os),
                    frames: None,
                    stall_ms: Some(os(stall_ms)),
                },
                freq,
                now,
                0,
            );
            assert!(
                result.is_err(),
                "expected invalid stall config for case: {label}"
            );
        }
    }

    #[test]
    fn detector_handles_warmup_thresholds_monotonicity_and_one_shot() {
        let mark = |tick, thread| PresentMark {
            tick,
            thread,
            cpu: 1,
        };

        // Warm-up of 100 ticks starting at tick 1000; threshold 250 ticks.
        let mut detector = StallDetector::new(1000, 100, 250, 250);
        // Before warm-up boundary: ignored, does not set baseline.
        assert_eq!(detector.on_present(mark(1050, 10)), StallAction::Ignored);
        assert_eq!(detector.on_present(mark(1099, 10)), StallAction::Ignored);
        // At exact warm-up boundary: arms and sets baseline to 1100.
        assert_eq!(
            detector.on_present(mark(1100, 10)),
            StallAction::Arm {
                baseline: mark(1100, 10)
            }
        );
        // Below threshold (249 < 250): continues and advances baseline to 1349.
        assert_eq!(
            detector.on_present(mark(1349, 10)),
            StallAction::Continue {
                mark: mark(1349, 10)
            }
        );
        // Equal tick (gap = 0): continues, no trigger.
        assert_eq!(
            detector.on_present(mark(1349, 10)),
            StallAction::Continue {
                mark: mark(1349, 10)
            }
        );
        // Out-of-order tick (1200 < 1349): no wraparound huge gap, baseline stays at 1349.
        assert_eq!(
            detector.on_present(mark(1200, 10)),
            StallAction::Continue {
                mark: mark(1200, 10)
            }
        );
        // Next tick at 1500: gap is 1500 - 1349 = 151 < 250 (not 1500 - 1200 = 300!).
        assert_eq!(
            detector.on_present(mark(1500, 10)),
            StallAction::Continue {
                mark: mark(1500, 10)
            }
        );
        // Exactly at threshold (1750 - 1500 = 250 >= 250, inclusive): triggers once!
        assert_eq!(
            detector.on_present(mark(1750, 20)),
            StallAction::Trigger(StallTrigger {
                start: mark(1500, 10),
                end: mark(1750, 20),
                threshold_ms: 250,
                threshold_ticks: 250,
                gap_ticks: 250,
            })
        );
        // No second trigger after stopping.
        assert_eq!(detector.on_present(mark(5000, 20)), StallAction::Ignored);

        // Zero warm-up arms immediately on the first observed present; above threshold triggers.
        let mut immediate = StallDetector::new(1000, 0, 100, 100);
        assert_eq!(
            immediate.on_present(mark(1000, 7)),
            StallAction::Arm {
                baseline: mark(1000, 7)
            }
        );
        assert_eq!(
            immediate.on_present(mark(1180, 7)),
            StallAction::Trigger(StallTrigger {
                start: mark(1000, 7),
                end: mark(1180, 7),
                threshold_ms: 100,
                threshold_ticks: 100,
                gap_ticks: 180,
            })
        );
        assert_eq!(immediate.on_present(mark(9000, 7)), StallAction::Ignored);
    }

    #[test]
    fn rolling_buffer_enforces_bounds_wrapping_and_preserves_evicted_boundaries() {
        let ring = RollingBuffer::new();
        ring.arm(4);
        let initial_cap = ring.inner.lock().unwrap().events.capacity();
        assert!(initial_cap >= 4);

        let start = PresentMark {
            tick: 100,
            thread: 1,
            cpu: 0,
        };
        let end = PresentMark {
            tick: 500,
            thread: 1,
            cpu: 0,
        };
        assert!(ring.try_push(frame_event(start)));
        // Push out-of-order producer timestamps to force wrapping and evict `start`.
        assert!(ring.try_push(test_event(Kind::Span, "s1", 2, 180, 190, 0, 0)));
        assert!(ring.try_push(test_event(Kind::Span, "s2", 2, 150, 160, 0, 0)));
        assert!(ring.try_push(test_event(
            Kind::Wait,
            "WaitOnAddress",
            1,
            210,
            260,
            0xaa,
            0
        )));
        assert!(ring.try_push(test_event(
            Kind::Wake,
            "WakeByAddressSingle",
            3,
            255,
            255,
            0xaa,
            0
        )));
        assert!(ring.try_push(test_event(
            Kind::Sent,
            "ExecuteCommandLists",
            4,
            300,
            310,
            42,
            0
        )));

        // Capacity never grew during wrapping.
        assert_eq!(ring.inner.lock().unwrap().events.capacity(), initial_cap);
        assert_eq!(ring.inner.lock().unwrap().events.len(), 4);

        let frozen = ring.detach();
        assert_eq!(frozen.events.len(), 4);
        assert_eq!(frozen.overwritten, 2);
        assert_eq!(frozen.dropped_contention, 0);

        let trigger = StallTrigger {
            start,
            end,
            threshold_ms: 250,
            threshold_ticks: 250,
            gap_ticks: 400,
        };
        let finalized = finalize_stall(frozen, trigger);
        assert_eq!(finalized.meta.ring_events_retained, 4);
        assert_eq!(finalized.meta.retained_range, Some((150, 310)));
        assert!(finalized.meta.start_boundary_preserved);
        assert_eq!(finalized.meta.overwritten, 2);
        assert_eq!(finalized.meta.dropped_contention, 0);
        // Both trigger boundaries are guaranteed present in the finalized event list.
        let frames: Vec<(u64, u32)> = finalized
            .events
            .iter()
            .filter(|e| e.kind == Kind::Frame)
            .map(|e| (e.t1, e.thread))
            .collect();
        assert!(frames.contains(&(100, 1)), "{frames:?}");
        assert!(frames.contains(&(500, 1)), "{frames:?}");
        assert_eq!(finalized.events.len(), 6);
    }

    #[test]
    fn rolling_buffer_drops_on_contention_without_blocking_and_handles_freeze_race() {
        // Part 1: Contention while active is non-blocking and counted.
        let ring = Arc::new(RollingBuffer::new());
        ring.arm(4);
        let lock_held = Arc::new(Barrier::new(2));
        let release_lock = Arc::new(Barrier::new(2));
        let holder = {
            let (ring, lock_held, release_lock) =
                (ring.clone(), lock_held.clone(), release_lock.clone());
            std::thread::spawn(move || {
                let _guard = ring.inner.lock().unwrap();
                lock_held.wait();
                release_lock.wait();
            })
        };
        lock_held.wait();
        for i in 0..5u64 {
            assert!(!ring.try_push(test_event(Kind::Span, "contended", 1, 10 + i, 12 + i, 0, 0)));
        }
        release_lock.wait();
        holder.join().unwrap();

        let frozen = ring.detach();
        assert_eq!(frozen.events.len(), 0);
        assert_eq!(frozen.overwritten, 0);
        assert_eq!(frozen.dropped_contention, 5);

        // Part 2: Producer racing detach cannot block or mutate the detached snapshot,
        // and post-cutoff events pushed right before detach are trimmed.
        let ring = Arc::new(RollingBuffer::new());
        ring.arm(4);
        let in_flight_entered = Arc::new(Barrier::new(2));
        let allow_in_flight_finish = Arc::new(Barrier::new(2));

        let in_flight = {
            let (ring, entered, finish) = (
                ring.clone(),
                in_flight_entered.clone(),
                allow_in_flight_finish.clone(),
            );
            std::thread::spawn(move || {
                let mut inner = ring.inner.lock().unwrap();
                entered.wait();
                finish.wait();
                // One pre-cutoff event and one racing post-cutoff event land right before detach takes the lock.
                inner
                    .events
                    .push_back(test_event(Kind::Span, "before-cutoff", 2, 150, 200, 0, 0));
                inner
                    .events
                    .push_back(test_event(Kind::Span, "after-cutoff", 2, 290, 320, 0, 0));
            })
        };

        in_flight_entered.wait();
        let freezer = {
            let ring = ring.clone();
            std::thread::spawn(move || ring.detach())
        };
        // Wait deterministically until freeze clears the active flag (no sleep).
        while ring.active.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        // Producer arriving during freeze neither blocks nor increments contention count.
        assert!(!ring.try_push(test_event(Kind::Span, "during-freeze", 3, 210, 220, 0, 0)));
        allow_in_flight_finish.wait();
        in_flight.join().unwrap();
        let frozen = freezer.join().unwrap();

        // Producer arriving after freeze cannot mutate the detached snapshot.
        let count_before = frozen.events.len();
        assert!(!ring.try_push(test_event(Kind::Span, "after-freeze", 4, 230, 240, 0, 0)));
        assert_eq!(frozen.events.len(), count_before);
        assert_eq!(frozen.dropped_contention, 0);

        let trigger = StallTrigger {
            start: PresentMark {
                tick: 100,
                thread: 1,
                cpu: 0,
            },
            end: PresentMark {
                tick: 300,
                thread: 1,
                cpu: 0,
            },
            threshold_ms: 200,
            threshold_ticks: 200,
            gap_ticks: 200,
        };
        let data = finalize_stall(frozen, trigger);
        assert_eq!(data.meta.trimmed_after_cutoff, 1);
        assert!(data.events.iter().any(|e| e.name == "before-cutoff"));
        assert!(!data.events.iter().any(|e| e.name == "after-cutoff"));
        assert!(!data.events.iter().any(|e| e.name == "after-freeze"));
    }

    #[test]
    fn reentrancy_guard_blocks_nested_recording_on_same_thread() {
        assert!(!in_recorder());
        {
            let guard = RecorderGuard::enter();
            assert!(guard.is_some());
            assert!(in_recorder());
            assert!(RecorderGuard::enter().is_none());
        }
        assert!(!in_recorder());
    }

    #[test]
    fn writer_spawn_failure_keeps_stopped_state_and_present_path_continues() {
        let done = AtomicBool::new(false);
        let detector_lock = Mutex::new(None);
        let rolling = RollingBuffer::new();
        let mode = AtomicU8::new(MODE_OFF);
        let cfg = StallConfig {
            file: PathBuf::from("synthetic-stall.json"),
            threshold_ms: 100,
            threshold_ticks: 100,
            arm_after_secs: 0.0,
            arm_after_ticks: 0,
            started_ticks: 1_000,
        };
        let mark = |tick| PresentMark {
            tick,
            thread: 5,
            cpu: 0,
        };
        let mut spawn_attempts = 0usize;

        assert!(matches!(
            step_stall_present(
                &done,
                &detector_lock,
                &rolling,
                &cfg,
                8,
                mark(1_000),
                |m| mode.store(m, Ordering::SeqCst),
                |_, _| {
                    spawn_attempts += 1;
                    Ok(())
                }
            ),
            StallAction::Arm { .. }
        ));
        assert_eq!(mode.load(Ordering::SeqCst), MODE_STALL);

        assert!(matches!(
            step_stall_present(
                &done,
                &detector_lock,
                &rolling,
                &cfg,
                8,
                mark(1_200),
                |m| mode.store(m, Ordering::SeqCst),
                |_, _| {
                    spawn_attempts += 1;
                    Err(std::io::Error::other("simulated writer spawn failure"))
                }
            ),
            StallAction::Trigger(_)
        ));
        assert_eq!(spawn_attempts, 1);
        assert!(done.load(Ordering::Acquire));
        assert_eq!(mode.load(Ordering::SeqCst), MODE_OFF);
        assert!(!rolling.active.load(Ordering::Acquire));

        // Subsequent presents continue normally without panicking or triggering again.
        assert_eq!(
            step_stall_present(
                &done,
                &detector_lock,
                &rolling,
                &cfg,
                8,
                mark(9_000),
                |m| mode.store(m, Ordering::SeqCst),
                |_, _| {
                    spawn_attempts += 1;
                    Ok(())
                }
            ),
            StallAction::Ignored
        );
        assert_eq!(spawn_attempts, 1);
        assert_eq!(mode.load(Ordering::SeqCst), MODE_OFF);
    }

    #[test]
    fn triggering_present_returns_before_blocked_producer_releases_ring_lock() {
        let done = Arc::new(AtomicBool::new(false));
        let detector_lock = Arc::new(Mutex::new(None));
        let rolling = Arc::new(RollingBuffer::new());
        let mode = Arc::new(AtomicU8::new(MODE_OFF));
        let cfg = Arc::new(StallConfig {
            file: PathBuf::from("nonblocking-trigger.json"),
            threshold_ms: 100,
            threshold_ticks: 100,
            arm_after_secs: 0.0,
            arm_after_ticks: 0,
            started_ticks: 1_000,
        });
        let mark = |tick| PresentMark {
            tick,
            thread: 9,
            cpu: 0,
        };

        assert!(matches!(
            step_stall_present(
                &done,
                &detector_lock,
                &rolling,
                &cfg,
                8,
                mark(1_000),
                |m| mode.store(m, Ordering::SeqCst),
                |_, _| unreachable!("arming must not spawn writer"),
            ),
            StallAction::Arm { .. }
        ));
        assert_eq!(mode.load(Ordering::SeqCst), MODE_STALL);

        // Hold the ring mutex in another thread until released by the test thread.
        let (lock_held_tx, lock_held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let producer = {
            let rolling = rolling.clone();
            std::thread::spawn(move || {
                let mut inner = rolling.inner.lock().unwrap();
                let _ = lock_held_tx.send(());
                let _ = release_rx.recv();
                inner.events.push_back(test_event(
                    Kind::Span,
                    "in-flight-before-release",
                    2,
                    1_050,
                    1_100,
                    0,
                    0,
                ));
            })
        };
        lock_held_rx.recv().unwrap();

        // Run the triggering present on its own thread and wait with a bounded receive
        // so a regression that blocks on `rolling.inner` fails promptly instead of hanging.
        let (trigger_tx, trigger_rx) = std::sync::mpsc::channel();
        let trigger_thread = {
            let (done, detector_lock, rolling, mode, cfg) = (
                done.clone(),
                detector_lock.clone(),
                rolling.clone(),
                mode.clone(),
                cfg.clone(),
            );
            std::thread::spawn(move || {
                let mut writer_handle: Option<std::thread::JoinHandle<StallData>> = None;
                let action = step_stall_present(
                    &done,
                    &detector_lock,
                    &rolling,
                    &cfg,
                    8,
                    mark(1_300),
                    |m| mode.store(m, Ordering::SeqCst),
                    |_file, trigger| {
                        assert!(!rolling.active.load(Ordering::Acquire));
                        let ring_for_writer = rolling.clone();
                        let h = std::thread::Builder::new()
                            .name("test-nonblocking-detach".into())
                            .spawn(move || {
                                let frozen = ring_for_writer.detach();
                                finalize_stall(frozen, trigger)
                            })?;
                        writer_handle = Some(h);
                        Ok(())
                    },
                );
                let _ = trigger_tx.send((action, writer_handle));
            })
        };

        let triggered = trigger_rx.recv_timeout(std::time::Duration::from_secs(2));
        let observed_before_release = triggered.is_ok().then(|| {
            // While the producer still holds `rolling.inner`, observe the closed gate
            // and verify a racing push returns immediately without counting contention.
            (
                done.load(Ordering::Acquire),
                mode.load(Ordering::SeqCst),
                rolling.active.load(Ordering::Acquire),
                rolling.try_push(test_event(Kind::Span, "after-stop", 3, 1_120, 1_130, 0, 0)),
            )
        });

        // Always release the simulated producer even on timeout so both threads exit cleanly.
        let _ = release_tx.send(());
        producer.join().unwrap();
        trigger_thread.join().unwrap();

        let (action, writer_handle) =
            triggered.expect("triggering present blocked on ring lock held by producer");
        assert!(matches!(action, StallAction::Trigger(_)));
        assert_eq!(
            observed_before_release,
            Some((true, MODE_OFF, false, false))
        );
        let data = writer_handle.expect("writer spawned").join().unwrap();
        assert_eq!(data.meta.dropped_contention, 0);
        assert!(
            data.events
                .iter()
                .any(|e| e.name == "in-flight-before-release")
        );
        assert!(!data.events.iter().any(|e| e.name == "after-stop"));
        assert!(data.events.iter().filter(|e| e.kind == Kind::Frame).count() >= 2);
    }

    /// Under parallel `cargo test`, unrelated test threads may momentarily hold
    /// `ROLLING.inner`, causing an intentional non-blocking contention drop on a
    /// single global producer call. Retry our synthetic producer call until the
    /// matching event is retained in `ROLLING` (instead of polling the
    /// process-wide `dropped_contention` counter that other threads advance).
    fn emit_global_until(pred: impl Fn(&Event) -> bool, mut emit: impl FnMut()) {
        for _ in 0..64 {
            emit();
            if ROLLING.has_event(&pred) {
                return;
            }
            std::thread::yield_now();
        }
        panic!("synthetic stall event was not retained in ROLLING after 64 attempts");
    }

    #[test]
    fn global_stall_routing_retains_spans_waits_wakes_and_sent_fences_without_stacks() {
        let _global = TEST_GLOBAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        super::super::hooks::wrap_own();

        // Use the full rolling capacity so unrelated parallel tests in the same
        // process cannot evict this test's synthetic events before freeze.
        let guard = GlobalStallGuard::start(ROLLING_CAPACITY);
        assert!(on());
        assert!(!timed_on());

        let start_tick = ticks();
        let start_mark = PresentMark {
            tick: start_tick,
            thread: thread(),
            cpu: current_cpu(),
        };
        ROLLING.try_push(frame_event(start_mark));

        // 1. Real wrapped wait + wake across threads using a condvar & barrier.
        let mut waker_tid = 0;
        for attempt in 0..64 {
            let pair = Arc::new((Mutex::new(false), Condvar::new()));
            let waiting_ready = Arc::new(Barrier::new(2));
            let worker = {
                let (pair, ready) = (pair.clone(), waiting_ready.clone());
                std::thread::spawn(move || {
                    ready.wait();
                    // Spin ~2 ms so the wait comfortably exceeds the 2 us floor.
                    let until = ticks() + frequency() / 500;
                    while ticks() < until {
                        std::hint::spin_loop();
                    }
                    let mut open = pair.0.lock().unwrap();
                    *open = true;
                    pair.1.notify_all();
                    thread()
                })
            };
            {
                let mut open = pair.0.lock().unwrap();
                waiting_ready.wait();
                while !*open {
                    open = pair.1.wait(open).unwrap();
                }
            }
            waker_tid = worker.join().unwrap();
            if ROLLING.has_event(|e| e.kind == Kind::Wake && e.thread == waker_tid)
                && ROLLING.has_event(|e| e.kind == Kind::Wait && e.b == 0)
            {
                break;
            }
            assert!(attempt < 63, "synthetic wake/wait events were not retained in ROLLING");
            std::thread::yield_now();
        }

        // 2. Span routed through global stall mode (spin > 50 us using QPC ticks, no sleep).
        emit_global_until(
            |e| e.kind == Kind::Span && e.name == "synthetic stall span",
            || {
                let _s = span("synthetic stall span");
                let until = ticks() + frequency() / 10_000; // 100 us
                while ticks() < until {
                    std::hint::spin_loop();
                }
            },
        );

        // 3. CPU-side submission carrying fence ID 777 and a fence-linked wait.
        emit_global_until(
            |e| e.kind == Kind::Sent && e.a == 777 && e.b == 0,
            || {
                let send_t0 = ticks();
                sent(send_t0, 777, None);
            },
        );
        emit_global_until(
            |e| e.kind == Kind::Wait && e.a == 0xfeed && e.b == 777,
            || {
                let _card = card_wait(Some(777));
                let wait_t0 = ticks();
                let until = wait_t0 + frequency() / 10_000; // 100 us
                while ticks() < until {
                    std::hint::spin_loop();
                }
                waited("WaitForSingleObject", 0xfeed, wait_t0);
            },
        );

        let end_tick = ticks().max(start_tick + 1);
        let end_mark = PresentMark {
            tick: end_tick,
            thread: thread(),
            cpu: current_cpu(),
        };
        let frozen = guard.freeze();
        assert!(!on());

        let data = finalize_stall(
            frozen,
            StallTrigger {
                start: start_mark,
                end: end_mark,
                threshold_ms: 1,
                threshold_ticks: 1,
                gap_ticks: end_tick - start_tick,
            },
        );

        assert!(
            data.events.iter().all(|e| e.stack == 0),
            "stall mode must leave stack IDs empty"
        );
        assert!(
            data.events
                .iter()
                .any(|e| e.kind == Kind::Span && e.name == "synthetic stall span")
        );
        assert!(
            data.events
                .iter()
                .any(|e| e.kind == Kind::Sent && e.a == 777 && e.b == 0)
        );
        assert!(
            data.events
                .iter()
                .any(|e| e.kind == Kind::Wait && e.a == 0xfeed && e.b == 777)
        );
        assert!(data.events.iter().any(|e| e.kind == Kind::Wait && e.b == 0));
        assert!(
            data.events
                .iter()
                .any(|e| e.kind == Kind::Wake && e.thread == waker_tid)
        );
        assert!(data.events.iter().filter(|e| e.kind == Kind::Frame).count() >= 2);
    }

    #[test]
    fn step_stall_present_writes_on_background_thread_and_preserves_reentrancy_safety() {
        let _global = TEST_GLOBAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        super::super::hooks::wrap_own();

        let dir = tempfile::tempdir().unwrap();
        let out_json = dir.path().join("end to end 日本語 stall.json");
        let out_txt = summary_path(&out_json);

        let done = AtomicBool::new(false);
        let detector_lock = Mutex::new(None);
        let start_tick = ticks();
        let cfg = StallConfig {
            file: out_json.clone(),
            threshold_ms: 1,
            threshold_ticks: 100,
            arm_after_secs: 0.0,
            arm_after_ticks: 0,
            started_ticks: start_tick,
        };
        let mark = |tick| PresentMark {
            tick,
            thread: thread(),
            cpu: current_cpu(),
        };

        // Ensure MODE is always cleaned up even if an assertion fails.
        struct ModeReset;
        impl Drop for ModeReset {
            fn drop(&mut self) {
                MODE.store(MODE_OFF, Ordering::SeqCst);
                let _ = ROLLING.detach();
            }
        }
        let _reset = ModeReset;

        let arm_action = step_stall_present(
            &done,
            &detector_lock,
            &ROLLING,
            &cfg,
            ROLLING_CAPACITY,
            mark(start_tick),
            |m| MODE.store(m, Ordering::SeqCst),
            |_, _| unreachable!("arming must not spawn writer"),
        );
        assert!(matches!(arm_action, StallAction::Arm { .. }));
        assert!(on());

        // Inside a RecorderGuard, wrapped Win32 calls (e.g. VirtualQuery) bypass recording cleanly.
        {
            let _guard = RecorderGuard::enter().expect("outer guard");
            let mut info = std::mem::MaybeUninit::<
                windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION,
            >::zeroed();
            // SAFETY: querying stack memory with an appropriately sized output struct.
            let _ = unsafe {
                windows_sys::Win32::System::Memory::VirtualQuery(
                    (&raw const info).cast(),
                    info.as_mut_ptr(),
                    size_of::<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION>(),
                )
            };
        }

        // Produce a span and CPU submission through real global routing.
        emit_global_until(
            |e| e.kind == Kind::Span && e.name == "background writer span",
            || {
                let _s = span("background writer span");
                let until = ticks() + frequency() / 10_000;
                while ticks() < until {
                    std::hint::spin_loop();
                }
            },
        );
        emit_global_until(
            |e| e.kind == Kind::Sent && e.a == 512 && e.b == 0,
            || {
                let send_t0 = ticks();
                sent(send_t0, 512, None);
            },
        );

        let end_tick = ticks().max(start_tick + 200);
        let mut handle: Option<std::thread::JoinHandle<()>> = None;
        let trigger_action = step_stall_present(
            &done,
            &detector_lock,
            &ROLLING,
            &cfg,
            ROLLING_CAPACITY,
            mark(end_tick),
            |m| MODE.store(m, Ordering::SeqCst),
            |file, trigger| {
                // Recording and producer gate are already off before spawning the writer.
                assert!(!on());
                assert!(!ROLLING.active.load(Ordering::Acquire));
                let h = std::thread::Builder::new()
                    .name("test-stall-writer".into())
                    .spawn(move || {
                        let frozen = ROLLING.detach();
                        let data = finalize_stall(frozen, trigger);
                        let threads = super::super::report::Threads::now();
                        super::super::report::write_stall(&file, data, &threads);
                    })?;
                handle = Some(h);
                Ok(())
            },
        );
        assert!(matches!(trigger_action, StallAction::Trigger(_)));
        assert!(done.load(Ordering::Acquire));
        assert!(!on());

        handle.expect("writer handle spawned").join().unwrap();
        assert!(out_json.exists());
        assert!(out_txt.exists());
        let json = std::fs::read_to_string(&out_json).unwrap();
        let txt = std::fs::read_to_string(&out_txt).unwrap();
        assert!(json.contains("\"name\":\"stall interval\""));
        assert!(json.contains("\"name\":\"background writer span\""));
        assert!(json.contains("\"name\":\"CPU-side submission\""));
        assert!(json.contains("\"timing\":\"cpu_submission_elapsed\""));
        assert!(json.contains("\"fence\":512"));
        assert!(txt.contains("GPU execution timing: unavailable in stall mode"));
        assert!(txt.contains("elapsed CPU-side submission time"));
        assert!(txt.contains("fence 512"));
    }

    #[test]
    fn resolve_list_caller_handles_inlining_wrappers_tail_calls_and_missing_pdata() {
        let called_fn = Some((0x1000, 0x1100));
        let recorded_op = Some((0x2000, 0x2100));
        let uninlined_helper = Some((0x3000, 0x3100));
        let inner_entry = Some((0x4000, 0x4100));
        let outer_entry = Some((0x5000, 0x5100));
        let caller = 0x9042u64;

        let _ = (called_fn, uninlined_helper);

        // 1. Standard stack: [called_from_list, recorded_op, entry, caller]
        assert_eq!(
            resolve_list_caller_in(
                &[0x1020, 0x2050, 0x5030, caller, 0xa010],
                &[outer_entry, None],
                recorded_op,
            ),
            caller,
        );

        // 2. Extra un-inlined frame between recorded_op and entry.
        assert_eq!(
            resolve_list_caller_in(
                &[0x1020, 0x2050, 0x3040, 0x5030, caller],
                &[outer_entry, None],
                recorded_op,
            ),
            caller,
        );

        // 3. Un-inlined shared inner + outer pair (e.g. reset_inner -> reset).
        assert_eq!(
            resolve_list_caller_in(
                &[0x1020, 0x2050, 0x4040, 0x5030, caller],
                &[outer_entry, inner_entry],
                recorded_op,
            ),
            caller,
        );

        // 4. Outer tail-called inner (outer absent from stack).
        assert_eq!(
            resolve_list_caller_in(
                &[0x1020, 0x2050, 0x4040, caller],
                &[outer_entry, inner_entry],
                recorded_op,
            ),
            caller,
        );

        // 5. Entry tail-called recorded_op or was inlined into caller (e.g. thin::translate).
        assert_eq!(
            resolve_list_caller_in(
                &[0x1020, 0x2050, caller],
                &[outer_entry, None],
                recorded_op,
            ),
            caller,
        );

        // 6. recorded_op inlined into entry; anchor still locates caller.
        assert_eq!(
            resolve_list_caller_in(&[0x1020, 0x5030, caller], &[outer_entry, None], recorded_op),
            caller,
        );

        // 7. Return address at exact EndAddress (call at last instruction of entry).
        assert_eq!(
            resolve_list_caller_in(
                &[0x1020, 0x2050, 0x5100, caller],
                &[outer_entry, None],
                recorded_op,
            ),
            caller,
        );

        // 8. Missing .pdata unwind metadata degrades cleanly without assuming stack depth.
        assert_eq!(
            resolve_list_caller_in(&[0x1020, 0x2050, 0x5030, caller], &[None, None], None),
            caller,
        );
        assert_eq!(
            resolve_list_caller_in(&[0x1020, caller], &[None, None], None),
            caller,
        );
        assert_eq!(resolve_list_caller_in(&[], &[None, None], None), 0);
    }

    #[test]
    fn long_list_calls_record_op_caller_site_and_pipeline_in_stall_and_timed_modes() {
        use crate::object::{IUNKNOWN, S_OK, This, slot};
        use std::sync::Arc;

        fn assert_in_fn_range(site: u64, fn_addr: usize, label: &str) {
            assert_ne!(site, 0, "{label}: caller return site must be non-zero");
            let (begin, end) = function_entry_range(fn_addr as u64)
                .unwrap_or_else(|| panic!("{label}: missing .pdata entry for {fn_addr:#x}"));
            let call_pc = site.saturating_sub(1);
            assert!(
                call_pc >= begin && call_pc < end,
                "{label}: resolved call site {call_pc:#x} (ret {site:#x}) outside expected .pdata [{begin:#x}, {end:#x})",
            );
        }

        /// Runs `invoke` while a helper thread holds `list`'s state lock for ~1 ms,
        /// guaranteeing any `with_state!` `extern "system"` list method exceeds `DEEP`
        /// deterministically under both `dev` and `--profile play`.
        fn run_contended_list_call(list: This, invoke: impl FnOnce(&AtomicBool, &AtomicBool)) {
            let lock_held = Arc::new(AtomicBool::new(false));
            let caller_entering = Arc::new(AtomicBool::new(false));
            let holder_held = Arc::clone(&lock_held);
            let holder_entering = Arc::clone(&caller_entering);
            let list_addr = list as usize;
            let holder = std::thread::spawn(move || {
                let list = list_addr as This;
                let ok = crate::list::external(
                    list,
                    Box::new(move |_host| {
                        holder_held.store(true, Ordering::Release);
                        let timeout = ticks() + frequency() * 2;
                        while !holder_entering.load(Ordering::Acquire) && ticks() < timeout {
                            std::hint::spin_loop();
                        }
                        let until = ticks() + frequency() / 1_000; // ~1 ms >> DEEP (50 us)
                        while ticks() < until {
                            std::hint::spin_loop();
                        }
                        false
                    }),
                );
                assert!(ok);
            });
            invoke(&lock_held, &caller_entering);
            holder.join().unwrap();
        }

        #[inline(never)]
        fn call_external_for_test(list: This) {
            let ok = crate::list::external(
                list,
                Box::new(|_host| {
                    let until = ticks() + frequency() / 10_000; // ~100 us >= DEEP
                    while ticks() < until {
                        std::hint::spin_loop();
                    }
                    false
                }),
            );
            assert!(ok);
            std::hint::black_box(ok);
        }

        #[inline(never)]
        fn call_extern_set_pipeline_for_test(
            list: This,
            pipeline: This,
            lock_held: &AtomicBool,
            caller_entering: &AtomicBool,
        ) {
            while !lock_held.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            caller_entering.store(true, Ordering::Release);
            // Slot 25 (0xc8): `ID3D12GraphicsCommandList::SetPipelineState`.
            slot::<extern "system" fn(This, This)>(list, 0xc8)(list, pipeline);
            std::hint::black_box(list);
        }

        #[inline(never)]
        fn call_extern_stencil_ref_for_test(
            list: This,
            reference: u32,
            lock_held: &AtomicBool,
            caller_entering: &AtomicBool,
        ) {
            while !lock_held.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            caller_entering.store(true, Ordering::Release);
            // Slot 24 (0xc0): `ID3D12GraphicsCommandList::OMSetStencilRef` (pure tail `with_state!`).
            slot::<extern "system" fn(This, u32)>(list, 0xc0)(list, reference);
            std::hint::black_box(list);
        }

        #[inline(never)]
        fn call_extern_barrier_for_test(
            list: This,
            lock_held: &AtomicBool,
            caller_entering: &AtomicBool,
        ) {
            // 32-byte `Barrier { kind: 2 (UAV), flags: 0, first: null, second: 0, last: 0 }`.
            const _: () = assert!(size_of::<crate::list::Barrier>() == size_of::<[u64; 4]>());
            let uav_barrier: [u64; 4] = [2, 0, 0, 0];
            while !lock_held.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            caller_entering.store(true, Ordering::Release);
            // Slot 26 (0xd0): `ID3D12GraphicsCommandList::ResourceBarrier` (`measure_call!`).
            let actions = slot::<extern "system" fn(This, u32, *const crate::list::Barrier) -> u32>(
                list, 0xd0,
            )(list, 1, uav_barrier.as_ptr().cast());
            std::hint::black_box(actions);
        }

        let _global = TEST_GLOBAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        let null: This = std::ptr::null();
        // SAFETY: `ComputeHead` is `#[repr(C)]` of raw pointers and `usize`.
        let empty_compute: crate::pipeline::ComputeHead = unsafe { std::mem::zeroed() };
        let mut initial_pipeline: This = null;
        assert_eq!(
            crate::pipeline::create_compute(null, &empty_compute, &IUNKNOWN, &mut initial_pipeline),
            S_OK
        );
        let mut updated_pipeline: This = null;
        assert_eq!(
            crate::pipeline::create_compute(null, &empty_compute, &IUNKNOWN, &mut updated_pipeline),
            S_OK
        );
        assert_ne!(initial_pipeline, updated_pipeline);

        let mut allocator: This = null;
        assert_eq!(
            crate::list::create_allocator(null, 0, &IUNKNOWN, &mut allocator),
            S_OK
        );
        let mut list: This = null;
        assert_eq!(
            crate::list::create_list(
                null,
                0,
                0,
                allocator,
                initial_pipeline,
                &IUNKNOWN,
                &mut list,
            ),
            S_OK
        );

        let caller_thread = thread();
        let has_host = crate::host::host().is_some();

        // 1. Stall mode (`MODE_STALL`): `external`, `SetPipelineState` (extern "system"),
        // and `OMSetStencilRef` (tail-position extern "system") record exact caller return
        // sites inside each caller's `.pdata` `[BeginAddress, EndAddress)` range and bound
        // title pipeline pointer `Event.b`, while keeping `Event.stack == 0`.
        if has_host {
            let guard = GlobalStallGuard::start(ROLLING_CAPACITY);
            assert!(on() && !timed_on());
            let start_tick = ticks();
            let start_mark = PresentMark {
                tick: start_tick,
                thread: caller_thread,
                cpu: current_cpu(),
            };
            ROLLING.try_push(frame_event(start_mark));

            emit_global_until(
                |e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: external"
                        && e.thread == caller_thread
                },
                || call_external_for_test(list),
            );
            emit_global_until(
                |e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: SetPipelineState"
                        && e.thread == caller_thread
                },
                || {
                    run_contended_list_call(list, |held, entering| {
                        call_extern_set_pipeline_for_test(list, updated_pipeline, held, entering);
                    });
                },
            );
            emit_global_until(
                |e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: OMSetStencilRef"
                        && e.thread == caller_thread
                },
                || {
                    run_contended_list_call(list, |held, entering| {
                        call_extern_stencil_ref_for_test(list, 7, held, entering);
                    });
                },
            );
            emit_global_until(
                |e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: ResourceBarrier"
                        && e.thread == caller_thread
                },
                || {
                    run_contended_list_call(list, |held, entering| {
                        call_extern_barrier_for_test(list, held, entering);
                    });
                },
            );

            let end_tick = ticks().max(start_tick + 1);
            let end_mark = PresentMark {
                tick: end_tick,
                thread: caller_thread,
                cpu: current_cpu(),
            };
            let frozen = guard.freeze();
            let stall_data = finalize_stall(
                frozen,
                StallTrigger {
                    start: start_mark,
                    end: end_mark,
                    threshold_ms: 1,
                    threshold_ticks: 1,
                    gap_ticks: end_tick - start_tick,
                },
            );
            assert!(
                stall_data.events.iter().all(|e| e.stack == 0),
                "stall mode must keep Event.stack == 0"
            );

            let ext_stall = stall_data
                .events
                .iter()
                .find(|e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: external"
                        && e.thread == caller_thread
                })
                .expect("missing external list op in stall mode");
            assert_in_fn_range(
                ext_stall.a,
                call_external_for_test as *const () as usize,
                "stall external",
            );
            assert_eq!(ext_stall.b, initial_pipeline as usize as u64);
            assert_eq!(ext_stall.stack, 0);

            let pso_stall = stall_data
                .events
                .iter()
                .find(|e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: SetPipelineState"
                        && e.thread == caller_thread
                })
                .expect("missing extern SetPipelineState list op in stall mode");
            assert_in_fn_range(
                pso_stall.a,
                call_extern_set_pipeline_for_test as *const () as usize,
                "stall SetPipelineState",
            );
            assert_eq!(pso_stall.b, updated_pipeline as usize as u64);
            assert_eq!(pso_stall.stack, 0);

            let stencil_stall = stall_data
                .events
                .iter()
                .find(|e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: OMSetStencilRef"
                        && e.thread == caller_thread
                })
                .expect("missing extern OMSetStencilRef list op in stall mode");
            assert_in_fn_range(
                stencil_stall.a,
                call_extern_stencil_ref_for_test as *const () as usize,
                "stall OMSetStencilRef",
            );
            assert_eq!(stencil_stall.b, updated_pipeline as usize as u64);
            assert_eq!(stencil_stall.stack, 0);

            let barrier_stall = stall_data
                .events
                .iter()
                .find(|e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: ResourceBarrier"
                        && e.thread == caller_thread
                })
                .expect("missing extern ResourceBarrier list op in stall mode");
            assert_in_fn_range(
                barrier_stall.a,
                call_extern_barrier_for_test as *const () as usize,
                "stall ResourceBarrier",
            );
            assert_eq!(barrier_stall.b, updated_pipeline as usize as u64);
            assert_eq!(barrier_stall.stack, 0);

            // Reset bound pipeline back to `initial_pipeline` while recording is off.
            slot::<extern "system" fn(This, This)>(list, 0xc8)(list, initial_pipeline);

            // 2. Timed mode (`MODE_TIMED`): records the same ops, exact `.pdata`-verified
            // `Event.a`, and `Event.b` alongside a non-zero `Event.stack` slot.
            make_room();
            begin();
            frame();
            call_external_for_test(list);
            run_contended_list_call(list, |held, entering| {
                call_extern_set_pipeline_for_test(list, updated_pipeline, held, entering);
            });
            run_contended_list_call(list, |held, entering| {
                call_extern_stencil_ref_for_test(list, 11, held, entering);
            });
            run_contended_list_call(list, |held, entering| {
                call_extern_barrier_for_test(list, held, entering);
            });
            frame();
            let timed_data = end();

            let ext_timed = timed_data
                .events
                .iter()
                .find(|e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: external"
                        && e.thread == caller_thread
                })
                .expect("missing external list op in timed mode");
            assert_in_fn_range(
                ext_timed.a,
                call_external_for_test as *const () as usize,
                "timed external",
            );
            assert_eq!(ext_timed.b, initial_pipeline as usize as u64);
            assert_ne!(ext_timed.stack, 0);

            let pso_timed = timed_data
                .events
                .iter()
                .find(|e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: SetPipelineState"
                        && e.thread == caller_thread
                })
                .expect("missing extern SetPipelineState list op in timed mode");
            assert_in_fn_range(
                pso_timed.a,
                call_extern_set_pipeline_for_test as *const () as usize,
                "timed SetPipelineState",
            );
            assert_eq!(pso_timed.b, updated_pipeline as usize as u64);
            assert_ne!(pso_timed.stack, 0);

            let stencil_timed = timed_data
                .events
                .iter()
                .find(|e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: OMSetStencilRef"
                        && e.thread == caller_thread
                })
                .expect("missing extern OMSetStencilRef list op in timed mode");
            assert_in_fn_range(
                stencil_timed.a,
                call_extern_stencil_ref_for_test as *const () as usize,
                "timed OMSetStencilRef",
            );
            assert_eq!(stencil_timed.b, updated_pipeline as usize as u64);
            assert_ne!(stencil_timed.stack, 0);

            let barrier_timed = timed_data
                .events
                .iter()
                .find(|e| {
                    e.kind == Kind::Span
                        && e.name == "a long list call: ResourceBarrier"
                        && e.thread == caller_thread
                })
                .expect("missing extern ResourceBarrier list op in timed mode");
            assert_in_fn_range(
                barrier_timed.a,
                call_extern_barrier_for_test as *const () as usize,
                "timed ResourceBarrier",
            );
            assert_eq!(barrier_timed.b, updated_pipeline as usize as u64);
            assert_ne!(barrier_timed.stack, 0);
        }

        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
        assert_eq!(release(updated_pipeline), 0);
        assert_eq!(release(initial_pipeline), 0);
    }
}

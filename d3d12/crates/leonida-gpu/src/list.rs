//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
pub(crate) mod thin;
pub(crate) mod values;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// With `LEONIDA_THIN=1`, of a list the title has: what it wrote down
    /// ([`thin`]; then there is no `host`).
    #[cfg(windows)]
    thin: thin::Front,
    /// Currently bound title pipeline pointer (`0`: none, matching `"first bind"`
    /// log lines), kept in step with `state` so slow-call timeline spans carry
    /// it without locking `state` again.
    #[cfg(windows)]
    bound_pipeline: std::sync::atomic::AtomicUsize,
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

#[cfg(all(windows, feature = "diagnostics"))]
#[inline(always)]
fn list_pipeline(this: This) -> u64 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: the caller passes one of our lists.
    unsafe { &*this.cast::<List>() }
        .bound_pipeline
        .load(std::sync::atomic::Ordering::Relaxed) as u64
}

#[cfg(windows)]
#[inline(always)]
fn call_with_state<F: FnOnce(&crate::host::HostList, &mut crate::draw::State)>(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    f: F,
) {
    f(list, state);
}

/// Times a list call directly inside the enclosing `list.rs` entry function so
/// no helper frame sits between the entry point and `copystat::recorded_op`.
#[cfg(windows)]
macro_rules! measure_call {
    ($this:expr, $op:expr, $anchors:expr, $f:expr) => {{
        let __this: crate::object::This = $this;
        #[cfg(not(feature = "diagnostics"))]
        let _ = (__this, $op, $anchors);
        #[cfg(feature = "diagnostics")]
        let __started = std::time::Instant::now();
        let __out = ($f)();
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::recorded_op(
                __started,
                $op,
                crate::list::list_pipeline(__this),
                $anchors,
            );
            std::hint::black_box(&__started);
        }
        __out
    }};
}

/// Runs `$f` with the host list and draw state of a title list if there is a
/// host GPU, timing the call directly inside the enclosing `list.rs` entry
/// function so caller-site attribution sees the entry frame structurally.
#[cfg(windows)]
macro_rules! with_state {
    ($this:expr, $op:expr, $anchors:expr, $f:expr) => {{
        #[cfg(not(feature = "diagnostics"))]
        let _ = ($op, $anchors);
        let __this: crate::object::This = $this;
        if let Some(__host_list) = crate::list::host_list(__this) {
            #[cfg(feature = "diagnostics")]
            let __started = std::time::Instant::now();
            // SAFETY: the title passes one of our lists.
            let __owner = unsafe { &*__this.cast::<crate::list::List>() };
            let mut __state = __owner.state.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            __state.tick();
            crate::list::call_with_state(__host_list, &mut __state, $f);
            #[cfg(feature = "diagnostics")]
            let __pipeline = __owner
                .bound_pipeline
                .load(std::sync::atomic::Ordering::Relaxed) as u64;
            drop(__state);
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::recorded_op(__started, $op, __pipeline, $anchors);
                std::hint::black_box(&__started);
            }
        }
    }};
}

#[cfg(windows)]
#[inline(always)]
fn with_state_untimed(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    let Some(list) = host_list(this) else { return };
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    state.tick();
    f(list, &mut state);
}

/// Work of ours at this place of a title list ([`external`]): it records on
/// the host list and says whether the title's binding must be set again.
#[cfg(windows)]
pub(crate) type External = Box<dyn FnOnce(&crate::host::HostList) -> bool + Send>;

/// Runs `work` at this place of title list `this`: now, or, with
/// `LEONIDA_THIN=1`, when the list's calls are translated (in their order).
/// False if the list records nowhere. (After trustno1-coder/VIctory-NVIDIA's
/// `list::external`.)
#[cfg(windows)]
#[inline(always)]
pub(crate) fn external(this: This, work: External) -> bool {
    if this.is_null() {
        return false;
    }
    let work = match thin::put_external(this, work) {
        Ok(()) => return true,
        Err(work) => work,
    };
    if host_list(this).is_none() {
        return false;
    }
    run_external(this, work);
    true
}

/// [`external`]'s work on the list that records `this`'s calls; the title's
/// binding is set again after it when it asks.
#[cfg(windows)]
#[inline(never)]
fn run_external(this: This, work: External) {
    with_state!(
        this,
        "a long list call: external",
        [run_external as *const () as usize, external as *const () as usize],
        |host, state| {
            if work(host) {
                state.replay(host);
            }
        }
    );
}

/// A hardware ray-tracing structure operation (`LEONIDA_HW_RT=1`,
/// [`crate::hwrt`]) at this place of title list `this` ([`external`]).
#[cfg(windows)]
#[inline(always)]
pub(crate) fn record_hwrt(this: This, op: crate::hwrt::HwRtOp) {
    external(this, Box::new(move |host| crate::hwrt::execute_op(host, op)));
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
#[cfg(windows)]
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        if list.earlier.is_empty() {
            list.state.lock().unwrap_or_else(|e| e.into_inner()).tables_done();
        }
    }
}

/// The host list behind a title list, if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_ref() }
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Upload>,
    _state: crate::draw::State,
}

#[cfg(windows)]
impl Detached {
    #[cfg(test)]
    pub(crate) fn with_test_list(host: crate::host::HostList) -> Self {
        Self { host, _uploads: Vec::new(), _state: Default::default() }
    }

    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    /// Releases this list's dynamic descriptor slots once its GPU submission
    /// has completed, without waiting for the full `bury_lag` allocator delay.
    pub(crate) fn release_tables(&mut self) {
        self._state.tables_done();
    }

    /// As [`Detached::release_tables`], for a caller that holds a lock: what
    /// the list held, to be dropped once the lock is let go
    /// ([`crate::draw::State::tables_taken`]).
    pub(crate) fn take_tables(&mut self) -> Option<crate::draw::TablesHeld> {
        self._state.tables_taken()
    }
}

/// A host list that has run and waits to be used again, the bytes of
/// upload memory it keeps, and when it was put by (`crate::host::now_ms`).
#[cfg(windows)]
struct Idle(crate::host::HostList, u64, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle (128 were too few: flights land several at
/// a time, so lists were thrown away and others made in the same frame, with
/// their preludes and buffers, 12 % of the submitting thread in the opening,
/// profile cpu-1), and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `LEONIDA_SCRATCH_POOL=0`).
#[cfg(windows)]
const IDLE_MOST: (usize, u64) = (512, 256 << 20);

/// Host lists that have run, reset and closed again by the thread that recycles them ([`recycle`]), for
/// [`detach`] and [`detach_parts`]: the title's list gets a new host list there, closed, as the title's next call on
/// it is a reset. Taken from [`IDLE`] they were closed by the line's thread, which sends every submission (its
/// `Close` calls 3.6 % of its samples, profile `submit-d61`, 2026-11-29). `LEONIDA_CLOSED_AHEAD=0`: closed there, as
/// before.
#[cfg(windows)]
static IDLE_CLOSED: std::sync::Mutex<Vec<Closed>> = std::sync::Mutex::new(Vec::new());

/// A list of [`IDLE_CLOSED`].
#[cfg(windows)]
struct Closed(crate::host::HostList);

// SAFETY: as [`Idle`]'s: D3D12 objects are free-threaded, and a closed idle list is touched by nobody until it is
// taken out again.
#[cfg(windows)]
unsafe impl Send for Closed {}

/// The most lists [`IDLE_CLOSED`] keeps (a frame detaches some 250, the recycling thread gives back as many).
#[cfg(windows)]
const CLOSED_MOST: usize = 96;

#[cfg(windows)]
fn closed_ahead() -> bool {
    crate::toggled!("LEONIDA_CLOSED_AHEAD")
}

/// Since the start: lists [`detach`] and [`detach_parts`] took closed from [`IDLE_CLOSED`], and those they closed
/// themselves.
#[cfg(windows)]
pub(crate) static CLOSED_TAKEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A host list for the title's list after its submission: closed, for the reset that comes next.
#[cfg(windows)]
fn fresh_closed() -> Option<crate::host::HostList> {
    use std::sync::atomic::Ordering::Relaxed;
    if closed_ahead()
        && let Some(Closed(list)) = IDLE_CLOSED.lock().unwrap_or_else(|e| e.into_inner()).pop()
    {
        CLOSED_TAKEN[0].fetch_add(1, Relaxed);
        return Some(list);
    }
    let fresh = fresh_list()?;
    // A new host list is open; the title's next call on its list is a
    // reset, which wants it closed.
    fresh.close();
    CLOSED_TAKEN[1].fetch_add(1, Relaxed);
    Some(fresh)
}

/// How many of the first of `put_by` (when each idle list was put by, the
/// oldest first) are more than `max_age` old at `now`.
#[cfg(any(windows, test))]
fn stale(put_by: impl Iterator<Item = u64>, now: u64, max_age: u64) -> usize {
    put_by.take_while(|&t| now.saturating_sub(t) > max_age).count()
}

/// Whether host lists that have run are used again (on by default;
/// `LEONIDA_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
fn fresh_list() -> Option<crate::host::HostList> {
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes, _)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _, _)) => Some(list),
        None => crate::host::host().and_then(|h| h.new_list().ok()),
    }
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        return;
    }
    for (i, Detached { host, _uploads, _state }) in lists.into_iter().enumerate() {
        // The descriptor slots and the upload memory its commands named.
        drop(_state);
        drop(_uploads);
        // Reset and closed here for the line's next detaches ([`IDLE_CLOSED`]), while that pool wants some.
        if ran.contains(&i) && closed_ahead() && IDLE_CLOSED.lock().unwrap_or_else(|e| e.into_inner()).len() < CLOSED_MOST {
            host.reset();
            host.close_empty();
            IDLE_CLOSED.lock().unwrap_or_else(|e| e.into_inner()).push(Closed(host));
            continue;
        }
        if !ran.contains(&i) || IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= IDLE_MOST.0 {
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes, its allocators stay.
        host.reset();
        let bytes = host.scratch_kept();
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
            let now = crate::host::now_ms();
            idle.0.push(Idle(host, bytes, now));
            idle.1 += bytes;
            // (`LEONIDA_ALLOCATOR_TRIM=1`) Lists the frames did not need for
            // that long are let go, with their allocators: the pool is last
            // in, first out, so its oldest are the surplus of a spike, and
            // nothing resets them again. Their submissions have run, as
            // every idle list's (one the full pool turns away goes the same
            // way).
            if let Some(secs) = crate::host::allocator_trim() {
                let n = stale(idle.0.iter().map(|i| i.2), now, secs * 1000);
                let gone: Vec<Idle> = idle.0.drain(..n).collect();
                idle.1 -= gone.iter().map(|i| i.1).sum::<u64>();
                crate::host::ALLOCATOR_TRIMS[2].fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
                // Released outside the lock.
                drop(idle);
                drop(gone);
            }
        }
    }
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list() else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        list.gate.push(wait);
        return;
    };
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 2, "a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
    }
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a new, closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its one host list is (entry, place), or none
    // for a list of several parts.
    let mut seen: Vec<(This, Option<(usize, usize)>)> = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&(_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, place)) if entry + 1 == parts.len() => parts[entry].2.push(place),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        let Some(fresh) = fresh_closed() else {
            continue;
        };
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = list.host.replace(fresh) else {
            continue;
        };
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let state = std::mem::take(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()));
        list.bound_pipeline
            .store(0, std::sync::atomic::Ordering::Relaxed);
        let single = earlier.is_empty() && gate.is_empty();
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = earlier
            .into_iter()
            .map(|part| {
                (
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: Default::default(),
                    },
                )
            })
            .collect();
        pieces.push((
            gate,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
        let mut last = None;
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            last = Some((entry, place));
        }
        seen.push((this, if single { last } else { None }));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// A list of ours for a frame's first submission to run behind: the
/// once-a-frame passes over the heap's views, recorded now
/// (`crate::draw::passes_ahead`). `None`: there was nothing to record (no draw
/// has had a view heap yet, or nothing of it changed), or no host list.
#[cfg(windows)]
pub(crate) fn ahead_of_frame() -> Option<Detached> {
    ahead_list(crate::draw::record_passes_ahead)
}

/// [`ahead_of_frame`] for one part of the passes (`crate::draw::ahead_split`).
#[cfg(windows)]
pub(crate) fn ahead_of_frame_part(part: crate::draw::AheadPart) -> Option<Detached> {
    ahead_list(|host| crate::draw::record_passes_ahead_part(host, part))
}

#[cfg(windows)]
fn ahead_list(record: impl FnOnce(&crate::host::HostList) -> bool) -> Option<Detached> {
    let host = fresh_list()?;
    let recorded = record(&host);
    // (Nothing recorded: no step, no texture, nothing kept.)
    let empty = !recorded || host.untouched();
    host.close();
    let list = Detached { host, _uploads: Vec::new(), _state: Default::default() };
    if empty {
        // Used again as it is.
        recycle(vec![list], &[0]);
        return None;
    }
    Some(list)
}

/// Takes the host sides of submitted lists (each once, however often the
/// submission names it) and leaves each list a new, closed host list for
/// its next reset: what was taken, and which of them run in what order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<(This, Detached)> = Vec::new();
    let mut order = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(i) = taken.iter().position(|(t, _)| *t == this) {
            order.push(i);
            continue;
        }
        let Some(fresh) = fresh_closed() else {
            continue;
        };
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let (host, uploads, state) = unsafe {
            let Some(host) = (*list).host.replace(fresh) else {
                continue;
            };
            let uploads =
                std::mem::take(&mut *(*list).uploads.lock().unwrap_or_else(|e| e.into_inner()));
            let state =
                std::mem::take(&mut *(*list).state.lock().unwrap_or_else(|e| e.into_inner()));
            (*list)
                .bound_pipeline
                .store(0, std::sync::atomic::Ordering::Relaxed);
            (host, uploads, state)
        };
        order.push(taken.len());
        taken.push((
            this,
            Detached {
                host,
                _uploads: uploads,
                _state: state,
            },
        ));
    }
    (taken.into_iter().map(|(_, d)| d).collect(), order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    if kind == DMA_LIST {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("a copy (DMA) list is created: only its Close and Reset are modelled"));
        return object::hand_out(LIST, boxed(kind, pipeline, false), iid, &LIST_IIDS, out);
    }
    #[cfg(windows)]
    if thin::on() {
        let mut list = boxed(kind, pipeline, true);
        list.thin.begin(kind, pipeline);
        return object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    }
    object::hand_out(LIST, boxed(kind, pipeline, false), iid, &LIST_IIDS, out)
}

/// The console's list type of the copy (DMA) lists. They have methods of their own (copies, writes, waits
/// of 64 bits, LZ coding, markers), so they must not get the graphics list's table.
pub(crate) const DMA_LIST: u32 = 16;

/// A list; with `thin` one whose calls are written down (it has no host list).
fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    #[cfg(not(windows))]
    let _ = thin;
    let dma = kind == DMA_LIST;
    let list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            _ if dma => Object::new(if crate::device::newer() { &NEWER_DMA_FUNCTIONS } else { &DMA_FUNCTIONS }),
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            #[cfg(windows)]
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
            #[cfg(windows)]
            (false, true) => Object::new(&THIN_FUNCTIONS),
            #[cfg(not(windows))]
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        host: crate::host::host().filter(|_| !thin && !dma).and_then(|h| match h.new_list() {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "no host command list");
                None
            }
        }),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        thin: Default::default(),
        #[cfg(windows)]
        bound_pipeline: std::sync::atomic::AtomicUsize::new(pipeline as usize),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    list
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    let _called = crate::timeline::span("the title's Close");
    #[cfg(windows)]
    {
        if !this.is_null() {
            // SAFETY: `this` is one of our lists.
            unsafe { &*this.cast::<List>() }
                .bound_pipeline
                .store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(host) = host_list(this) {
            host.close();
        }
    }
    S_OK
}
#[inline(always)]
fn reset_inner(this: This, allocator: This, pipeline: This, entry: usize) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    // A wait recorded and never submitted goes with the recording.
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(list, _)| list != this as usize);
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.earlier.clear();
        list.gate.clear();
        list.bound_pipeline
            .store(pipeline as usize, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(windows)]
    with_state!(
        this,
        "a long list call: Reset",
        [entry, reset_inner as *const () as usize],
        |host, state| {
            host.reset();
            state.reset(pipeline);
        }
    );
    crate::pipeline::bound(pipeline);
    #[cfg(not(windows))]
    let _ = (this, entry);
    S_OK
}

extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    reset_inner(this, allocator, pipeline, reset as *const () as usize)
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            let (texture, before) = list.transition(b.first, wanted)?;
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(crate::host::legal_state(texture, wanted)),
            })
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            flags: host_flags(b),
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(b.first)?,
                }
            },
            flags: host_flags(b),
            ..*b
        }),
        _ => None,
    }
}

/// Leonida: with the title's unordered access barrier on a depth texture that has a stencil plane, the same
/// barrier on its depth plane's twin ([`crate::resource::twin_plane_resource`]), which shaders write through
/// unordered access views of that plane as well; [`host_barrier`] names the colour twin alone.
///
/// The tiled lighting writes its material classes through the depth plane, so with the barrier on one twin a
/// later pass could read classes still being written, or the frame before's, and the deferred lighting shaded
/// tiles with the wrong class: a dark patch with blocky edges on a wall. After KyleS98/VIctory-Neo d533ce6, taken
/// there from sub-north/Subsystem 664d7ec6 ("Wait for a depth plane's twin in a UAV barrier", GPL-3.0), whose
/// tracer (gtport646, on an RTX 4090) saw the patch in 2 launches of 5 before and in none of 25 after.
#[cfg(windows)]
fn plane_twin_barrier(b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    if b.kind != 2 || b.first.is_null() {
        return None;
    }
    let plane = crate::resource::twin_plane_resource(b.first)?;
    Some(Barrier { first: plane.as_raw().cast_const().cast(), flags: host_flags(b), ..*b })
}

/// Leonida: the flags of an unordered access or aliasing barrier as the host's D3D12 takes them. The public API
/// has no flag for these two kinds (a split barrier is for transitions; the flags value must be none), while
/// the console's flags are bit 0 (begin only), bit 1 (end only) and bit 16 (do not flush the pipeline).
/// Passed on as they were, they made the host's debug layer fail the call. The split is dropped, not
/// translated: the host has no split form for these kinds, so bits 0 and 1 both become 0 and the begin half and
/// the end half each go as a whole barrier, at least as strong as the split form (one more barrier for each pair).
/// `LEONIDA_BARRIER_CONSOLE_FLAGS=0` passes the flags on again (the earlier behaviour).
#[cfg(windows)]
fn host_flags(b: &Barrier) -> u32 {
    host_flags_with(b, crate::toggled!("LEONIDA_BARRIER_CONSOLE_FLAGS"))
}

/// [`host_flags`] with the switch given. Counts and notes (once for each kind and value, at most
/// [`FLAGS_NOTED`] of them) a flag that is dropped, so that a run says whether the title sends any.
#[cfg_attr(not(windows), allow(dead_code))]
fn host_flags_with(b: &Barrier, drop_console_flags: bool) -> u32 {
    if !drop_console_flags || b.flags == 0 || !matches!(b.kind, 1 | 2) {
        return b.flags;
    }
    note_dropped_flags(b.kind, b.flags);
    0
}

/// How many different (kind, flags) pairs are written to the log.
const FLAGS_NOTED: usize = 8;

/// Barriers whose flags were dropped, and the pairs already noted.
static DROPPED_FLAGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NOTED_FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static NOTED_FLAGS: std::sync::Mutex<Vec<(u32, u32)>> = std::sync::Mutex::new(Vec::new());

fn note_dropped_flags(kind: u32, flags: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let total = DROPPED_FLAGS.fetch_add(1, Relaxed) + 1;
    if NOTED_FULL.load(Relaxed) {
        return;
    }
    let Ok(mut noted) = NOTED_FLAGS.lock() else { return };
    if noted.len() < FLAGS_NOTED && !noted.contains(&(kind, flags)) {
        noted.push((kind, flags));
        if noted.len() == FLAGS_NOTED {
            NOTED_FULL.store(true, Relaxed);
        }
        tracing::info!(
            kind,
            flags = format_args!("{flags:#x}"),
            total,
            "a console flag dropped from a barrier the host takes with none (LEONIDA_BARRIER_CONSOLE_FLAGS=0 keeps it)"
        );
    }
}

/// Whether a wait for every earlier shader write that the title asks for is
/// recorded into its host list (`crate::draw::State::wait_for_writes`; always,
/// unless `LEONIDA_BARRIER_MERGE=1`).
#[cfg(windows)]
fn wait_for_writes(this: This) -> bool {
    let mut needed = true;
    with_state_untimed(this, |list, state| needed = state.wait_for_writes(list));
    needed
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Returns the console's barrier "actions" (none), as the 64 bits the method returns.
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u64 {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        measure_call!(
            this,
            "a long list call: ResourceBarrier",
            [barrier as *const () as usize, 0],
            || {
            if count > 0 {
                with_state_untimed(this, |_, state| state.synced());
            }
            // SAFETY: the title passes `count` barriers.
            let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
            let mut host: Vec<Barrier> = barriers
                .iter()
                .flat_map(|b| host_barrier(list, b).into_iter().chain(plane_twin_barrier(b)))
                .collect();
            // Buffers have host copies, not resources the barrier can name:
            // a barrier on one waits for every shader write before it (unless
            // the list has nothing to wait for: `State::wait_for_writes`).
            if barriers.iter().any(|b| {
                b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
            }) && wait_for_writes(this)
            {
                host.push(UAV_BARRIER);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
            }
            if !host.is_empty() {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
                const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
                // SAFETY: the same layout; borrowed resource pointers, never
                // released through this slice.
                let host = unsafe {
                    std::slice::from_raw_parts(
                        host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                        host.len(),
                    )
                };
                // SAFETY: an open list and live resources.
                unsafe { list.list.ResourceBarrier(host) };
            }
        });
    }
    0
}

/// What the title gives its upscale (`ffxDispatch`, Series S), as plain words
/// so that a list whose calls are only written down (`LEONIDA_THIN=1`) can
/// carry it to the thread that records.
#[derive(Clone, Copy, Debug, Default)]
pub struct Upscale {
    pub colour: u64,
    pub depth: u64,
    pub motion: u64,
    pub exposure: u64,
    pub output: u64,
    pub render: [u32; 2],
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub reset: bool,
    pub pre_exposure: f32,
    pub near: f32,
    pub far: f32,
    pub frame_ms: f32,
    /// DLSS where it can (`crate::dlss`, the `dlss` feature), else a stretch.
    pub dlss: bool,
    /// Whether the motion vectors still contain camera jitter
    /// (`FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION`).
    pub mv_jittered: bool,
    /// AMD's PC FSR 4 upscaler where it can (`crate::fsr4`, `LEONIDA_UPSCALE=fsr4`), else a stretch.
    pub fsr4: bool,
    /// The camera's vertical field of view in radians, as the title gives its upscale (FSR 4 takes it).
    pub fov: f32,
}

impl Upscale {
    pub(crate) const WORDS: usize = 11;

    pub(crate) fn to_words(self) -> [u64; Self::WORDS] {
        let pair = |a: f32, b: f32| u64::from(a.to_bits()) | u64::from(b.to_bits()) << 32;
        [
            self.colour,
            self.depth,
            self.motion,
            self.exposure,
            self.output,
            u64::from(self.render[0]) | u64::from(self.render[1]) << 32,
            pair(self.jitter[0], self.jitter[1]),
            pair(self.motion_scale[0], self.motion_scale[1]),
            pair(self.pre_exposure, self.frame_ms),
            pair(self.near, self.far),
            // Bits 0 reset, 1 DLSS, 2 motion vectors jittered, 3 FSR 4; the field of view in the high half.
            u64::from(self.reset)
                | u64::from(self.dlss) << 1
                | u64::from(self.mv_jittered) << 2
                | u64::from(self.fsr4) << 3
                | u64::from(self.fov.to_bits()) << 32,
        ]
    }

    pub(crate) fn from_words(w: &[u64]) -> Option<Self> {
        if w.len() < Self::WORDS {
            return None;
        }
        let pair = |v: u64| [f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32)];
        let [pre_exposure, frame_ms] = pair(w[8]);
        let [near, far] = pair(w[9]);
        Some(Self {
            colour: w[0],
            depth: w[1],
            motion: w[2],
            exposure: w[3],
            output: w[4],
            render: [w[5] as u32, (w[5] >> 32) as u32],
            jitter: pair(w[6]),
            motion_scale: pair(w[7]),
            pre_exposure,
            frame_ms,
            near,
            far,
            reset: w[10] & 1 != 0,
            dlss: w[10] & 2 != 0,
            mv_jittered: w[10] & 4 != 0,
            fsr4: w[10] & 8 != 0,
            fov: f32::from_bits((w[10] >> 32) as u32),
        })
    }
}

/// The flags the title made its upscale context with (its `ffxCreateContext`, `leonida_hle`'s `ffx.rs`), with bit
/// 32 set once one was seen: the PC FSR 4 context is made with them (`crate::fsr4`), as the title asked its own.
static UPSCALE_CREATE_FLAGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes the flags of the title's upscale context ([`UPSCALE_CREATE_FLAGS`]).
pub fn note_upscale_create_flags(flags: u32) {
    UPSCALE_CREATE_FLAGS.store(1 << 32 | u64::from(flags), std::sync::atomic::Ordering::Relaxed);
}

/// The flags of the title's upscale context, if it made one.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn upscale_create_flags() -> Option<u32> {
    let v = UPSCALE_CREATE_FLAGS.load(std::sync::atomic::Ordering::Relaxed);
    (v >> 32 != 0).then_some(v as u32)
}

/// DLSS's quality mode (`PerfQualityValue`: 0 performance, 1 balanced, 2 quality, 3 ultra performance) for an
/// upscale from `render` lines to `output` lines, by the modes' own ratios (2/3, 0.58, 1/2, 1/3): 2160 lines from
/// 1440 are quality, from 1296 or 1253 balanced, from 1080 performance, from 720 ultra performance. Anything from
/// 0.62 up is quality, as every upscale was before the mode followed the sizes (Series S: 720 lines to 1080).
#[cfg_attr(not(all(windows, feature = "dlss")), allow(dead_code))]
pub(crate) fn dlss_mode(render: u32, output: u32) -> i32 {
    let ratio = f64::from(render) / f64::from(output.max(1));
    match ratio {
        r if r >= 0.62 => 2,
        r if r >= 0.54 => 1,
        r if r >= 0.42 => 0,
        _ => 3,
    }
}

/// The title's upscale in place of its own FidelityFX passes (slow translated
/// for 32-lane cards): DLSS if asked for and it can, else a plain stretch of
/// the colour input over the output (`crate::stretch`, from
/// CuteBooty/leonida-8gb). With `LEONIDA_THIN=1` it is written down with the
/// list's other calls and recorded by the thread that records them. False if
/// it could not be recorded or written down.
#[cfg(windows)]
#[inline(always)]
pub fn upscale(this: *const std::ffi::c_void, up: &Upscale) -> bool {
    let this: This = this.cast();
    if this.is_null() || up.colour == 0 || up.output == 0 {
        return false;
    }
    if thin::on() {
        return thin::upscale(this, up);
    }
    upscale_now(this, up)
}

/// [`upscale`], recorded now on the host list behind `this`.
#[cfg(windows)]
#[inline(never)]
pub(super) fn upscale_now(this: This, up: &Upscale) -> bool {
    const SHADER_READ: u32 = 0x40;
    const UNORDERED: u32 = 0x8;
    let t = |a: u64| -> This { a as This };
    let (colour, output) = (t(up.colour), t(up.output));
    let mut done = false;
    with_state!(
        this,
        "a long list call: upscale",
        [upscale_now as *const () as usize, upscale as *const () as usize],
        |list, state| {
        let (Some(to), Some(from), Some(host)) = (
            crate::resource::host_resource(output),
            crate::resource::host_resource(colour),
            crate::host::host(),
        ) else {
            return;
        };
        ensure_state(list, colour, SHADER_READ);
        ensure_state(list, output, UNORDERED);
        // AMD's PC FSR 4 (`LEONIDA_UPSCALE=fsr4`): only on an AMD adapter, and anything it cannot do (no DLL, a
        // refused context, a refused dispatch) leaves this upscale to the stretch below.
        if up.fsr4 {
            let input = |a: u64| {
                let r = t(a);
                crate::resource::host_resource(r).inspect(|_| ensure_state(list, r, SHADER_READ))
            };
            let inputs = crate::fsr4::Inputs {
                colour: from,
                depth: input(up.depth),
                motion: input(up.motion),
                exposure: input(up.exposure),
                output: to,
                jitter: up.jitter,
                motion_scale: up.motion_scale,
                render: up.render,
                reset: up.reset,
                pre_exposure: up.pre_exposure,
                near: up.near,
                far: up.far,
                frame_ms: up.frame_ms,
                fov: up.fov,
            };
            done = crate::fsr4::record(host.adapter_vendor_id(), &host.device, &list.list, &inputs);
            // Frame generation's inputs, as for a stretched upscale: the title's depth, motion vectors and jitter.
            if done && crate::fg::collecting() {
                // SAFETY: a live resource.
                let colour = unsafe { from.GetDesc() };
                crate::fg::tag_plain(up, [colour.Width as u32, colour.Height]);
            }
        }
        #[cfg(feature = "dlss")]
        if !done && up.dlss {
            let input = |a: u64| {
                let r = t(a);
                crate::resource::host_resource(r).inspect(|_| ensure_state(list, r, SHADER_READ))
            };
            let inputs = crate::dlss::Inputs {
                colour: from,
                depth: input(up.depth),
                motion: input(up.motion),
                exposure: input(up.exposure),
                output: to,
                jitter: up.jitter,
                motion_scale: up.motion_scale,
                render: up.render,
                reset: up.reset,
                pre_exposure: up.pre_exposure,
                near: up.near,
                far: up.far,
                frame_ms: up.frame_ms,
                mv_jittered: up.mv_jittered,
            };
            done = crate::dlss::record(&host.device, &list.list, &inputs);
            if done {
                // LOCAL (11/26): frame generation's depth and motion vectors (crate::fg).
                crate::fg::note_titles(up.depth, up.motion);
            }
        }
        if !done {
            done = crate::stretch::record_stretch(&host.device, &list.list, to, from, up.render);
            // Frame generation's inputs from a stretched upscale as well (a DLSS one notes them itself): the
            // title's depth, motion vectors and jitter are the same whoever makes the output.
            if done && crate::fg::collecting() {
                // SAFETY: a live resource.
                let colour = unsafe { from.GetDesc() };
                crate::fg::tag_plain(up, [colour.Width as u32, colour.Height]);
            }
        }
        if done {
            crate::texture::host_written(output);
        }
        // Diagnostics (the black world of DLSS on Series X): for the first upscales, the output's title memory
        // and every title texture placed in it, through which later passes may read what the upscale wrote.
        #[cfg(feature = "diagnostics")]
        {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if done
                && SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3
                && let Some((at, desc)) = crate::resource::texture_memory(output)
            {
                // SAFETY: the description's 56 bytes in the layout of its words.
                let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
                let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
                let sharing: Vec<String> = crate::resource::textures_overlapping(at as u64, bytes)
                    .into_iter()
                    .map(|(t, a, w, h, f, written)| {
                        format!("{t:#x} at {a:#x} {w}x{h} f{f}{}", if written { " written" } else { " filled" })
                    })
                    .collect();
                tracing::info!(
                    output = format_args!("{:#x}", output as usize),
                    at = format_args!("{:#x}", at as usize),
                    bytes,
                    width = words[4],
                    height = words[6],
                    format = words[8],
                    ?sharing,
                    "the upscale's output and the title textures in its memory"
                );
            }
        }
        state.replay(list);
    });
    done
}

/// For the upscale probe (`LEONIDA_UPSCALE_PROBE=1`): each title texture's
/// host copy as `WxH fmt N` (DXGI format number), or `none`.
#[cfg(windows)]
pub fn upscale_inputs(textures: &[*const std::ffi::c_void]) -> Vec<String> {
    textures
        .iter()
        .map(|&t| match crate::resource::host_resource(t.cast()) {
            Some(r) => {
                // SAFETY: a live host resource.
                let d = unsafe { r.GetDesc() };
                format!("{}x{} fmt {}", d.Width, d.Height, d.Format.0)
            }
            None => "none".to_owned(),
        })
        .collect()
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    if let Some((texture, before)) = list.transition(resource, state) {
        let state = crate::host::legal_state(texture, state);
        let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A copy of title memory that `list` records: on the card at its place in
/// the list ([`crate::host::HostList::place_copy`]), or at submission.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    if list.place_copy(to as usize, from as usize, len) {
        with_state_untimed(this, |_, state| state.copied());
    } else {
        list.defer_copy(to, from, len);
    }
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        measure_call!(
            this,
            "a long list call: CopyBufferRegion",
            [copy_buffer_region as *const () as usize, 0],
            || {
                buffer_copy(this, list, to, from, len as usize);
            }
        );
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

/// A texture's shape for [`clip_to_destination`]: its DXGI format, width,
/// height, depth or array size, levels and whether it is 3D.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug)]
struct Shape {
    format: u32,
    width: u64,
    height: u32,
    depth_or_array: u32,
    levels: u32,
    volume: bool,
}

#[cfg(any(windows, test))]
impl Shape {
    /// The width, height and depth of subresource `sub`, in texels.
    fn level(&self, sub: u32) -> [u64; 3] {
        let level = sub % self.levels.max(1);
        let depth = if self.volume { (u64::from(self.depth_or_array) >> level).max(1) } else { 1 };
        [(self.width >> level).max(1), (u64::from(self.height) >> level).max(1), depth]
    }
}

/// Whether a texture to texture copy whose region does not fit its
/// destination level is cut to what fits (on; `LEONIDA_COPY_CLIP=0`: passed
/// on whole, as before).
///
/// The title compresses its baked decorations block by block into a 32x32
/// R32G32_UINT (BC1) or R32G32B32A32_UINT (BC3, BC7) scratch texture for
/// every level of the result and copies the whole scratch, with no box, into
/// each level of the block-compressed texture, the 16x16 to 2x2 block levels
/// too. Such a copy is not one the host allows (the source region must fit
/// the destination subresource), and those levels kept what title memory
/// held when the texture was first uploaded: other textures' bytes, a colour
/// that differs from run to run where a character's skin is seen from a few
/// metres (the fork's prison guard's tattooed arm). That the console cuts
/// such a copy to the destination is the fork's reading of what the title
/// does, not something measured on a console.
///
/// From edsuuu/VI-BR-PORT 7377418 (edsuuu), GPL-3.0.
#[cfg(windows)]
fn copy_clip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_COPY_CLIP").is_none_or(|v| v != "0"))
}

/// The source box of a texture to texture copy of `source`'s subresource
/// `src_sub` (`source_box`, `None` for all of it) into `destination`'s
/// `dst_sub` at `at`, cut to what fits that level: `Some(None)` or the box
/// given when it fits as it is, `Some(Some(box))` cut, `None` when nothing
/// fits. Sizes are compared in elements (blocks of a block-compressed
/// format, texels of another), as the host copies between a compressed
/// format and an uncompressed one of the block's size: one texel to one
/// block. Formats [`crate::resource::element`] does not know are left as
/// they are.
#[cfg(any(windows, test))]
fn clip_to_destination(
    destination: Shape,
    dst_sub: u32,
    at: [u32; 3],
    source: Shape,
    src_sub: u32,
    source_box: Option<[u32; 6]>,
) -> Option<Option<[u32; 6]>> {
    let (Some((_, to_block)), Some((_, from_block))) =
        (crate::resource::element(destination.format), crate::resource::element(source.format))
    else {
        return Some(source_box);
    };
    let to_level = destination.level(dst_sub);
    let from_level = source.level(src_sub);
    // (Depth is never in blocks.)
    let to_blocks = [to_block, to_block, 1];
    let from_blocks = [from_block, from_block, 1];
    let whole = [0, 0, 0, from_level[0] as u32, from_level[1] as u32, from_level[2] as u32];
    let given = source_box.unwrap_or(whole);
    let mut cut = given;
    for axis in 0..3 {
        // Elements of the destination level from the corner on.
        let room = to_level[axis].div_ceil(to_blocks[axis]).saturating_sub(u64::from(at[axis]) / to_blocks[axis]);
        if room == 0 {
            return None;
        }
        let (start, end) = (u64::from(given[axis]), u64::from(given[axis + 3]));
        let elements = end.saturating_sub(start).div_ceil(from_blocks[axis]);
        if elements > room {
            // The source's own level edge stays the end where it comes first
            // (a block-compressed level smaller than a block).
            cut[axis + 3] = (start + room * from_blocks[axis]).min(from_level[axis]) as u32;
        }
    }
    Some((cut != given).then_some(cut).or(source_box))
}

/// Texture to texture copies cut to their destination level
/// ([`clip_to_destination`]) and those left out because nothing of them
/// fit, since the start.
#[cfg(windows)]
pub(crate) static CLIPPED_COPIES: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline(always)]
fn copy_resource_inner(this: This, dst: This, src: This, entry: usize) {
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        measure_call!(
            this,
            "a long list call: CopyResource",
            [entry, copy_resource_inner as *const () as usize],
            || {
            if let (Some(to), Some(from)) = (
                crate::resource::host_resource(dst),
                crate::resource::host_resource(src),
            ) {
                if unlike(dst, src) {
                    return;
                }
                // Two title textures over the same memory have one host
                // texture between them: the copy would be of that texture onto
                // itself, which the host does not allow, and it would change
                // nothing. It was recorded all the same, with the texture left
                // in the source state as the copy's destination (run 205's
                // debug layer: "CopyResource with its destination in the
                // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
                // Only the two state changes and the copy are left out: what
                // is noted of the textures stays as it was. After
                // triippywhale 6e502b3b.
                let same = windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from);
                // A source the title fills itself is uploaded first (upstream
                // PR #671): a copy read whatever the host texture held.
                if crate::texture::title_written(from) {
                    crate::texture::upload(list, src, from);
                }
                // Depth textures shaders also write: what they wrote, first.
                list.twin_use(dst, false, true);
                list.twin_use(src, false, false);
                // A destination made level by level gets its levels' memory
                // ahead of this list (`crate::tiles`).
                crate::texture::card_writes(list, dst, to, None);
                crate::texture::host_written(dst);
                crate::texture::host_write_listed(list, dst, to);
                if same {
                    SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::info!(
                            ?dst,
                            ?src,
                            "a copy between two title textures that share one host texture is left out: the first one"
                        );
                    });
                    return;
                }
                ensure_state(list, dst, COPY_DEST);
                ensure_state(list, src, COPY_SOURCE);
                #[cfg(feature = "diagnostics")]
                list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
                // SAFETY: an open list and live textures.
                unsafe { list.list.CopyResource(to, from) };
                // Into title memory too, as the console's copy (`crate::texback`).
                if crate::texture::title_written(to) {
                    list.texture_copied(dst, None);
                }
            } else if let (Some((to, a)), Some((from, b))) = (
                crate::resource::buffer_bytes(dst),
                crate::resource::buffer_bytes(src),
            ) {
                buffer_copy(this, list, to, from, a.min(b) as usize);
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, entry);
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    copy_resource_inner(this, dst, src, copy_resource as *const () as usize);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource_inner(this, dst, src, copy_resource_x as *const () as usize);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
#[allow(clippy::too_many_arguments)] // the method's own arguments plus its entry anchor
#[inline(always)]
fn copy_texture_region_inner(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    entry: usize,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        measure_call!(
            this,
            "a long list call: CopyTextureRegion",
            [entry, copy_texture_region_inner as *const () as usize],
            || {
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `LEONIDA_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = read_back(list, dst, x, y, z, src, source_box);
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        if unlike(dst.resource, src.resource) {
            return;
        }
        let mut from = src;
        // Both sides are the same subresource of one host texture (set below).
        let mut same = false;
        // The source texture's host description, for `clip_to_destination`.
        let mut source_desc = None;
        let _upload; // keeps the source alive while this call records it
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let buffer = match list.place_source(data as usize, bytes as usize) {
                // What shaders wrote to it, at this place of the list.
                Some(buffer) => buffer,
                None => {
                    let Some((buffer, staging)) = list.upload(host, bytes) else {
                        return;
                    };
                    // The list owns this mapped D3D12 upload buffer. Wine can
                    // report its address as MEM_FREE, so use the host-upload
                    // path.
                    list.defer_fill_buffer(&buffer, staging, data, bytes as usize);
                    buffer
                }
            };
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = 0;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes));
            }
            _upload = buffer;
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            // The same subresource of one host texture on both sides (two
            // title textures over one memory): not a copy the host allows.
            // The states and the copy are left out below; the rest is
            // noted as before.
            same = texture.as_raw() == to.as_raw()
                && src.kind != FOOTPRINT
                && dst.kind != FOOTPRINT
                && src.footprint.offset as u32 == dst.footprint.offset as u32;
            list.twin_use(src.resource, false, false);
            if crate::texture::title_written(texture) {
                crate::texture::upload(list, src.resource, texture);
            }
            if !same {
                ensure_state(list, src.resource, COPY_SOURCE);
            }
            if copy_clip() && dst.kind != FOOTPRINT {
                // SAFETY: a live resource.
                source_desc = Some(unsafe { texture.GetDesc() });
            }
            from.resource = texture.as_raw().cast_const().cast();
        }
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        // The first copy into a texture of the title's: what it does not
        // write is zeros, as in a texture that was an allocation of its own
        // (`LEONIDA_COPY_OVER_TITLE=title`: what title memory holds, which
        // may be another texture's: specks on the waitress's forehead were
        // left in run n04). (The host
        // copy is cut from a block and held whatever lay there, and no
        // upload is made once a copy wrote it: the atlas the title copies
        // its baked decorations into, a 2048x2048 BC3 texture of which a
        // bake writes 256x256 at most, was drawn over a character's face
        // with other textures' bytes wherever nothing was baked, runs n01 and
        // textures-1.)
        static OVER: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let over = *OVER.get_or_init(|| match std::env::var("LEONIDA_COPY_OVER_TITLE").as_deref() {
            Ok("0") => 0,
            Ok("title") => 1,
            _ => 2,
        });
        if over != 0 && crate::texture::title_written(to) && !crate::texture::host_wrote(dst.resource as usize) {
            // One a list uploaded, or a draw sampled, holds the title's.
            if over == 2 && !list.used(dst.resource as usize) && !crate::texture::is_staged(dst.resource) {
                if let Some(host) = crate::host::host() {
                    ensure_state(list, dst.resource, COPY_DEST);
                    let _ = list.first_use(dst.resource as usize);
                    crate::texture::zeros(list, host, to);
                }
            } else {
                crate::texture::upload(list, dst.resource, to);
            }
            // (Done before the title's copy writes over it.)
            if list.used(dst.resource as usize) {
                ensure_state(list, dst.resource, COPY_SOURCE);
            }
        }
        // A destination made level by level gets the level's memory ahead
        // of this list (`crate::tiles`): the title's bake copies each level
        // of its result into a block-compressed texture of that kind, and
        // a copy into a level without memory is dropped.
        crate::texture::card_writes(list, dst.resource, to, Some(dst.footprint.offset as u32));
        crate::texture::host_written(dst.resource);
        crate::texture::host_write_listed(list, dst.resource, to);
        if same {
            SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        ensure_state(list, dst.resource, COPY_DEST);
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let mut host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        // A region larger than the destination level, cut to it
        // (`copy_clip`); the cut box lives until the copy is recorded.
        let mut cut_box = None;
        if let Some(from_desc) = source_desc {
            use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE3D};
            let shape = |d: &D3D12_RESOURCE_DESC| Shape {
                format: d.Format.0 as u32,
                width: d.Width,
                height: d.Height,
                depth_or_array: u32::from(d.DepthOrArraySize),
                levels: u32::from(d.MipLevels),
                volume: d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            };
            // SAFETY: a live texture; the box is the title's or null.
            let (to_desc, given) = unsafe { (to.GetDesc(), host_box.map(|b| b.cast::<[u32; 6]>().read_unaligned())) };
            let clipped = clip_to_destination(
                shape(&to_desc),
                dst.footprint.offset as u32,
                [x, y, z],
                shape(&from_desc),
                src.footprint.offset as u32,
                given,
            );
            let counted = |i: usize| {
                let n = CLIPPED_COPIES[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    tracing::info!(
                        copies = n,
                        destination = format_args!(
                            "{}x{} f{} sub {}",
                            to_desc.Width,
                            to_desc.Height,
                            to_desc.Format.0,
                            dst.footprint.offset as u32
                        ),
                        at = ?[x, y, z],
                        source = format_args!(
                            "{}x{} f{} sub {}",
                            from_desc.Width,
                            from_desc.Height,
                            from_desc.Format.0,
                            src.footprint.offset as u32
                        ),
                        given = ?given,
                        cut = ?clipped,
                        "a texture copy larger than its destination level was {} (LEONIDA_COPY_CLIP)",
                        if i == 0 { "cut to it" } else { "left out: nothing of it fits" }
                    );
                }
            };
            match clipped {
                None => {
                    counted(1);
                    return;
                }
                Some(Some(b)) if Some(b) != given => {
                    counted(0);
                    cut_box = Some(b);
                }
                _ => {}
            }
        }
        if let Some(b) = &cut_box {
            host_box = Some(std::ptr::from_ref(b).cast::<D3D12_BOX>());
        }
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's, ours or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?} subresources {} from {}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint),
                    // (Last, for readers of the older lines: the levels the
                    // "sub/kind" above never showed.)
                    dst.footprint.offset as u32,
                    src.footprint.offset as u32
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's or `cut_box` (same layout).
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            )
        };
        // Into title memory too, as the console's copy (`crate::texback`): the
        // level it wrote.
        if crate::texture::title_written(to) {
            list.texture_copied(dst.resource, Some(dst.footprint.offset as u32));
        }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box, entry);
}

extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    copy_texture_region_inner(
        this,
        dst,
        x,
        y,
        z,
        src,
        source_box,
        copy_texture_region as *const () as usize,
    );
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("LEONIDA_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    let buffer = host.read_back_buffer(size).ok_or("no read-back buffer")?;
    // As a texture source of any copy: what shaders wrote to a depth twin
    // and what the title wrote itself first, then the state.
    list.twin_use(src.resource, false, false);
    if crate::texture::title_written(texture) {
        crate::texture::upload(list, src.resource, texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region_inner(
        this,
        dst,
        x,
        y,
        z,
        src,
        source_box,
        copy_texture_region_x as *const () as usize,
    );
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        measure_call!(
            this,
            "a long list call: ResolveSubresource",
            [resolve as *const () as usize, 0],
            || {
            use windows::Win32::Foundation::RECT;
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
            };
            use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
            use windows::core::Interface;
            const RESOLVE_DEST: u32 = 0x1000;
            const RESOLVE_SOURCE: u32 = 0x2000;
            if unlike(dst, src) {
                return;
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            // As for a copy (`crate::tiles`).
            crate::texture::card_writes(list, dst, to, Some(dst_sub));
            ensure_state(list, dst, RESOLVE_DEST);
            ensure_state(list, src, RESOLVE_SOURCE);
            crate::texture::host_written(dst);
            crate::texture::host_write_listed(list, dst, to);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
            // SAFETY: an open list and live textures; the region is inside both.
            unsafe {
                let (a, b) = (to.GetDesc(), from.GetDesc());
                let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
                if (a.Width, a.Height) == (b.Width, b.Height) {
                    list.list
                        .ResolveSubresource(to, dst_sub, from, src_sub, format);
                } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                    // The console clips a larger source to the destination.
                    let rect = RECT {
                        left: 0,
                        top: 0,
                        right: a.Width.min(b.Width) as i32,
                        bottom: a.Height.min(b.Height) as i32,
                    };
                    list1.ResolveSubresourceRegion(
                        to,
                        dst_sub,
                        0,
                        0,
                        from,
                        src_sub,
                        Some(&rect),
                        format,
                        D3D12_RESOLVE_MODE_AVERAGE,
                    );
                }
            }
            // Into title memory too, as the console's resolve (`crate::texback`).
            if crate::texture::title_written(to) {
                list.texture_copied(dst, Some(dst_sub));
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        measure_call!(
            this,
            "a long list call: ClearRenderTargetView",
            [clear_rtv as *const () as usize, 0],
            || {
            let Some(record) = crate::descriptor::rtv_record(handle) else {
                return;
            };
            let (Some(texture), Some(host)) = (
                crate::resource::host_resource(record.resource),
                crate::host::host(),
            ) else {
                return;
            };
            // SAFETY: the title passes four floats (null is tolerated).
            let Some(color) = (unsafe { color.as_ref() }) else {
                return;
            };
            let rects = (count > 0 && !rects.is_null()).then(|| {
                // SAFETY: the title passes `count` rectangles, laid out as the host's.
                unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
            });
            const RENDER_TARGET: u32 = 0x4;
            let rtv = host.rtv(Some(texture), record.desc().as_ref());
            // SAFETY: an open list, a fresh view of a live texture.
            unsafe {
                if let Some((_, before)) = list.transition(record.resource, RENDER_TARGET) {
                    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                    list.list.ResourceBarrier(&[crate::host::transition(
                        texture,
                        State(before as i32),
                        State(RENDER_TARGET as i32),
                    )]);
                }
                list.list.ClearRenderTargetView(rtv, color, rects);
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        measure_call!(
            this,
            "a long list call: ClearDepthStencilView",
            [clear_dsv as *const () as usize, 0],
            || {
            use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
            let Some(record) = crate::descriptor::dsv_record(handle) else {
                return;
            };
            let (Some(texture), Some(host)) = (
                crate::resource::host_resource(record.resource),
                crate::host::host(),
            ) else {
                return;
            };
            let rects = (count > 0 && !rects.is_null()).then(|| {
                // SAFETY: the title passes `count` rectangles, laid out as the host's.
                unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
            });
            const DEPTH_WRITE: u32 = 0x10;
            // A depth texture shaders also write: what they wrote, first (the
            // clear may be of one slice or of some rectangles).
            list.twin_use(record.resource, false, true);
            ensure_state(list, record.resource, DEPTH_WRITE);
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let dsv = host.dsv(texture, record.depth_desc().as_ref());
            // SAFETY: an open list, a fresh view of a live texture.
            unsafe {
                list.list
                    .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects)
            };
        });
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        measure_call!(
            this,
            "a long list call: CopyMemoryToMemoryX",
            [copy_memory as *const () as usize, 0],
            || {
                let len = len as usize;
                if list.place_copy(dst as usize, src as usize, len) {
                    with_state_untimed(this, |_, state| state.copied());
                    return;
                }
                list.defer(move || {
                    if crate::texture::committed(src as *const u8, len)
                        && crate::texture::committed(dst as *const u8, len)
                    {
                        // SAFETY: both ranges are committed title memory.
                        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
                    }
                });
            }
        );
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    count_dispatch();
    #[cfg(windows)]
    with_state!(
        this,
        "a long list call: DispatchX",
        [dispatch_x as *const () as usize, 0],
        |list, s| s.dispatch(list, x, y, z, flags)
    );
    #[cfg(not(windows))]
    let _ = (this, x, y, z, flags);
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    {
        if !this.is_null() {
            // SAFETY: the title passes one of our lists.
            unsafe { &*this.cast::<List>() }
                .bound_pipeline
                .store(pipeline as usize, std::sync::atomic::Ordering::Relaxed);
        }
        with_state!(
            this,
            "a long list call: SetPipelineState",
            [set_pipeline as *const () as usize, 0],
            |_, state| state.set_pipeline(pipeline)
        );
    }
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        measure_call!(
            this,
            "a long list call: Sync",
            [sync as *const () as usize, 0],
            || {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
                with_state_untimed(this, |_, state| state.synced());
                // (Not where the list has nothing to wait for:
                // `State::wait_for_writes`.)
                let needed = wait_for_writes(this);
                #[cfg(feature = "diagnostics")]
                {
                    // The shapes of the title's calls, each once.
                    static SEEN: std::sync::Mutex<Vec<(u32, u32, bool)>> = std::sync::Mutex::new(Vec::new());
                    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    let shape = (flags, control, address == 0);
                    if seen.len() < 64 && !seen.contains(&shape) {
                        seen.push(shape);
                        tracing::info!(
                            flags = format_args!("{flags:#x}"),
                            control = format_args!("{control:#x}"),
                            address = format_args!("{address:#x}"),
                            size = format_args!("{size:#x}"),
                            "a pipeline sync"
                        );
                    }
                    crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
                }
                if needed {
                    // SAFETY: the same layout; no resource named.
                    let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
                    // SAFETY: an open list.
                    unsafe { list.list.ResourceBarrier(&[barrier]) };
                }
            }
        );
    }
    let _ = (this, flags, control, address, size);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset_inner(this, allocator, pipeline, reset_x as *const () as usize)
}

#[cfg(windows)]
use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Newer lists' 0x470 `OMSetSampleMaskX(mask)`, from the title's state flush: which samples of
/// each pixel of a 2x2 quad the draws after it may write, 16 bits a pixel (the console's
/// `PA_SC_AA_MASK_X0Y0_X1Y0` and `_X0Y1_X1Y1`). The title fades between an object's levels of
/// detail with it: the two levels are drawn with complementary masks, a pixel of each quad more
/// every few frames. Ignored, both levels drew every pixel and the object flickered between them
/// while it faded (expected to be the plants and trees that flicker; not confirmed in a run yet).
///
/// The host's targets have one sample, so a pixel is kept by its sample 0 bit
/// (`leonida_shader::emit::quad_pixels`). A host pipeline's sample mask is per sample and the
/// same for every pixel, so a draw under a mask that leaves pixels out takes its pipeline's
/// masked twin, whose pixel shader discards them by a dword of its root constants
/// (`leonida_shader::emit::USER_PIXEL_MASK`, `State::graphics_pipeline`); the twin is made on the
/// first such draw, before the draw is recorded. Draws without a
/// pixel shader (depth only) are not masked. The first mask that leaves samples out is logged.
///
/// `LEONIDA_SAMPLE_MASK=0`: ignored, as before.
///
/// From trustno1-coder/VIctory-NVIDIA 0938dd9 ("Sample mask: masked draws discard the pixels
/// OMSetSampleMaskX leaves out", GPL-3.0-or-later). Here the masked pixel shader reads the
/// position from the row the vertex or mesh shader writes it in (there: after its other inputs,
/// which the host refuses to link where the vertex shader writes it first), and the twin follows
/// the formats of the bound targets as the title's pipeline does.
extern "system" fn sample_mask_x(this: This, mask: u64) {
    if !sample_mask_on() {
        return;
    }
    #[cfg(windows)]
    with_state!(
        this,
        "a long list call: OMSetSampleMaskX",
        [sample_mask_x as *const () as usize, 0],
        |_, s| s.set_sample_mask(mask)
    );
    #[cfg(not(windows))]
    let _ = this;
    use std::sync::atomic::{AtomicBool, Ordering};
    static SEEN: AtomicBool = AtomicBool::new(false);
    if leonida_shader::emit::quad_pixels(mask).is_some() && !SEEN.swap(true, Ordering::Relaxed) {
        tracing::info!(
            mask = format_args!("{mask:#018x}"),
            "a sample mask that leaves pixels out: draws under it discard those pixels (LEONIDA_SAMPLE_MASK=0: ignored)"
        );
    }
}

/// Whether the title's sample mask is followed ([`sample_mask_x`]); on unless
/// `LEONIDA_SAMPLE_MASK=0`.
fn sample_mask_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sample_mask_switch(std::env::var_os("LEONIDA_SAMPLE_MASK").as_deref()))
}

/// [`sample_mask_on`]'s value for the switch's value. Pure, for testing.
fn sample_mask_switch(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::This;
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state!(
            this,
            "a long list call: IASetPrimitiveTopology",
            [self::topology as *const () as usize, 0],
            |list, s| s.set_topology(list, topology)
        );
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state!(
            this,
            "a long list call: RSSetViewports",
            [self::viewports as *const () as usize, 0],
            |list, s| s.set_viewports(list, items(viewports, count))
        );
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state!(
            this,
            "a long list call: RSSetScissorRects",
            [self::scissors as *const () as usize, 0],
            |list, s| s.set_scissors(list, items(rects, count))
        );
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state!(
            this,
            "a long list call: OMSetBlendFactor",
            [self::blend_factor as *const () as usize, 0],
            |list, s| {
                // SAFETY: the title passes four floats or null.
                s.set_blend_factor(list, unsafe { factor.as_ref() })
            }
        );
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state!(
            this,
            "a long list call: OMSetStencilRef",
            [self::stencil_ref as *const () as usize, 0],
            |list, s| s.set_stencil_ref(list, reference)
        );
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_state!(
            this,
            "a long list call: OMSetDepthBounds",
            [self::depth_bounds as *const () as usize, 0],
            |list, s| s.set_depth_bounds(list, min, max)
        );
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_state!(
            this,
            "a long list call: SetDescriptorHeaps",
            [self::heaps as *const () as usize, 0],
            |_, s| s.set_heaps(items(heaps, count))
        );
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        with_state!(
            this,
            "a long list call: SetComputeRootDescriptorTable",
            [self::compute_table as *const () as usize, 0],
            |_, s| s.set_table(true, slot, handle)
        );
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        with_state!(
            this,
            "a long list call: SetGraphicsRootDescriptorTable",
            [self::graphics_table as *const () as usize, 0],
            |_, s| s.set_table(false, slot, handle)
        );
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_state!(
            this,
            "a long list call: SetComputeRoot32BitConstants",
            [self::compute_constant as *const () as usize, 0],
            |_, s| s.set_constants(true, slot, &[value], offset)
        );
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_state!(
            this,
            "a long list call: SetGraphicsRoot32BitConstants",
            [self::graphics_constant as *const () as usize, 0],
            |_, s| s.set_constants(false, slot, &[value], offset)
        );
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state!(
            this,
            "a long list call: SetComputeRoot32BitConstants",
            [self::compute_constants as *const () as usize, 0],
            |_, s| s.set_constants(true, slot, items(values, count), offset)
        );
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state!(
            this,
            "a long list call: SetGraphicsRoot32BitConstants",
            [self::graphics_constants as *const () as usize, 0],
            |_, s| s.set_constants(false, slot, items(values, count), offset)
        );
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        with_state!(
            this,
            "a long list call: SetComputeRootView",
            [self::compute_view as *const () as usize, 0],
            |_, s| s.set_view(true, slot, address)
        );
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        with_state!(
            this,
            "a long list call: SetGraphicsRootView",
            [self::graphics_view as *const () as usize, 0],
            |_, s| s.set_view(false, slot, address)
        );
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        // SAFETY: the title passes a view or null.
        with_state!(
            this,
            "a long list call: IASetIndexBuffer",
            [self::index_buffer as *const () as usize, 0],
            |_, s| s.set_index_buffer(unsafe { view.as_ref() })
        );
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        with_state!(
            this,
            "a long list call: IASetVertexBuffers",
            [self::vertex_buffers as *const () as usize, 0],
            |_, s| {
                if views.is_null() {
                    s.clear_vertex_buffers(start, count);
                } else {
                    s.set_vertex_buffers(start, items(views, count));
                }
            }
        );
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state!(
            this,
            "a long list call: OMSetRenderTargets",
            [self::targets as *const () as usize, 0],
            |list, s| s.set_targets(list, &handles, depth)
        );
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state!(
            this,
            "a long list call: DrawInstanced",
            [self::draw as *const () as usize, 0],
            |list, s| s.draw(list, vertices, instances, first, first_instance)
        );
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        with_state!(
            this,
            "a long list call: Dispatch",
            [self::dispatch as *const () as usize, 0],
            |list, s| s.dispatch(list, x, y, z, 0)
        );
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state!(
            this,
            "a long list call: DispatchMesh",
            [self::dispatch_mesh as *const () as usize, 0],
            |list, s| s.dispatch_mesh(list, x)
        );
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state!(
            this,
            "a long list call: DispatchMeshX",
            [self::dispatch_mesh_x as *const () as usize, 0],
            |list, s| s.dispatch_mesh(list, x)
        );
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state!(
            this,
            "a long list call: DrawIndexedInstanced",
            [self::draw_indexed as *const () as usize, 0],
            |list, s| s.draw_indexed(list, indices, instances, first, base, first_instance)
        );
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        with_state!(
            this,
            "a long list call: ExecuteIndirect",
            [execute_indirect as *const () as usize, 0],
            |list, s| {
                ran = s.execute_indirect(list, (kind, stride, max), address, counter);
            }
        );
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // By the reason `State::execute_indirect` noted, if it did.
    #[cfg(windows)]
    crate::drops::count_noted(crate::drops::Kind::Indirect, crate::drops::Why::Other);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
    /// Applied to the 32-bit value read, not to the reference; a 64-bit wait has none.
    mask: u32,
    /// The engine that waits (see [`values::ENGINES`]): 0, 1, 2, or 3 for any other.
    engine: u8,
}

impl ValueWait {
    /// A wait as the title's call gives it: `mask` is the 32-bit wait's fourth argument (all ones when
    /// there is none) and `engine` the last one.
    pub(crate) fn new(address: u64, comparison: u32, reference: u64, wide: bool, mask: u32, engine: u32) -> Self {
        Self { address, comparison, reference, wide, mask, engine: engine.min(3) as u8 }
    }

    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `LEONIDA_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("LEONIDA_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & u64::from(self.mask), self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> = std::sync::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if !lists.iter().any(|&l| l as usize == list) {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        false
    });
    unmet
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(|&(list, wait)| {
        match lists.iter().position(|&l| l as usize == list) {
            Some(i) => {
                by[i].push(wait);
                false
            }
            None => true,
        }
    });
    by
}

/// A value wait as the list method that records it gives it: the address, the comparison and its
/// reference, whether it is 64 bits wide, the 32-bit wait's mask (all ones when there is none), the
/// engine that waits (see [`values::ENGINES`]) and the method's own address, for the measure of a long
/// call.
struct ValueWaitCall {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
    mask: u32,
    engine: u32,
    entry: usize,
}

/// `call.mask` and `call.engine` are the call's own arguments; with `LEONIDA_LIST_VALUE_PRODUCERS=0` they are
/// not read (no mask, engine unknown).
#[inline(always)]
fn wait_for(this: This, call: ValueWaitCall) {
    let ValueWaitCall { address, comparison, reference, wide, mask, engine, entry } = call;
    let (mask, engine) = if values::extended() { (mask, engine) } else { (u32::MAX, 3) };
    let wait = ValueWait::new(address, comparison, reference, wide, mask, engine);
    if values::extended() {
        values::engine_seen(engine);
    }
    let unaligned = address & if wide { 7 } else { 3 } != 0;
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            mask = format_args!("{:#x}", wait.mask),
            engine = values::ENGINES[usize::from(wait.engine)],
            unaligned,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    // Comparison 1 is "never": the console's queue would stand there for good. Here it holds the queue until a
    // present goes ahead of it.
    static NEVER: std::sync::Once = std::sync::Once::new();
    if comparison == 1 {
        NEVER.call_once(|| {
            tracing::warn!("a list waits for a memory value with the comparison 'never': nothing can meet it, it is passed at a present");
        });
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        if host_list(this).is_some() {
            let op = if wide {
                "a long list call: WaitValue64"
            } else {
                "a long list call: WaitValue"
            };
            measure_call!(
                this,
                op,
                [entry, wait_for as *const () as usize],
                || cut(this, wait)
            );
        }
        return;
    }
    #[cfg(not(windows))]
    let _ = entry;
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((this as usize, wait));
}
/// The 32-bit wait: `(address, comparison, reference, mask, engine)`; the last two are on the stack.
extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64, mask: u32, engine: u32) {
    let entry = wait_value as *const () as usize;
    wait_for(this, ValueWaitCall { address, comparison, reference, wide: false, mask, engine, entry });
}
/// The 64-bit wait: `(address, comparison, reference, engine)`, the engine on the stack; no mask.
extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64, engine: u32) {
    let entry = wait_value64 as *const () as usize;
    wait_for(this, ValueWaitCall { address, comparison, reference, wide: true, mask: u32::MAX, engine, entry });
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    // Diagnostics: counted, and left out under `LEONIDA_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        measure_call!(
            this,
            "a long list call: BarrierGroups",
            [barrier_groups as *const () as usize, 0],
            || {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
                with_state_untimed(this, |_, state| state.synced());
                // (Not where the list has nothing to wait for:
                // `State::wait_for_writes`.)
                if wait_for_writes(this) {
                    // SAFETY: the same layout; no resource named.
                    let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
                    // SAFETY: an open list.
                    unsafe { list.list.ResourceBarrier(&[barrier]) };
                }
            }
        );
    }
    #[cfg(not(windows))]
    let _ = (this, count);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    produce(this, values::Producer::BottomOfPipe32, address, u64::from(value), 0);
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    produce(this, values::Producer::BottomOfPipe64, address, value, flags);
}

/// The value writes added later, by rank ([`values::Producer`]): top of pipe `(address, value, flags)` 90
/// and 91, bottom of shader `(address, value, stage)` 92, bottom of pipe 2X `(address, value, sync, control,
/// write flags)` 137 and 138. They land when the list has run, as the bottom-of-pipe writes do (a shortcut:
/// later than a top-of-pipe write would on the console, never earlier than what a wait needs of them).
extern "system" fn write32_top(this: This, address: u64, value: u32, _flags: u32) {
    produce(this, values::Producer::TopOfPipe32, address, u64::from(value), 0);
}
extern "system" fn write64_top(this: This, address: u64, value: u64, flags: u32) {
    produce(this, values::Producer::TopOfPipe64, address, value, flags);
}
extern "system" fn write32_shader(this: This, address: u64, value: u32, _stage: u32) {
    produce(this, values::Producer::BottomOfShader32, address, u64::from(value), 0);
}
extern "system" fn write32_2x(this: This, address: u64, value: u32, _sync: u32, _control: u32, _flags: u32) {
    produce(this, values::Producer::BottomOfPipe2X32, address, u64::from(value), 0);
}
extern "system" fn write64_2x(this: This, address: u64, value: u64, _sync: u32, _control: u32, flags: u32) {
    produce(this, values::Producer::BottomOfPipe2X64, address, value, flags);
}

/// `who` writes `value` at `address` once the list has run (`LEONIDA_LIST_VALUE_PRODUCERS=0`: the ranks added
/// later are only seen, as before).
fn produce(this: This, who: values::Producer, address: u64, value: u64, flags: u32) {
    if !who.modelled_now() {
        values::wrote(who, address, value);
        return;
    }
    let (what, bytes) = values::decode(who, value, flags);
    defer_write(this, address, what, bytes);
    if let Written::Value(value) = what {
        values::wrote(who, address, value);
        value_written(this, address, value);
    }
}

/// A queue passed `wait` at a present without its value being there.
#[cfg(windows)]
pub(crate) fn wait_passed(wait: &ValueWait) {
    values::passed(wait);
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `LEONIDA_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("LEONIDA_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()
        {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(current) = list.host.as_ref() else {
            return;
        };
        let Some(fresh) = fresh_list() else {
            return;
        };
        current.close();
        if let Some(done) = list.host.replace(fresh) {
            // The part so far keeps its waits; nothing stands before the
            // next one but this part itself.
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: done });
        }
        if let Some(host) = list.host.as_ref() {
            list.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .replay(host);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470:
/// `OMSetSampleMaskX(u64)`, called from the title's state flush
/// ([`sample_mask_x`]). 0x4a0: [`allocate_upload`].
const NEWER_METHODS: [(usize, *const ()); 8] = [
    (90, write32_top as *const ()),
    (91, write64_top as *const ()),
    (92, write32_shader as *const ()),
    (137, write32_2x as *const ()),
    (138, write64_2x as *const ()),
    (142, sample_mask_x as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// A copy list's methods that do nothing (markers, the kick), by their slot in the console's layout.
const DMA_NOTHING: [usize; 6] = [19, 20, 21, 22, 23, 33];

/// A copy list's marker or kick: nothing to do.
extern "system" fn dma_nothing(_: This) -> HRESULT {
    S_OK
}

/// The table of a copy (DMA) list: the methods it shares with the graphics list (0-10), and in the console's
/// layout its markers and kick as no-ops; the copies, writes and waits (11-18, 24-32) log once and fail.
const fn dma_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        if slot <= 10 {
            f[slot] = method;
        }
        i += 1;
    }
    let mut i = 0;
    while newer && i < DMA_NOTHING.len() {
        f[DMA_NOTHING[i]] = dma_nothing as *const ();
        i += 1;
    }
    f
}

static DMA_FUNCTIONS: Table<160> = Table(dma_table(false));
static NEWER_DMA_FUNCTIONS: Table<160> = Table(dma_table(true));

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
/// Of lists whose calls are written down.
#[cfg(windows)]
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
#[cfg(windows)]
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// A copy (DMA) list is type 16 and gets its own table: Close and Reset as the graphics list's, its
    /// copy methods the logged failure, never the graphics list's draw or copy that sits at the same slot.
    /// Red before: type 16 got the graphics table (slot 12 drew, 14 dispatched).
    #[test]
    fn a_copy_list_is_type_16_and_has_its_own_table() {
        let null = std::ptr::null();
        let mut out = null;
        let allocator = std::ptr::NonNull::<u8>::dangling().as_ptr().cast_const().cast();
        assert_eq!(new_list(DMA_LIST, allocator, null, &LIST_IIDS[0], &mut out), S_OK);
        let table = unsafe { *out.cast::<*const *const ()>() };
        // SAFETY: one of our lists; its first field is the table of 160 slots.
        let slots = unsafe { std::slice::from_raw_parts(table, 160) };
        assert_eq!(slots[9], close as *const ());
        assert_eq!(slots[8], list_type as *const ());
        for graphics in [12, 13, 14, 15, 16] {
            assert_ne!(slots[graphics], METHODS.iter().find(|m| m.0 == graphics).unwrap().1);
        }
        assert_eq!(slots[24], object::missing_table::<LIST, 160>()[24]);
        assert_eq!(list_type(out), DMA_LIST);
        // A graphics list keeps the graphics table.
        let mut graphics = null;
        assert_eq!(new_list(0, allocator, null, &LIST_IIDS[0], &mut graphics), S_OK);
        let table = unsafe { *graphics.cast::<*const *const ()>() };
        let slots = unsafe { std::slice::from_raw_parts(table, 160) };
        assert_eq!(slots[12], state::draw as *const ());
    }

    /// An unordered access barrier and an aliasing barrier with the console's flags (begin only, end only, bit 16)
    /// come out with none; an ordinary one is as it was; with the switch off nothing changes.
    /// Red before: the flags went to the host as they were.
    #[test]
    fn console_flags_are_dropped_from_uav_and_aliasing_barriers() {
        let barrier = |kind, flags| Barrier { kind, flags, first: std::ptr::null(), second: 0, last: 0 };
        for kind in [1, 2] {
            for flags in [1, 2, 0x1_0000, 0x1_0001, 0x1_0002] {
                assert_eq!(host_flags_with(&barrier(kind, flags), true), 0, "kind {kind} flags {flags:#x}");
                assert_eq!(host_flags_with(&barrier(kind, flags), false), flags);
            }
            assert_eq!(host_flags_with(&barrier(kind, 0), true), 0);
        }
        // A transition keeps what it had (the host form is built apart).
        assert_eq!(host_flags_with(&barrier(0, 1), true), 1);
        assert!(DROPPED_FLAGS.load(std::sync::atomic::Ordering::Relaxed) >= 10);
    }

    /// The classic barrier method returns 64 bits.
    #[test]
    fn the_barrier_method_returns_64_bits() {
        let f: extern "system" fn(This, u32, *const Barrier) -> u64 = barrier;
        assert_eq!(f(std::ptr::null(), 0, std::ptr::null()), 0);
    }

    /// A 2D texture's [`Shape`].
    fn flat(format: u32, side: u32, levels: u32) -> Shape {
        Shape { format, width: u64::from(side), height: side, depth_or_array: 1, levels, volume: false }
    }

    /// A newer title's list stores the values of the write methods that were left out: top of pipe 32 and
    /// 64 bits (ranks 90, 91), bottom of shader (92) and bottom of pipe 2X (137, 138), each in its width
    /// and at its address, and the clocks by their own flags. (With no host list a write is done at once.)
    /// Red before: those slots were the table's "missing method", nothing reached memory.
    #[test]
    fn newer_lists_write_the_values_of_ranks_90_to_92_137_and_138() {
        let table = &NEWER_LIST_FUNCTIONS.0;
        let this: This = std::ptr::null();
        let mut memory = [0xaaaa_aaaa_aaaa_aaaa_u64; 8];
        let base = memory.as_mut_ptr();
        let at = |i: usize| base.wrapping_add(i) as u64;
        let (a0, a1, a2, a3, a4, a5) = (at(0), at(1), at(2), at(3), at(4), at(5));
        // SAFETY: the slots hold the methods of these shapes (above); `this` is not read without a host list.
        unsafe {
            let w32: extern "system" fn(This, u64, u32, u32) = std::mem::transmute(table[90]);
            let w64: extern "system" fn(This, u64, u64, u32) = std::mem::transmute(table[91]);
            let shader: extern "system" fn(This, u64, u32, u32) = std::mem::transmute(table[92]);
            let w32_2x: extern "system" fn(This, u64, u32, u32, u32, u32) = std::mem::transmute(table[137]);
            let w64_2x: extern "system" fn(This, u64, u64, u32, u32, u32) = std::mem::transmute(table[138]);
            w32(this, a0, 0x1111_2222, 1);
            w64(this, a1, 0x3333_4444_5555_6666, 0);
            shader(this, a2, 0x7777, 0);
            w32_2x(this, a3, 0x8888, 0, 0, 0);
            w64_2x(this, a4, 0x9999_aaaa_bbbb, 0, 0, 0);
            // A clock: not the value (which is 0 there).
            w64_2x(this, a5, 0, 0, 0, 2);
        }
        if !values::extended() {
            // `LEONIDA_LIST_VALUE_PRODUCERS=0`: as before, nothing is stored.
            assert!(memory.iter().all(|&m| m == 0xaaaa_aaaa_aaaa_aaaa));
            return;
        }
        // A 32-bit write leaves the other half of the 64-bit cell alone.
        assert_eq!(memory[0] & 0xFFFF_FFFF, 0x1111_2222);
        assert_eq!(memory[0] >> 32, 0xaaaa_aaaa);
        assert_eq!(memory[1], 0x3333_4444_5555_6666);
        assert_eq!(memory[2] & 0xFFFF_FFFF, 0x7777);
        assert_eq!(memory[3] & 0xFFFF_FFFF, 0x8888);
        assert_eq!(memory[4], 0x9999_aaaa_bbbb);
        assert_ne!(memory[5], 0xaaaa_aaaa_aaaa_aaaa, "a system clock was stored");
        assert_ne!(memory[5], 0);
    }

    /// (`LEONIDA_ALLOCATOR_TRIM`) The idle lists let go are the oldest put
    /// by, those older than the trim's time; the pool is in that order.
    #[test]
    fn the_oldest_idle_lists_are_the_stale_ones() {
        assert_eq!(stale([0, 10_000, 29_000, 40_000].into_iter(), 40_000, 30_000), 1);
        assert_eq!(stale([0, 5_000, 9_000, 40_000].into_iter(), 40_000, 30_000), 3);
        assert_eq!(stale([20_000, 40_000].into_iter(), 40_000, 30_000), 0);
        // (Exactly that old is not yet stale; the one just put by never is.)
        assert_eq!(stale([10_000, 40_000].into_iter(), 40_000, 30_000), 0);
        assert_eq!(stale(std::iter::empty(), 40_000, 30_000), 0);
    }

    /// After edsuuu/VI-BR-PORT 7377418.
    #[test]
    fn a_compression_scratch_is_cut_to_the_level_it_is_copied_into() {
        // The decoration bake's BC1 result (128x128, 8 levels) and its
        // 32x32 R32G32_UINT scratch, copied whole into every level.
        let bc1 = flat(71, 128, 8);
        let scratch = flat(17, 32, 1);
        // Level 0: 32x32 blocks, it fits.
        assert_eq!(clip_to_destination(bc1, 0, [0; 3], scratch, 0, None), Some(None));
        // Level 1 (64x64 texels, 16x16 blocks) and level 5 (4x4 texels, a
        // block): only that many scratch texels.
        assert_eq!(clip_to_destination(bc1, 1, [0; 3], scratch, 0, None), Some(Some([0, 0, 0, 16, 16, 1])));
        assert_eq!(clip_to_destination(bc1, 5, [0; 3], scratch, 0, None), Some(Some([0, 0, 0, 1, 1, 1])));
        // Levels smaller than a block take one: a 1x1 scratch fits as it is.
        let one = flat(17, 1, 1);
        assert_eq!(clip_to_destination(bc1, 7, [0; 3], one, 0, None), Some(None));
        // A box of its own is cut the same way; one that fits is kept.
        let given = Some([0, 0, 0, 66, 66, 1]);
        assert_eq!(clip_to_destination(flat(71, 4224, 1), 0, [0, 528, 0], flat(17, 66, 1), 0, given), Some(given));
        assert_eq!(clip_to_destination(bc1, 2, [16, 0, 0], scratch, 0, given), Some(Some([0, 0, 0, 4, 8, 1])));
        // Nothing fits past the level's edge.
        assert_eq!(clip_to_destination(bc1, 2, [32, 0, 0], scratch, 0, None), None);
        // Block-compressed to block-compressed: the source's own edge.
        let small = flat(71, 8, 2);
        assert_eq!(clip_to_destination(flat(71, 4, 1), 0, [0; 3], small, 1, None), Some(None));
        assert_eq!(clip_to_destination(flat(71, 4, 1), 0, [0; 3], small, 0, None), Some(Some([0, 0, 0, 4, 4, 1])));
        // A format the element table does not know is left as given.
        assert_eq!(clip_to_destination(flat(0, 4, 1), 0, [0; 3], flat(17, 32, 1), 0, None), Some(None));
    }

    /// Newer lists' 0x470 is `OMSetSampleMaskX` ([`sample_mask_x`]); older lists have nothing
    /// there of it. `LEONIDA_SAMPLE_MASK=0` alone turns it off.
    #[test]
    fn the_sample_mask_is_slot_142_of_newer_lists_and_has_a_switch() {
        let ours = sample_mask_x as *const ();
        assert_eq!(NEWER_LIST_FUNCTIONS.0[142], ours);
        assert_eq!(0x470 / 8, 142);
        assert!(LIST_FUNCTIONS.0.iter().all(|&f| f != ours));
        #[cfg(windows)]
        {
            // (A written-down list records it in order with its draws.)
            assert_eq!(NEWER_THIN_FUNCTIONS.0[142], thin::table(true)[142]);
            assert_ne!(NEWER_THIN_FUNCTIONS.0[142], ours);
            assert!(THIN_FUNCTIONS.0.iter().all(|&f| f != ours));
        }
        assert!(sample_mask_switch(None));
        for on in ["1", "", "yes"] {
            assert!(sample_mask_switch(Some(std::ffi::OsStr::new(on))), "{on:?}");
        }
        assert!(!sample_mask_switch(Some(std::ffi::OsStr::new("0"))));
    }

    #[test]
    fn the_dlss_mode_follows_the_sizes() {
        // Series X, 2160 lines out: 1440 quality, 1296 and 1253 balanced, 1080 performance, 720 ultra performance.
        assert_eq!([1440, 1296, 1253, 1252, 1080, 720].map(|lines| dlss_mode(lines, 2160)), [2, 1, 1, 1, 0, 3]);
        // Series S as before: 720 lines to 1080 are quality, and so is anything nearer to the output.
        assert_eq!([720, 810, 1080].map(|lines| dlss_mode(lines, 1080)), [2, 2, 2]);
        assert_eq!(dlss_mode(540, 1080), 0);
        assert_eq!(dlss_mode(0, 0), 3);
    }

    #[test]
    fn an_upscale_keeps_its_numbers_through_its_words() {
        let up = Upscale {
            colour: 1,
            depth: 2,
            motion: 3,
            exposure: 4,
            output: 5,
            render: [2560, 1440],
            jitter: [0.25, -0.5],
            motion_scale: [2560.0, 1440.0],
            reset: true,
            pre_exposure: 1.5,
            near: 1000.0,
            far: 0.1,
            frame_ms: 91.0,
            dlss: true,
            mv_jittered: true,
            fsr4: true,
            fov: 1.047,
        };
        let back = Upscale::from_words(&up.to_words()).expect("eleven words");
        assert_eq!(format!("{back:?}"), format!("{up:?}"));
        let unjittered = Upscale { mv_jittered: false, ..up };
        assert!(!Upscale::from_words(&unjittered.to_words()).expect("eleven words").mv_jittered);
        // Each switch has its own bit: one off leaves the others as they were (#3378's and #3404's).
        for (one, check) in [
            (Upscale { dlss: false, ..up }, [false, true, true]),
            (Upscale { mv_jittered: false, ..up }, [true, false, true]),
            (Upscale { fsr4: false, ..up }, [true, true, false]),
        ] {
            let back = Upscale::from_words(&one.to_words()).expect("eleven words");
            assert_eq!([back.dlss, back.mv_jittered, back.fsr4], check);
            assert_eq!(back.fov, 1.047);
            assert!(back.reset);
        }
        assert!(Upscale::from_words(&up.to_words()[..10]).is_none());
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    /// What a list's wait keeps of the call's own arguments, through the two
    /// entry points a list's table holds (`wait_value`, `wait_value64`), and
    /// what it keeps with `LEONIDA_LIST_VALUE_PRODUCERS=0`: as before #3439,
    /// no mask and no engine.
    ///
    /// The switches are read once per process (`values::extended`,
    /// `queue::cuts`), and a wait only reaches `VALUE_WAITS` when lists are
    /// not cut at it, so each test runs again in a child test process with its
    /// environment (`replay::gpu::tests::worker_drop_closes_event_handle` does
    /// the same for a handle's lifetime).
    #[cfg(windows)]
    mod waits {
        use super::*;

        /// Set in the child run: the test asserts instead of running again.
        const CHILD: &str = "LEONIDA_WAIT_TEST_CHILD";

        /// [`in_a_child`] for a test of this module: a test's name in the
        /// harness is its path here, so the identifier given is the test's own
        /// and a rename cannot leave a stale name behind.
        macro_rules! in_a_child {
            ($test:ident, $settings:expr) => {
                in_a_child(concat!("list::tests::waits::", stringify!($test)), $settings)
            };
        }

        /// Whether this is the child run, which does the work. The parent runs
        /// `test` (its name in the harness) in a child test process with
        /// `settings` and `LEONIDA_CUT_WAITS=0` — a wait is kept in
        /// `VALUE_WAITS` only when lists are not cut at it — and fails with
        /// the child's output if that run does.
        fn in_a_child(test: &str, settings: &[(&str, &str)]) -> bool {
            if std::env::var_os(CHILD).is_some() {
                return true;
            }
            let mut command = std::process::Command::new(std::env::current_exe().expect("the test binary"));
            command.args(["--exact", test, "--nocapture"]).env(CHILD, "1").env("LEONIDA_CUT_WAITS", "0");
            for &(key, value) in settings {
                command.env(key, value);
            }
            let output = command.output().expect("the child test run");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("test result: ok. 1 passed"),
                "the child run of {test} failed:\n{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            false
        }

        /// The waits the calls kept, from the waits of no list:
        /// `waits_by_list` takes them back as they stand, in order.
        fn the_kept_waits() -> Vec<ValueWait> {
            let mut lists = waits_by_list(&[std::ptr::null()]);
            assert_eq!(lists.len(), 1);
            lists.remove(0)
        }

        /// A 32-bit wait masks the value it reads and compares it with the
        /// reference as the call gives it, the reference itself not passed
        /// through the mask (`3`, equal here): the bytes above the mask do not
        /// count. The call's engine is kept, up to the fourth; one past it is
        /// the fourth.
        #[test]
        fn a_narrow_wait_compares_the_value_through_the_calls_mask() {
            if !in_a_child!(
                a_narrow_wait_compares_the_value_through_the_calls_mask,
                &[("LEONIDA_LIST_VALUE_PRODUCERS", "1")]
            ) {
                return;
            }
            let value = 0u32;
            let at = std::ptr::from_ref(&value) as usize;
            wait_value(std::ptr::null(), at as u64, 3, 0x34, 0xff, 2);
            wait_value(std::ptr::null(), at as u64, 3, 0x34, 0xff, 9);
            // The reference keeps its own bits: only the value read is masked.
            wait_value(std::ptr::null(), at as u64, 3, 0x134, 0xff, 2);
            let waits = the_kept_waits();
            assert_eq!(waits.len(), 3, "all three waits were kept");
            let wait = waits[0];
            assert_eq!(wait.place(), (at, 4), "the wait reads the call's address, four bytes");
            assert_eq!(wait.engine, 2, "the call's engine is kept");
            assert_eq!(wait.mask, 0xff, "the call's mask is kept");
            assert!(wait.holds_for(0x34), "the value itself meets the wait");
            assert!(wait.holds_for(0x134), "0x134 under a 0xff mask is 0x34");
            assert!(
                wait.holds_for(0x1000_0134),
                "0x1000_0134 & 0xff is 0x34: it meets the wait through the call's mask, not through the 32-bit width"
            );
            assert!(!wait.holds_for(0x135), "0x135 under a 0xff mask is 0x35");
            assert_eq!(waits[1].engine, 3, "an engine past the last known one is 'other'");
            let unmasked_reference = waits[2];
            assert_eq!(unmasked_reference.place(), (at, 4), "the third wait reads the same place");
            assert_eq!(unmasked_reference.mask, 0xff, "its mask is the call's");
            assert!(
                !unmasked_reference.holds_for(0x134),
                "the reference is not passed through the mask: 0x134 & 0xff is 0x34, which is not 0x134"
            );
            assert!(
                !unmasked_reference.holds_for(0x34),
                "even 0x34 does not meet it: the reference kept 0x134, where a masked one would be 0x34"
            );
        }

        /// A 64-bit wait is given no mask (`wait_value64` passes all ones) and
        /// compares unsigned: `0xffff_ffff_ffff_ffff` is above
        /// `0xffff_ffff_ffff_fffe`, and `0x7fff_ffff_ffff_ffff` is below it —
        /// a signed comparison would meet that one, i64::MAX against -2. The
        /// engine at the last known one is kept.
        #[test]
        fn a_wide_wait_reads_no_mask_and_compares_unsigned() {
            if !in_a_child!(
                a_wide_wait_reads_no_mask_and_compares_unsigned,
                &[("LEONIDA_LIST_VALUE_PRODUCERS", "1")]
            ) {
                return;
            }
            let value = 0u64;
            let at = std::ptr::from_ref(&value) as usize;
            wait_value64(std::ptr::null(), at as u64, 7, 0xFFFF_FFFF_FFFF_FFFE, 3);
            let waits = the_kept_waits();
            assert_eq!(waits.len(), 1, "one wait was kept");
            let wait = waits[0];
            assert_eq!(wait.place(), (at, 8), "the wait reads the call's address, eight bytes");
            assert_eq!(wait.mask, u32::MAX, "a 64-bit wait is given no mask");
            assert_eq!(wait.engine, 3, "the engine at the last known one is kept");
            assert!(wait.holds_for(0xFFFF_FFFF_FFFF_FFFE), "all ones meets it, so no mask was applied");
            assert!(wait.holds_for(u64::MAX), "0xffff_ffff_ffff_ffff is above the reference, unsigned");
            assert!(!wait.holds_for(0xFFFF_FFFF_FFFF_FFFD), "0xfffd is below it");
            assert!(
                !wait.holds_for(0x7FFF_FFFF_FFFF_FFFF),
                "0x7fff_ffff_ffff_ffff is below the reference, unsigned; signed, i64::MAX is above -2"
            );
        }

        /// With `LEONIDA_LIST_VALUE_PRODUCERS=0`, a 32-bit wait takes neither
        /// the call's mask nor its engine: all ones and the fourth engine, as
        /// before #3439, so the value is looked at whole.
        #[test]
        fn with_the_switch_off_a_wait_keeps_no_mask_and_no_engine() {
            if !in_a_child!(
                with_the_switch_off_a_wait_keeps_no_mask_and_no_engine,
                &[("LEONIDA_LIST_VALUE_PRODUCERS", "0")]
            ) {
                return;
            }
            let value = 0u32;
            let at = std::ptr::from_ref(&value) as usize;
            wait_value(std::ptr::null(), at as u64, 3, 0x34, 0xff, 2);
            let waits = the_kept_waits();
            assert_eq!(waits.len(), 1, "one wait was kept");
            let wait = waits[0];
            assert_eq!(wait.place(), (at, 4), "the wait reads the call's address, four bytes");
            assert_eq!(wait.mask, u32::MAX, "the mask is not read");
            assert_eq!(wait.engine, 3, "the engine is not read");
            assert!(wait.holds_for(0x34), "the value itself meets the wait");
            assert!(
                !wait.holds_for(0x134),
                "no mask: 0x134 is not 0x34, where the call's 0xff mask would have met it"
            );
        }
    }
}

//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
mod behind;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    #[cfg(windows)]
    held: std::sync::Mutex<Vec<Held>>,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// One thing a waiting queue holds back.
#[cfg(windows)]
enum Held {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), and the order they run in.
    Run(Vec<crate::list::Detached>, Vec<usize>),
    /// A signal of the queue's, due after what it holds before it.
    Signal(usize, u64),
}

/// The queues that hold something (their addresses).
#[cfg(windows)]
static WAITING: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether queues wait for fences. `LEONIDA_QUEUE_WAIT=0`: they do not,
/// and every submission runs when it is made (as before).
#[cfg(windows)]
fn waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_QUEUE_WAIT").is_none_or(|v| v != "0"))
}

/// Whether a submission is held list by list: the lists before the first
/// one whose wait for a memory value is not met run at once, and each list
/// that waits is held with the lists after it, behind its own waits.
/// Holding a submission whole made the title's queues wait for each other:
/// a graphics submission was held for a value a compute list writes, and
/// that compute list for a value an earlier list of the same graphics
/// submission writes. Nothing moved until the present forced it, and the
/// title reached its present only after waiting about 2.5 s, every frame
/// (runs 27-30: 2.4-2.9 s from the last submission to the present call,
/// 13-32 ms before waits were honoured; the frame's main graphics
/// submissions, 88 lists, ran forced, the compute lists before them).
/// On by default; `LEONIDA_SPLIT_WAITS=0` holds whole submissions, as
/// before.
#[cfg(windows)]
fn split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_SPLIT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a list is cut into host lists at its waits for memory values
/// (`crate::list::cut`), and a queue runs a submission part by part: it
/// stands at each wait until the value is in memory, with everything
/// recorded before the wait run and its bottom-of-pipe writes done, as on
/// the console. Held list by list ([`split`]) a wait still held its whole
/// list: the title's lists are chains of jobs, each behind a wait for a
/// value another queue's list writes in the middle of its own chain
/// (frame 858 of run 33: a compute list of 433 commands with 13 waits;
/// graphics lists of the form "341 dispatches, wait, draws"), so two lists
/// each waited for a write behind the other's wait and only the present
/// moved them, in the wrong order.
/// On by default where waits are honoured list by list;
/// `LEONIDA_CUT_WAITS=0` holds whole lists, as before.
#[cfg(windows)]
pub(crate) fn cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    waits() && split() && *ON.get_or_init(|| std::env::var_os("LEONIDA_CUT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a present runs what queues still hold (on by default: a wait
/// is not kept across frames). `LEONIDA_WAIT_FORCE=0` keeps it held: for
/// finding out whether the title's waits reach across its presents; a
/// wait nothing ever meets then stops the title for good.
#[cfg(windows)]
fn forces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_WAIT_FORCE").is_none_or(|v| v != "0"))
}

/// A submission to a queue whose lists are cut at their waits ([`cuts`]).
/// The lists before the first one that waits run at once if the queue
/// holds nothing; the rest goes behind what the queue holds, part by part
/// (`crate::list::detach_parts`): the waits of a part, then its host
/// lists. [`release_held`] runs the queue's line as far as the values are
/// there, now and whenever a submission has run.
#[cfg(windows)]
fn submit_cut(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let first = if lock(&queue(this).held).is_empty() {
        lists
            .iter()
            .position(|&l| crate::list::cut_list(l))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    if first > 0 && crate::host::late() {
        // Sent to the card and not waited for: their host sides are taken
        // from the title's lists (which it may reset before they have run)
        // and come back, with their tables' slots, when they are settled.
        let (taken, order) = crate::list::detach(&lists[..first]);
        host.execute_late(taken, order);
    } else if first > 0 {
        let now: Vec<_> = lists[..first]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
        // They have run: their descriptor tables' slots are free again, as
        // on the path without cuts ([`execute`]). This path replaced that
        // one without the call, so the lists that run at once kept their
        // slots until the title's reset and the ring ran out as before
        // (run 45: 3,143 of 15,942 tables refused in one frame).
        crate::list::tables_done(&lists[..first]);
    }
    if first < lists.len() {
        let parts = crate::list::detach_parts(&lists[first..]);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        {
            let mut held = lock(&queue(this).held);
            for (waits, taken, order) in parts {
                held.extend(waits.into_iter().map(Held::Value));
                held.push(Held::Run(taken, order));
            }
        }
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just
    // given to the queue may be free to run already.
    release_held(false);
}

/// A submission to a queue that honours waits, list by list ([`split`]).
/// shortcut: a wait still holds its whole list, not only the commands
/// after it; and lists named twice among those held stay in one piece.
#[cfg(windows)]
fn submit_split(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let by = crate::list::waits_by_list(lists);
    // Behind what the queue already holds, nothing runs now.
    let cut = if lock(&queue(this).held).is_empty() {
        (0..lists.len())
            .find(|&i| by[i].iter().any(|w| !w.met()))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {cut} run at once)",
            Some(queue(this).kind),
            cut < lists.len()
        )
    });
    if cut > 0 {
        let now: Vec<_> = lists[..cut]
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&now);
        // They have run and are not detached on this path: their tables'
        // slots are given back now, as in `submit_cut`, not at the title's
        // reset. (This path is taken only with `LEONIDA_CUT_WAITS=0`.)
        // From aki-gta6/aki-runtime d9d1341 (their port of fxceless
        // af23c65, pull request 1320).
        crate::list::tables_done(&lists[..cut]);
    }
    if cut < lists.len() {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = cut,
                waits = ?by[cut],
                "lists of a submission are held for a memory value"
            );
        }
        let rest = &lists[cut..];
        // A list's host side can be taken once.
        let twice = rest.iter().enumerate().any(|(i, l)| rest[..i].contains(l));
        let mut pieces: Vec<Held> = Vec::new();
        let mut from = cut;
        while from < lists.len() {
            // Up to the next list that waits for anything (met or not: it
            // is looked at again when its turn comes).
            let to = if twice {
                lists.len()
            } else {
                (from + 1..lists.len())
                    .find(|&i| !by[i].is_empty())
                    .unwrap_or(lists.len())
            };
            let waits: Vec<crate::list::ValueWait> = by[from..to].concat();
            pieces.extend(waits.into_iter().map(Held::Value));
            let (taken, order) = crate::list::detach(&lists[from..to]);
            pieces.push(Held::Run(taken, order));
            from = to;
        }
        lock(&queue(this).held).extend(pieces);
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
        }
    }
    // What ran may be what another queue waits for, and what was just held
    // may be free to run already.
    release_held(false);
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence): whether it was added.
#[cfg(windows)]
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held);
    if held.is_empty() {
        return false;
    }
    held.push(what());
    true
}

/// Runs what waiting queues hold as far as their fences have been reached
/// (`all`: all of it), each queue's in the order it was given. Called
/// where a fence may have moved: after a signal and after a submission (a
/// list's bottom-of-pipe write may be into a fence), never from inside
/// one.
#[cfg(windows)]
pub(crate) fn release_held(all: bool) {
    if behind::on() {
        // What queues stand at is looked at by the thread that runs them.
        behind::wake();
        return;
    }
    // One caller at a time, so a queue's submissions keep their order.
    static RELEASING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if lock(&WAITING).is_empty() {
        return;
    }
    let _looking = crate::timeline::span("looking at what queues hold");
    let _one = lock(&RELEASING);
    loop {
        let queues = lock(&WAITING).clone();
        let mut moved = false;
        for q in queues {
            // SAFETY: a live queue: one released is taken off the list.
            let held = unsafe { &(*(q as *const Queue)).held };
            let mut held = lock(held);
            loop {
                match held.first() {
                    None => break,
                    Some(&Held::Wait(fence, value))
                        if !all && crate::fence::completed(fence as This) < value =>
                    {
                        break;
                    }
                    Some(Held::Value(wait)) if !all && !value_met(wait) => break,
                    Some(_) => {}
                }
                match held.remove(0) {
                    Held::Wait(..) => {}
                    Held::Value(wait) => {
                        // Passed at a present without being met: what the
                        // queue stood at.
                        if all && !value_met(&wait) {
                            crate::list::wait_passed(&wait);
                            static SEEN: AtomicU64 = AtomicU64::new(0);
                            if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    queue = format_args!("{q:#x}"),
                                    ?wait,
                                    "a wait for a memory value was not met at a present: the queue runs on"
                                );
                            }
                        }
                    }
                    Held::Run(lists, order) => {
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(q, || {
                            format!(
                                "RUN held submission of {} lists (forced {all})",
                                order.len()
                            )
                        });
                        // Diagnostics: the part behind this one stands at
                        // waits that are met already, so the two could have
                        // been one host submission (one wait for the card,
                        // each range shaders write compared once).
                        #[cfg(feature = "diagnostics")]
                        {
                            let waits = held.iter().take_while(|h| matches!(h, Held::Value(_))).count();
                            if waits > 0
                                && matches!(held.get(waits), Some(Held::Run(..)))
                                && held[..waits].iter().all(|h| matches!(h, Held::Value(w) if w.met()))
                            {
                                crate::copystat::add(crate::copystat::C::PartsTogether, 1);
                            }
                        }
                        if crate::host::late()
                            && let Some(host) = crate::host::host()
                        {
                            // Not waited for: the host keeps the lists
                            // until they are settled.
                            host.execute_late(lists, order);
                        } else {
                            let ran = {
                                let runs: Vec<&crate::host::HostList> =
                                    order.iter().map(|&i| lists[i].host()).collect();
                                match crate::host::host() {
                                    Some(host) => {
                                        host.execute(&runs);
                                        true
                                    }
                                    None => false,
                                }
                            };
                            // They have run: their host lists are used again.
                            if ran {
                                crate::list::recycle(lists, &order);
                            }
                        }
                        if all {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Forced, 1);
                            static ONCE: AtomicBool = AtomicBool::new(false);
                            if !ONCE.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    "a queue still held a submission at a present: its fence was not reached"
                                );
                            }
                        }
                    }
                    // Behind what was sent to the card and not waited
                    // for, if anything was.
                    Held::Signal(fence, value) => {
                        if !crate::host::late_signal(fence, value) {
                            crate::fence::set(fence as This, value);
                        }
                    }
                }
                moved = true;
            }
            if held.is_empty() {
                lock(&WAITING).retain(|&w| w != q);
            }
        }
        if !moved {
            break;
        }
    }
}

/// Before a submission of ours that is waited for, or a wait for flights by
/// a thread of the title's: what the title gave its queues before goes to the
/// card first ([`behind`]).
#[cfg(windows)]
pub(crate) fn before_sync() {
    if behind::on() {
        behind::drain();
    }
}

/// Whether submissions go into the line of a thread of ours ([`behind`]).
#[cfg(windows)]
pub(crate) fn line_on() -> bool {
    behind::on()
}

/// Lists in the line may have been translated ([`crate::list::thin`]).
#[cfg(windows)]
pub(crate) fn line_moved() {
    behind::wake();
}

/// This thread does work the line waits for: it does not wait for the line.
#[cfg(windows)]
pub(crate) fn no_drain_here() {
    behind::no_drain_here();
}

/// Submissions the title made that the host has not begun ([`behind`]).
#[cfg(windows)]
pub(crate) fn queued() -> u64 {
    behind::queued()
}

/// For the frame-rate line.
#[cfg(windows)]
pub(crate) fn behind_line(frames: f64) {
    if behind::on() {
        crate::list::thin::line(frames);
        behind::line(frames);
        ahead_line(frames);
    }
}

/// The list ahead of the next frame ([`ahead_of_frame`]): 0 not begun, 1 being
/// recorded by its thread, 2 recorded; and the list.
#[cfg(windows)]
struct Ahead {
    state: u8,
    lists: Vec<crate::list::Detached>,
}

// SAFETY: a host list and what it holds, handed from the thread that records
// it to the one that sends it, as the line hands its submissions on.
#[cfg(windows)]
unsafe impl Send for Ahead {}

#[cfg(windows)]
static AHEAD: (std::sync::Mutex<Ahead>, std::sync::Condvar) =
    (std::sync::Mutex::new(Ahead { state: 0, lists: Vec::new() }), std::sync::Condvar::new());

/// The list ahead of the frame being sent has been sent, or there was none.
#[cfg(windows)]
static AHEAD_SENT: AtomicBool = AtomicBool::new(false);

/// There is no thread to record the lists ahead of frames: they are recorded
/// where they are sent.
#[cfg(windows)]
static AHEAD_NONE: AtomicBool = AtomicBool::new(false);

/// Since the last frame-rate line: microseconds the line's thread waited for
/// lists ahead of frames, and the lists it sent.
#[cfg(windows)]
static AHEAD_WAITED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Ahead of the first submission since the last present, and of a present
/// nothing was submitted before: the list of the frame's passes over the
/// heap's views (`crate::draw::passes_ahead`), sent as a submission of its
/// own. Called by the line's thread alone ([`behind`]), which sends the
/// submissions in their order.
///
/// From PastiiJay/klbf-lab a5f5a75 by way of Fayberr/Victory-United b963101f
/// (GPL-3.0, as this); there the queues' own threads sent it.
#[cfg(windows)]
fn ahead_of_frame(host: &crate::host::Host) {
    if !crate::draw::passes_ahead() || AHEAD_SENT.swap(true, Ordering::Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    let lists = {
        let _waiting = crate::timeline::span("the line: the list ahead of the frame is waited for");
        let mut ahead = lock(&AHEAD.0);
        if ahead.state == 0 {
            // Not begun (the first frame, no thread for it, or
            // `LEONIDA_PASSES_AHEAD=2`): recorded here.
            drop(ahead);
            crate::list::ahead_of_frame().into_iter().collect()
        } else {
            while ahead.state == 1 {
                ahead = AHEAD.1.wait(ahead).unwrap_or_else(|e| e.into_inner());
            }
            ahead.state = 0;
            std::mem::take(&mut ahead.lists)
        }
    };
    AHEAD_WAITED[0].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    if !lists.is_empty() {
        AHEAD_WAITED[1].fetch_add(1, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::capture::op(0, || "RUN the list of ours ahead of the frame (its passes over the heap's views)".to_string());
        // (Split: the buffer views' list, then the textures', as one list had them.)
        let order = (0..lists.len()).collect();
        host.execute_late(lists, order);
    }
}

/// The list ahead of a frame as two lists recorded at once (`crate::draw::ahead_split`): the
/// buffer views' pass on this thread, the textures' on one beside it; in that order.
#[cfg(windows)]
fn record_ahead_split() -> std::thread::Result<Vec<crate::list::Detached>> {
    use crate::draw::AheadPart;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    /// A recorded list handed back from the thread beside.
    struct Sent(Option<crate::list::Detached>);
    // SAFETY: a closed host list, handed from the thread that recorded it to the one that sends it
    // (as `Ahead` hands it on).
    unsafe impl Send for Sent {}
    let began = std::time::Instant::now();
    let (buffers, textures) = if ahead_kept_thread() {
        // Leonida: the textures' half on the thread kept for it ([`AHEAD_BESIDE`]).
        let pending = AHEAD_BESIDE
            .get_or_init(|| {
                beside::Kept::new("leonida-ahead-textures", || {
                    crate::cores::keep_on_fast_cores("leonida-ahead-textures");
                    // As the thread it helps: the line waits for it, so it does not wait for the line.
                    behind::no_drain_here();
                })
                .ok()
            })
            .as_ref()
            .and_then(|kept| kept.start(|| Sent(crate::list::ahead_of_frame_part(AheadPart::Textures))));
        let buffers = catch_unwind(AssertUnwindSafe(|| crate::list::ahead_of_frame_part(AheadPart::Buffers)));
        let textures = match pending.and_then(|done| done.recv().ok()) {
            Some(result) => result.map(|sent| sent.0),
            // No kept thread: here, after the buffers.
            None => catch_unwind(AssertUnwindSafe(|| crate::list::ahead_of_frame_part(AheadPart::Textures))),
        };
        (buffers, textures)
    } else {
        std::thread::scope(|scope| {
            let beside = std::thread::Builder::new().name("leonida-ahead-textures".into()).stack_size(8 << 20).spawn_scoped(scope, || {
                crate::cores::keep_on_fast_cores("leonida-ahead-textures");
                // As the thread it helps: the line waits for it, so it does not wait for the line.
                behind::no_drain_here();
                catch_unwind(AssertUnwindSafe(|| Sent(crate::list::ahead_of_frame_part(AheadPart::Textures))))
            });
            let buffers = catch_unwind(AssertUnwindSafe(|| crate::list::ahead_of_frame_part(AheadPart::Buffers)));
            let textures = match beside {
                Ok(thread) => thread.join().and_then(|r| r).map(|sent| sent.0),
                // No thread: here, after the buffers.
                Err(_) => catch_unwind(AssertUnwindSafe(|| crate::list::ahead_of_frame_part(AheadPart::Textures))),
            };
            (buffers, textures)
        })
    };
    let lists: Vec<_> = buffers?.into_iter().chain(textures?).collect();
    if !lists.is_empty() {
        crate::draw::AHEAD_STATS[0].fetch_add(1, Ordering::Relaxed);
        crate::draw::AHEAD_STATS[1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    Ok(lists)
}

/// Leonida: the thread kept for the textures' half of a split list ahead ([`record_ahead_split`]),
/// made at the first split; `None` if it could not be made (each split then records both halves
/// here, one after the other).
#[cfg(windows)]
static AHEAD_BESIDE: std::sync::OnceLock<Option<beside::Kept>> = std::sync::OnceLock::new();

/// Leonida: `LEONIDA_AHEAD_KEPT_THREAD` (on; `0`: off, `LEONIDA_AB` can switch it): the textures'
/// half of a split list ahead ([`crate::draw::ahead_split`]) is recorded by one thread kept for the
/// run ([`AHEAD_BESIDE`]), instead of by a thread made for it each frame. Each of those was a new
/// OS thread with an 8 MiB stack, a choice of the fast cores for it and a line in the log, on the
/// path of the line's thread, which waits for that half: 14,271 such lines in some 2.5 minutes of
/// play on an RTX 4070 Laptop with a Core Ultra 7 155H (2026-12-01). There, with `LEONIDA_AB`
/// turning it every 10 s (18 steady phases a side), the line's thread stood 2.5 ms a frame for the
/// list ahead with it, 5.2 ms without.
#[cfg(windows)]
fn ahead_kept_thread() -> bool {
    crate::toggled!("LEONIDA_AHEAD_KEPT_THREAD")
}

/// Leonida: a thread kept for work handed to it one piece at a time, each waited for by the one
/// that handed it ([`Kept::start`]).
#[cfg(windows)]
mod beside {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Mutex, mpsc};

    type Job = Box<dyn FnOnce() + Send>;

    pub(super) struct Kept {
        jobs: Mutex<mpsc::Sender<Job>>,
    }

    impl Kept {
        /// Makes the thread, named `name`, with an 8 MiB stack (as the threads made for each piece
        /// had); `start` runs on it once, before any piece.
        pub(super) fn new(name: &str, start: fn()) -> std::io::Result<Self> {
            let (jobs, taken) = mpsc::channel::<Job>();
            std::thread::Builder::new().name(name.into()).stack_size(8 << 20).spawn(move || {
                start();
                for job in taken {
                    job();
                }
            })?;
            Ok(Kept { jobs: Mutex::new(jobs) })
        }

        /// Hands `piece` to the thread and returns at once; what it returns (or how it panicked)
        /// comes back on the receiver. `None` if the thread is gone, and then `piece` has not run.
        pub(super) fn start<R: Send + 'static>(
            &self,
            piece: impl FnOnce() -> R + Send + 'static,
        ) -> Option<mpsc::Receiver<std::thread::Result<R>>> {
            let (done, wait) = mpsc::sync_channel(1);
            let job: Job = Box::new(move || {
                // A panic stays in the piece: the thread goes on for the next one.
                let _ = done.send(catch_unwind(AssertUnwindSafe(piece)));
            });
            self.jobs.lock().unwrap_or_else(|e| e.into_inner()).send(job).ok()?;
            Some(wait)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::Kept;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        static STARTED: AtomicUsize = AtomicUsize::new(0);

        /// Every piece runs on the one thread kept, made once (its start runs once), and a piece
        /// that panics leaves the thread there for the next.
        #[test]
        fn pieces_run_on_one_thread_made_once_and_a_panic_stays_in_its_piece() {
            let kept = Kept::new("test-beside", || {
                STARTED.fetch_add(1, Relaxed);
            })
            .expect("the thread");
            let ids: Vec<_> = (0..200)
                .map(|i| {
                    let wait = kept.start(move || (std::thread::current().id(), i)).expect("handed");
                    let (id, got) = wait.recv().expect("an answer").expect("no panic");
                    assert_eq!(got, i);
                    id
                })
                .collect();
            assert_ne!(ids[0], std::thread::current().id(), "not on the caller's thread");
            assert!(ids.iter().all(|id| *id == ids[0]), "one thread for all the pieces");
            assert_eq!(STARTED.load(Relaxed), 1, "made once");
            let panicked = kept.start(|| -> u32 { panic!("a piece that panics") }).expect("handed").recv().expect("an answer");
            assert!(panicked.is_err(), "the panic comes back to the one that waits");
            let after = kept.start(|| std::thread::current().id()).expect("handed").recv().expect("an answer").expect("no panic");
            assert_eq!(after, ids[0], "the same thread after a panicking piece");
        }
    }
}

/// The line's thread is at a present, with everything of that frame sent: the
/// list ahead of the next one is recorded from now on, by a thread of its own,
/// beside the present and whatever comes before the next frame's first
/// submission. (Begun at the title's present call instead it no longer saw
/// what the title wrote into its heap while the line caught up, and what
/// streamed in flickered: the fork's run ve173.)
#[cfg(windows)]
fn ahead_begin() {
    AHEAD_SENT.store(false, Ordering::Relaxed);
    if !crate::draw::passes_ahead() {
        return;
    }
    // None is begun, so each is recorded where it is sent, by this thread.
    if crate::draw::passes_ahead_where_sent() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                "the once-a-frame passes over the heap's views are recorded into a list of ours at each frame's first \
                 submission, by the thread that sends it (LEONIDA_PASSES_AHEAD=2; 1: by a thread of its own, from the present \
                 before on)"
            )
        });
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let worker = || {
            crate::cores::keep_on_fast_cores("leonida-ahead");
            // The line waits for this thread: it does not wait for the line.
            behind::no_drain_here();
            loop {
                {
                    let mut ahead = lock(&AHEAD.0);
                    while ahead.state != 1 {
                        ahead = AHEAD.1.wait(ahead).unwrap_or_else(|e| e.into_inner());
                    }
                }
                let recorded = if crate::draw::ahead_split() {
                    record_ahead_split()
                } else {
                    std::panic::catch_unwind(crate::list::ahead_of_frame).map(|list| list.into_iter().collect())
                };
                let Ok(lists) = recorded else {
                    // The line's thread would wait for the list for good.
                    crate::host::fail(format_args!("the thread that records the lists ahead of frames panicked"));
                };
                let mut ahead = lock(&AHEAD.0);
                ahead.lists = lists;
                ahead.state = 2;
                drop(ahead);
                AHEAD.1.notify_all();
            }
        };
        match std::thread::Builder::new().name("leonida-ahead".into()).stack_size(8 << 20).spawn(worker) {
            Ok(_) => tracing::info!(
                "the once-a-frame passes over the heap's views are recorded into a list of ours sent ahead of each frame's \
                 first submission (LEONIDA_PASSES_AHEAD=0: into the list that asks first, as before)"
            ),
            Err(e) => {
                tracing::warn!(error = %e, "no thread for the list ahead of a frame: it is recorded where it is sent");
                AHEAD_NONE.store(true, Ordering::Relaxed);
            }
        }
    });
    if AHEAD_NONE.load(Ordering::Relaxed) {
        return;
    }
    let mut ahead = lock(&AHEAD.0);
    // (The one before was taken, at this present at the latest. One left from
    // before the line was last off, `crate::ab`, is sent first as it is.)
    if ahead.state == 0 {
        ahead.state = 1;
        drop(ahead);
        AHEAD.1.notify_all();
    }
}

/// For the frame-rate line.
#[cfg(windows)]
fn ahead_line(frames: f64) {
    if !crate::draw::passes_ahead() {
        return;
    }
    let [lists, micros, buffers, textures] = [0, 1, 2, 3].map(|i| crate::draw::AHEAD_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let [waited, sent] = [0, 1].map(|i| AHEAD_WAITED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "lists of ours ahead of a frame's first submission, for its passes over the heap's views (LEONIDA_PASSES_AHEAD=0: in the \
         list that asks first; 2: recorded where they are sent): {lists:.2} recorded a frame in {:.1} ms, {sent:.2} sent; the \
         line's thread stood {:.1} ms a frame for them; lists left to make the pass for themselves: {buffers:.2} (buffers), \
         {textures:.2} (textures) a frame",
        micros / 1000.0,
        waited / 1000.0
    );
}

/// Whether a queue may pass `wait`: memory holds the value, or, with
/// submissions sent to the card without a wait (`crate::host::late`), it
/// will once those in the air have run.
#[cfg(windows)]
fn value_met(wait: &crate::list::ValueWait) -> bool {
    wait.met() || (crate::host::late() && crate::host::late_met(wait))
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        #[cfg(windows)]
        held: Default::default(),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    let left = object::release_boxed::<Queue>(this);
    #[cfg(windows)]
    if left == 0 {
        lock(&WAITING).retain(|&q| q != this as usize);
    }
    left
}

/// Runs the lists' host lists and waits for them (decision 0007). A queue
/// that waits for a fence keeps them until the fence is reached.
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    let _called = crate::timeline::span("the title's ExecuteCommandLists");
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::title_thread();
    // Leonida: with frame generation, a frame's first submission to a direct queue ends its
    // simulation for Reflex (`LEONIDA_FG_MARKERS`).
    #[cfg(windows)]
    if !this.is_null() && queue(this).kind == DIRECT {
        crate::fg::title_submits();
    }
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        // Counted for the graphics heap's twin (`crate::heap_twin`; nothing without it).
        crate::heap_twin::title_submits();
        if behind::on() && !this.is_null() {
            behind::submit(this, lists);
            return;
        }
        if cuts() && !this.is_null() {
            submit_cut(this, lists);
            return;
        }
        if waits() && split() && !this.is_null() {
            submit_split(this, lists);
            return;
        }
        // A list that waits for a memory value not there yet: the queue
        // holds the submission, as it does behind a fence.
        if waits() && !this.is_null() {
            let unmet = crate::list::unmet_waits(lists);
            if !unmet.is_empty() {
                static SEEN: AtomicU64 = AtomicU64::new(0);
                if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(kind = queue(this).kind, ?unmet, "a submission is held for a memory value");
                }
                lock(&queue(this).held).extend(unmet.into_iter().map(Held::Value));
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
        }
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order)
        });
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::host_list(l) {
                    Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        let host_lists: Vec<_> = lists
            .iter()
            .filter_map(|&l| crate::list::host_list(l))
            .collect();
        host.execute(&host_lists);
        crate::list::tables_done(lists);
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held(false);
        return;
    }
    let _ = this;
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

/// The start of a present plane: frame token, then the plane's resources.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
}
/// Retail PresentX adds source-rectangle and destination pointers, a color
/// space and seven option words after the common prefix. Older callers pass
/// only the prefix for single-plane presents.
#[cfg(windows)]
#[repr(C)]
struct RetailPlane {
    prefix: Plane,
    source_rects: *const (),
    destination: *const (),
    color_space: u32,
    options: [u32; 7],
}
#[cfg(windows)]
const _: () = assert!(size_of::<RetailPlane>() == 72);

#[cfg(windows)]
fn overlay_resource(parameters: *const Plane) -> Option<This> {
    plane_resource(parameters, 1)
}

/// Leonida: plane `index`'s colour space (`DXGI_COLOR_SPACE_TYPE`) from a retail PresentX; none if unreadable.
#[cfg(windows)]
fn plane_color_space(parameters: *const Plane, index: usize) -> Option<u32> {
    if parameters.is_null() {
        return None;
    }
    let at = parameters
        .cast::<RetailPlane>()
        .wrapping_add(index)
        .cast::<u8>()
        .wrapping_add(std::mem::offset_of!(RetailPlane, color_space));
    let mut bytes = [0; size_of::<u32>()];
    crate::host::read_into(at, &mut bytes).then(|| u32::from_ne_bytes(bytes))
}

/// Leonida: the plane indices shown as `[scene, interface]` and the scene's colour space. Only with
/// `LEONIDA_HDR=1` are the colour spaces read: the title then passes its SDR interface first and the HDR scene
/// second (`crate::host::hdr::plane_order`). Otherwise `[0, 1]` and nothing read, as before.
#[cfg(windows)]
fn plane_order(parameters: *const Plane, planes: u32) -> ([usize; 2], Option<u32>) {
    if !crate::host::hdr::enabled() || planes == 0 {
        return ([0, 1], None);
    }
    if planes < 2 {
        return ([0, 1], plane_color_space(parameters, 0));
    }
    let spaces = [plane_color_space(parameters, 0), plane_color_space(parameters, 1)];
    static LAST: std::sync::Mutex<Option<[Option<u32>; 2]>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last != Some(spaces) {
        *last = Some(spaces);
        tracing::info!(?spaces, "HDR: the colour spaces of the title's present planes");
    }
    let order = crate::host::hdr::plane_order(spaces);
    (order, spaces[order[0]])
}

/// Plane `index`'s first resource.
#[cfg(windows)]
fn plane_resource(parameters: *const Plane, index: usize) -> Option<This> {
    // Read only the prefix at the 72-byte retail PresentX stride. A caller
    // using a different layout can still present its base plane safely.
    let second = parameters.cast::<RetailPlane>().wrapping_add(index).cast::<u8>();
    let mut prefix = [0; size_of::<Plane>()];
    if !crate::host::read_into(second, &mut prefix) {
        return None;
    }
    // SAFETY: the prefix has the C layout above and its bytes were copied.
    let plane = unsafe { prefix.as_ptr().cast::<Plane>().read_unaligned() };
    let mut pointer = [0; size_of::<This>()];
    if plane.count == 0
        || plane.resources.is_null()
        || !crate::host::read_into(plane.resources.cast(), &mut pointer)
    {
        return None;
    }
    let resource = usize::from_ne_bytes(pointer) as This;
    crate::resource::is_resource(resource).then_some(resource)
}
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, token: u64, _flags: u32) {
    // (Leonida: the counters of frame generation's Reflex frames compare its token with ours.)
    #[cfg(windows)]
    if !this.is_null() && queue(this).kind == DIRECT {
        crate::fg::title_submits_token(token);
    }
    #[cfg(not(windows))]
    let _ = token;
    execute(this, count, lists);
}

/// `D3D12_COMMAND_LIST_TYPE_DIRECT`: the queue kind that draws.
#[cfg(windows)]
const DIRECT: u32 = 0;
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's queue Signal");
    #[cfg(windows)]
    if behind::on() && !this.is_null() {
        behind::signal(this, fence, value);
        return S_OK;
    }
    // A queue that waits signals after what it holds.
    #[cfg(windows)]
    if hold(this, || Held::Signal(fence as usize, value)) {
        return S_OK;
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    #[cfg(windows)]
    if crate::host::late_signal(fence as usize, value) {
        return S_OK;
    }
    let _ = this;
    crate::fence::signal(fence, value)
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's queue Wait");
    #[cfg(windows)]
    if !this.is_null() {
        let now = crate::fence::completed(fence);
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(kind = queue(this).kind, now, value, "a queue is told to wait for a fence");
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || format!("WAIT queue kind {} for fence {fence:?} value {value} (now {now})", queue(this).kind));
        if behind::on() && waits() {
            behind::wait(this, fence, value);
            return S_OK;
        }
        let behind = {
            let mut held = lock(&queue(this).held);
            let behind = !held.is_empty() || now < value;
            if behind && waits() {
                held.push(Held::Wait(fence as usize, value));
            }
            behind
        };
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    kind = queue(this).kind,
                    now,
                    value,
                    held = waits(),
                    "a queue waits for a fence not reached yet"
                );
            }
        }
        if behind && waits() {
            {
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                }
            }
            // The fence may have got there meanwhile.
            release_held(false);
        }
    }
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                let now = (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64;
                #[cfg(all(windows, feature = "diagnostics"))]
                crate::host::spans::stamped(at as usize, now);
                as_loaded(now, at as usize, gpu_load())
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::timeline::told("written when its list had run", at as usize, value);
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
            #[cfg(windows)]
            windows_sys::Win32::System::Threading::WakeByAddressAll(at.cast());
        }
    }
}

/// What the title's GPU time is made to look like, in ticks
/// (`LEONIDA_GPU_LOAD_MS`; unset: as it is).
///
/// The title asks for four GPU timestamps a frame, in pairs of 16 bytes, the
/// start in the second eight and the end in the first. All of them are written
/// when the frame's last submissions land, within microseconds, so every pair
/// says the card did nothing.
fn gpu_load() -> u64 {
    static LOAD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LOAD.get_or_init(|| {
        let ms = std::env::var("LEONIDA_GPU_LOAD_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        ms * (TIMESTAMP_FREQUENCY / 1000)
    })
}

/// The timestamp written at `at` when the clock says `now`, if a pair's start
/// is to lie `load` ticks before its end.
fn as_loaded(now: u64, at: usize, load: u64) -> u64 {
    if at & 8 != 0 {
        now.saturating_sub(load).max(1)
    } else {
        now
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Shows the first plane's first resource in our window.
///
/// shortcut: one plane, no scaling or placement, the source expected in
/// the common state.
extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = this;
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::copystat::present_begins();
    let called = crate::timeline::span("the title's Present");
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::title_thread();
    // Submissions sent to the card and not waited for are settled first,
    // and what that frees runs in its own order, before anything is forced.
    #[cfg(windows)]
    if behind::on() {
        // The present goes into the line of what the queues were given.
    } else if crate::host::late() && !crate::host::late_free_present() {
        crate::host::settle_for_present();
        release_held(false);
        crate::host::settle_for_present();
    } else if crate::host::late() {
        // The present is sent ahead too: what waits for a value a flight
        // will write runs behind that flight, and nothing is settled here.
        release_held(false);
    }
    // shortcut: what a queue still holds at a present runs now, whatever
    // its fence: a wait is not kept across frames.
    #[cfg(windows)]
    if !behind::on() {
        release_held(forces());
    }
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    // Leonida: with frame generation, the Reflex frame this present shows (`LEONIDA_FG_MARKERS`),
    // kept by its number for the presenter.
    #[cfg(windows)]
    crate::fg::title_presents(
        frame,
        // SAFETY: the title passes `planes` plane descriptions.
        if planes > 0 { unsafe { plane_parameters.as_ref() }.map_or(0, |p| p.token) } else { 0 },
    );
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched, packed) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            static PACKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            let packed = crate::draw::packed();
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
                [since(&PACKED[0], packed[0]), since(&PACKED[1], packed[1])],
            )
        };
        #[cfg(not(windows))]
        let (drawn, dispatched, packed) = (0, 0, [0, 0]);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            packed_direct = packed[0],
            packed_indirect = packed[1],
            "frame presented (since the last line: draws and dispatches, those run on the host, and \
             those of programs run several console groups to a host group, direct and indirect)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
            // `LEONIDA_EARLY_DEPTH`: what became of the console's early depth
            // test in the pixel programs translated so far (those served from
            // the cache are not counted).
            let [given, off, exports] = leonida_shader::emit::early_depth_counts();
            if given + off + exports > 0 {
                tracing::info!(
                    given,
                    off,
                    exports,
                    "pixel programs translated so far whose console code tests depth before them: given the host's early test (LEONIDA_EARLY_DEPTH=1), left with the late test (switch off), left with it as they write depth or stencil"
                );
            }
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::capture::frame_drew(frame, crate::draw::drawn());
        crate::capture::dump_volumes(frame);
        if crate::capture::listed(frame) {
            before_sync();
            crate::capture::dump_targets(frame);
        }
    }
    #[cfg(windows)]
    let (order, scene_space) = plane_order(plane_parameters, planes);
    #[cfg(windows)]
    if behind::on() && !this.is_null() {
        const COPY_SOURCE: u32 = 0x800;
        let first = if planes > 0
            // SAFETY: the title passes `planes` plane descriptions.
            && let Some(plane) = unsafe { plane_parameters.as_ref() }
            && plane.count > 0
            && !plane.resources.is_null()
        {
            // SAFETY: the plane lists `count` resources.
            Some(unsafe { *plane.resources })
        } else {
            None
        };
        // (Leonida: the HDR scene may be the second plane, `plane_order`.)
        let base_res = if order[0] == 0 { first } else { first.and(plane_resource(plane_parameters, order[0])) };
        let take_copy = |resource: This| {
            crate::resource::host_copy(resource).map(|copy| {
                let state = crate::resource::host_transition(resource, COPY_SOURCE).map_or(COPY_SOURCE, |(_, before)| before);
                crate::resource::host_transition(resource, state);
                // (Lists not translated yet leave it in no state yet: the
                // one it is in when its turn in the line comes.)
                let state = if crate::list::thin::wanted() { u32::MAX } else { state };
                (resource as usize, copy, state)
            })
        };
        let texture = base_res.and_then(take_copy);
        let overlay = (planes > 1 && !plane_parameters.is_null())
            .then(|| if order[1] == 0 { first } else { overlay_resource(plane_parameters) })
            .flatten()
            .filter(|&over_res| base_res != Some(over_res))
            .and_then(take_copy);
        let resource = texture.as_ref().map_or(0, |t| t.0);
        behind::present(
            this,
            texture.map(|(_, copy, state)| (copy, state)),
            overlay.map(|(_, copy, state)| (copy, state)),
            Shown { frame, resource, color_space: scene_space },
        );
        called.end();
        #[cfg(feature = "diagnostics")]
        frame_ends();
        return S_OK;
    }
    #[cfg(windows)]
    if planes > 0
        // SAFETY: the title passes `planes` plane descriptions.
        && let Some(plane) = unsafe { plane_parameters.as_ref() }
        && plane.count > 0
        && !plane.resources.is_null()
        // SAFETY: the plane lists `count` resources.
        && let first = unsafe { *plane.resources }
        && let Some(resource) = if order[0] == 0 { Some(first) } else { plane_resource(plane_parameters, order[0]) }
        && let Some(texture) = crate::resource::host_resource(resource)
        && let Some(host) = crate::host::host()
    {
        const COPY_SOURCE: u32 = 0x800;
        let state = crate::resource::host_transition(resource, COPY_SOURCE)
            .map_or(COPY_SOURCE, |(_, before)| before);
        let overlay = (planes > 1)
            .then(|| if order[1] == 0 { Some(first) } else { overlay_resource(plane_parameters) })
            .flatten()
            .filter(|&over_res| over_res != resource)
            .and_then(|over_res| {
                crate::resource::host_resource(over_res).map(|over_tex| {
                    let over_state = crate::resource::host_transition(over_res, COPY_SOURCE)
                        .map_or(COPY_SOURCE, |(_, before)| before);
                    (over_res, over_tex, over_state)
                })
            });
        show_planes(
            texture,
            state,
            overlay.as_ref().map(|(_, tex, st)| (*tex, *st)),
            Shown { frame, resource: resource as usize, color_space: scene_space },
        );
        crate::resource::host_transition(resource, state);
        if let Some((over_res, _, over_state)) = overlay {
            crate::resource::host_transition(over_res, over_state);
        }
        let _ = host;
    }
    #[cfg(not(windows))]
    let _ = (planes, plane_parameters);
    called.end();
    #[cfg(all(windows, feature = "diagnostics"))]
    frame_ends();
    S_OK
}

/// Diagnostics: the title's present is over.
#[cfg(all(windows, feature = "diagnostics"))]
fn frame_ends() {
    crate::timeline::presented();
    crate::faultbook::frame();
    crate::ab::presented(|switch, was, will| {
        if switch == "LEONIDA_ASYNC_SUBMIT" && was && !will {
            behind::leave();
        }
    });
}

/// The frame a present shows, and the title's resource it shows.
#[cfg(windows)]
#[derive(Clone, Copy)]
struct Shown {
    frame: u64,
    resource: usize,
    /// Leonida: the scene plane's colour space, read only with `LEONIDA_HDR=1` (`plane_order`).
    color_space: Option<u32>,
}

/// Shows `texture` (with optional `overlay` plane blended over it) in our window.
#[cfg(windows)]
fn show_planes(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    state: u32,
    overlay: Option<(&windows::Win32::Graphics::Direct3D12::ID3D12Resource, u32)>,
    what: Shown,
) {
    let Some(host) = crate::host::host() else {
        return;
    };
    if crate::host::hdr::enabled() {
        crate::host::hdr::set_plane_color_space(what.color_space);
    }
    let shown = host.present_planes(texture, state, overlay, what.frame);
    #[cfg(feature = "diagnostics")]
    blinks(what.frame, what.resource as This, state, shown);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (shown, what.resource);
}

/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page, of a pool registered for 64 KiB pages.
const PAGE: u64 = 64 << 10;
/// Bytes per mapped page when the call has the flag for 2 MiB pages (the pool was registered for them).
const LARGE_PAGE: u64 = 2 << 20;
/// The page-mapping flags: the call does not depend on work in flight, and its pages are 2 MiB.
#[cfg(test)]
const MAPPING_NO_DEPENDENCY: u32 = 1;
const MAPPING_LARGE_PAGES: u32 = 2;

/// Bytes per page of a mapping call by its flags.
const fn page_bytes(flags: u32) -> u64 {
    if flags & MAPPING_LARGE_PAGES != 0 { LARGE_PAGE } else { PAGE }
}

/// Walks the ranges of the batches as the calls map them: `map(destination, source, bytes)` once per
/// run (source 0: unmapped), in the order asked. Returns whether every range was valid and mapped.
fn map_ranges(
    batches: &[PageBatch],
    pool: u64,
    pool_pages: u32,
    page: u64,
    map: &mut dyn FnMut(u64, u64, u64) -> bool,
) -> bool {
    let mut ok = true;
    for b in batches {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * page;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * page;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * page, source, page)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    ok
}

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages). Done at once: every earlier
/// submission has run. The pages are 64 KiB, or 2 MiB with the flag for them.
extern "system" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    flags: u32,
) -> HRESULT {
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    map_batches(this, batches.unwrap_or(&[]), pool, pool_pages, flags)
}

/// Slot 29: maps pages to one destination (destination, range count, ranges, pool, pool pages, flags): the
/// batch call above for one destination.
extern "system" fn copy_page_mappings_one(
    this: This,
    destination: u64,
    count: u32,
    ranges: *const PageRange,
    pool: u64,
    pool_pages: u32,
    flags: u32,
) -> HRESULT {
    if ranges.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let batch = PageBatch { destination, count, ranges };
    map_batches(this, std::slice::from_ref(&batch), pool, pool_pages, flags)
}

/// Slot 30: unmaps pages (destination, pages, flags): the pages from the destination on are unmapped (one range
/// of the unmapped kind).
extern "system" fn unmap_pages(this: This, destination: u64, pages: u32, flags: u32) -> HRESULT {
    let range = PageRange { kind: 2, start: 0, count: pages };
    let batch = PageBatch { destination, count: 1, ranges: &range };
    map_batches(this, std::slice::from_ref(&batch), 0, 0, flags)
}

fn map_batches(this: This, batches: &[PageBatch], pool: u64, pool_pages: u32, flags: u32) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    let _called = crate::timeline::span("the title's CopyPageMappings");
    let page = page_bytes(flags);
    let mut ok = true;
    let many = crate::resource::many_page_mapper();
    let later = crate::resource::later_page_mapper().filter(|_| alias_behind());
    let mut gathered: Vec<(u64, u64, u64)> = Vec::new();
    let mut map = |to: u64, from: u64, len: u64| match (many, later) {
        (Some(_), _) | (_, Some(_)) => {
            gathered.push((to, from, len));
            true
        }
        _ => map(to, from, len),
    };
    ok &= map_ranges(batches, pool, pool_pages, page, &mut map);
    if let Some(later) = later {
        // What the ranges are to show is looked up here, in the title's call (it maps other
        // pages into the pool next); the mapping itself is another thread's.
        if ok && !gathered.is_empty() {
            behind::alias_later(this, later(&gathered));
        }
    } else if let Some(many) = many {
        ok &= many(&gathered);
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed"));
    }
    S_OK
}

/// Whether the title's page-mapping copies are done by a thread of ours behind its call
/// (`LEONIDA_ALIAS_LATER=0`: in the call, as before; needs the line of submissions).
///
/// While the world streams in (and while the player drives) the title maps 1,000-3,000 pages of
/// 64 KiB a second this way, each an unmapping and a mapping at 60-300 us (the unmapping flushes
/// every processor's translations): 600-1,900 ms of its thread a second, 69 ms a frame in 2.2
/// calls with the longest 188 ms, and in the chain a present waits for while the card stood
/// idle 79-122 ms a frame (timelines and the streaming log of 2026-11-27, Series X profile,
/// Ryzen 5 7600X). The title's CPU does not read the addresses mapped (the GPU's side of its
/// tiled heap): the layer does, for the textures there. So the call only looks up which
/// physical pages the ranges are to show and leaves; the mapping is done by a thread of its
/// own, in the order asked, and the queue's line gets an entry that every later submission and
/// present of the title stands behind until those mappings are done (`behind::alias_later`).
/// Submissions already in the line run before it, as on the console's queue. Whoever reads
/// title memory outside that order (the passes ahead of a frame) may see a page as it was for a
/// moment longer; the mapping tells the GPU side when it is there, as every mapping does.
pub(crate) fn alias_behind() -> bool {
    line_on() && crate::toggled!("LEONIDA_ALIAS_LATER")
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 17] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (27, copy_page_mappings_one as *const ()), // 0xd8 page mapping, one destination
    (28, unmap_pages as *const ()),           // 0xe0 page unmapping
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

/// Slots of a queue's table: the console's has 38 (0 to 37), so a call to the last two lands on a
/// method of ours and not past the table.
const QUEUE_SLOTS: usize = 38;

/// Slot 37: queue wait with sync options (fence, value, options), which a queue
/// that runs what it is given in order has no use for: it is the queue's wait.
extern "system" fn wait_x(this: This, fence: This, value: u64, _options: *const ()) -> HRESULT {
    wait(this, fence, value)
}

const fn queue_table(newer: bool) -> [*const (); QUEUE_SLOTS] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, QUEUE_SLOTS>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        // 36 (live debug) stays the logged failure of the missing methods.
        f[37] = wait_x as *const ();
    }
    f
}

static FUNCTIONS: Table<QUEUE_SLOTS> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<QUEUE_SLOTS> = Table(queue_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    /// The last two slots of a newer queue (36, 37) are in the table: a call to either lands on a
    /// method, 37 being the wait, 36 the logged failure. Red before: the table had 36 slots.
    #[test]
    fn newer_queues_have_the_slots_36_and_37() {
        let table = queue_table(true);
        assert_eq!(table.len(), 38);
        assert_eq!(FUNCTIONS.0.len(), 38);
        assert_eq!(NEWER_FUNCTIONS.0.len(), 38);
        assert_eq!(table[37], wait_x as *const ());
        let (live_debug, wait_options): (
            extern "system" fn(This) -> HRESULT,
            extern "system" fn(This, This, u64, *const ()) -> HRESULT,
        ) =
            // SAFETY: the slots hold methods of these shapes.
            unsafe {
                (
                    std::mem::transmute::<*const (), extern "system" fn(This) -> HRESULT>(table[36]),
                    std::mem::transmute::<*const (), extern "system" fn(This, This, u64, *const ()) -> HRESULT>(table[37]),
                )
            };
        let null = std::ptr::null();
        assert_eq!(live_debug(null), object::E_NOTIMPL);
        // The wait of a null fence is refused as the queue's wait refuses it.
        assert_eq!(wait_options(null, null, 1, std::ptr::null()), E_INVALIDARG);
    }

    /// The runs a call maps, as (destination, source, bytes), for ranges of a pool at 0x1000_0000.
    fn mapped(page: u64) -> Vec<(u64, u64, u64)> {
        let ranges = [
            PageRange { kind: 0, start: 2, count: 3 },
            PageRange { kind: 1, start: 7, count: 2 },
            PageRange { kind: 2, start: 0, count: 1 },
        ];
        let batch = PageBatch { destination: 0x4000_0000, count: 3, ranges: ranges.as_ptr() };
        let mut runs = Vec::new();
        assert!(map_ranges(std::slice::from_ref(&batch), 0x1000_0000, 16, page, &mut |to, from, len| {
            runs.push((to, from, len));
            true
        }));
        runs
    }

    /// The flag for 2 MiB pages sizes the pages: 64 KiB without it. Red before: 64 KiB always.
    #[test]
    fn page_mappings_take_the_page_size_of_their_flags() {
        assert_eq!(page_bytes(0), 64 << 10);
        assert_eq!(page_bytes(MAPPING_NO_DEPENDENCY), 64 << 10);
        assert_eq!(page_bytes(MAPPING_LARGE_PAGES), 2 << 20);
        assert_eq!(page_bytes(MAPPING_LARGE_PAGES | MAPPING_NO_DEPENDENCY), 2 << 20);
        let small = mapped(PAGE);
        assert_eq!(small[0], (0x4000_0000, 0x1000_0000 + 2 * 0x1_0000, 3 * 0x1_0000));
        assert_eq!(small[1], (0x4003_0000, 0x1000_0000 + 7 * 0x1_0000, 0x1_0000));
        assert_eq!(small[3], (0x4005_0000, 0, 0x1_0000));
        let large = mapped(page_bytes(MAPPING_LARGE_PAGES));
        assert_eq!(large[0], (0x4000_0000, 0x1000_0000 + 2 * 0x20_0000, 3 * 0x20_0000));
        assert_eq!(large[1], (0x4060_0000, 0x1000_0000 + 7 * 0x20_0000, 0x20_0000));
        assert_eq!(large[3], (0x40a0_0000, 0, 0x20_0000));
    }

    /// The two methods of the mapping that were missing are in the table, in each layout, at the slots
    /// before the batch's (newer layout 29, 30 and 31).
    #[test]
    fn the_single_destination_mapping_and_the_unmapping_have_their_slots() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(new[29], copy_page_mappings_one as *const ());
        assert_eq!(new[30], unmap_pages as *const ());
        assert_eq!(new[31], copy_page_mappings as *const ());
        assert_eq!(old[27], new[29]);
        assert_eq!(old[28], new[30]);
        // Without arguments they fail as the batch does, and do not read past them.
        let null = std::ptr::null();
        assert_eq!(copy_page_mappings_one(null, 0x1000, 1, std::ptr::null(), 0, 0, 0), E_INVALIDARG);
    }

    #[test]
    fn a_pair_of_timestamps_shows_the_load_it_is_given() {
        let (start, end) = (0x000d_0419_6698, 0x000d_0419_6690);
        assert_eq!(as_loaded(5_000_000, end, 4_000_000) - as_loaded(5_000_000, start, 4_000_000), 4_000_000);
        assert_eq!(as_loaded(5_000_000, start, 0), 5_000_000);
        assert_eq!(as_loaded(5, start, 100), 1);
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }
}

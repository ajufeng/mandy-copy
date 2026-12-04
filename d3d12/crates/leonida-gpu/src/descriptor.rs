//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering::{AcqRel, Acquire, Release}};

#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    // Renderer port #2: its record is looked at again with the title's own.
    crate::port_descriptors::mark(handle);
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Whether [`sync_heaps`] is done (`LEONIDA_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`LEONIDA_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("LEONIDA_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`LEONIDA_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("LEONIDA_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) = (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("leonida-heap-sync".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("leonida-heap-sync");
            // (The submitting thread waits for its rounds: `LEONIDA_HELPER_PRIORITY`.)
            let mut priority = crate::cores::Priority::new();
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends.
            struct Over;
            impl Drop for Over {
                fn drop(&mut self) {
                    SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            loop {
                let mut r = rounds();
                let mut asked = r.0 != r.1;
                while !asked {
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.0 != r.1;
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    asked = r.0 != r.1;
                    if over.timed_out() {
                        break;
                    }
                }
                drop(r);
                priority.keep();
                let _over = asked.then(|| {
                    last = std::time::Instant::now();
                    Over
                });
                let _round =
                    crate::timeline::span(if asked { "the heaps' records, for a submission" } else { "the heaps' records, early" });
                let _ = std::panic::catch_unwind(sync_heaps);
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

/// Renderer port #7 (`crate::port_journal`, from renderer patch #4): [`begin_sync_heaps`] for a
/// submission that needs round `mark` (one that began after what it waits
/// for was written, `crate::port_journal::round_after`): asked for if it has not
/// been. 0: as [`begin_sync_heaps`].
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    drop(rounds);
    if asked {
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::LATE_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        crate::port_journal::STATS[crate::port_journal::EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// Renderer port #7: the number of a round of the heaps' records that
/// begins after this call, asked for if none is waiting to begin (at the
/// title's submit: the round runs while the submission waits in the line).
/// 0 if the records are not synced by a thread of their own (or it has not
/// started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::port_journal::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::port_journal::STATS[crate::port_journal::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// Renderer port #7: the number of the first round that begins after this
/// call, not asked for ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    // A copy of no bytes touches no heap, wherever it starts.
    if len == 0 {
        return false;
    }
    let (from, to) = (at as u64, (at as u64).saturating_add(len as u64));
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, end, _)| from < end && start < to)
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Leonida: sampler slots [`sync_heaps`] found showing something else than their
/// record names, since the start.
#[cfg(windows)]
static SAMPLERS_AGAIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Serializes [`sync_heaps`] against tests that inspect a slot before
/// the next sync without racing the background sync thread.
#[cfg(test)]
static TEST_SYNC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream Leonida 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `LEONIDA_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    #[cfg(test)]
    let _test_sync = TEST_SYNC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    // (Once in thirty frames, whichever submission comes first.)
    let samplers_due = {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let last = LAST.load(Relaxed);
        frame.wrapping_sub(last) >= 30 && LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_ok()
    };
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        // Leonida: a sampler heap is looked through whole every so often, for
        // a record the calls and the written pages both missed
        // (`HostHeap::samplers_again`; `LEONIDA_SAMPLERS_AGAIN=0`: not).
        if heap.samplers() && samplers_due && crate::toggled!("LEONIDA_SAMPLERS_AGAIN") {
            let mut records = vec![0u8; (u64::from(mirrored_count) * step) as usize];
            if crate::host::read_into(start as *const u8, &mut records) {
                let made = host.samplers_again(start, step, &records);
                if made > 0 {
                    let so_far = SAMPLERS_AGAIN.fetch_add(u64::from(made), Relaxed) + u64::from(made);
                    tracing::warn!(
                        made,
                        so_far,
                        frame,
                        "sampler slots did not show the sampler their record names: made from it"
                    );
                }
            }
        }
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index.
        let before = host.copied_before(frame);
        let of_tables = std::sync::atomic::AtomicU64::new(0);
        crate::land::each_view(true, before.len().div_ceil(SYNC_AT_A_TIME), &|n| {
            for &index in before.chunks(SYNC_AT_A_TIME).nth(n).unwrap_or_default() {
                if host.copied_tabled(index, frame) {
                    of_tables.fetch_add(1, Relaxed);
                } else {
                    host.mirror(index, start + u64::from(index) * step, false);
                }
            }
        });
        let of_tables = of_tables.into_inner();
        tabled += of_tables;
        mirrored += before.len() as u64 - of_tables;
        kinds[4] += before.len() as u64 - of_tables;
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        let began = std::time::Instant::now();
        // Ranges of the heap to look at, and whether a range holds a page the
        // fallback of renderer port #2 looks at whole; the slots its marks told of.
        let mut told: Vec<(u32, u32)> = Vec::new();
        let parts: Vec<(usize, usize, bool)> = if crate::port_descriptors::adopted(start) {
            // Renderer port #2: the slots the title's patched stores and our
            // calls marked, in place of the changed pages; and a few of the
            // pages the watch says were written (asked now and then), whole.
            told = crate::port_descriptors::take(start).unwrap_or_default();
            if crate::port_descriptors::ask_due(frame) {
                crate::port_descriptors::asked(&written.take(start as usize, end as usize));
            }
            let pages = crate::port_descriptors::to_check(frame);
            crate::port_descriptors::plan_parts(start, end, step, mirrored_count, &told, &pages, crate::watch::PAGE)
        } else {
            // Whole records, each in one part only.
            sync_record_parts(written.take(start as usize, end as usize), start as usize, step, mirrored_count)
        };
        spent[0] += since(began);
        // The marks' runs are short: more of them a job.
        let per_job = if told.is_empty() { SYNC_PAGES } else { SYNC_PAGES.max(parts.len() / 48) };
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let found: Vec<std::sync::Mutex<SyncPart>> = parts.chunks(per_job).map(|_| Default::default()).collect();
        crate::land::each_view(true, found.len(), &|n| {
            let mut out = SyncPart::default();
            let mut page_bytes: Vec<u8> = Vec::new();
            let mut changed: Vec<u32> = Vec::new();
            for &(from, to, check) in parts.chunks(per_job).nth(n).unwrap_or_default() {
                // The page's records are read through the kernel, into a
                // copy: a page the title unmaps meanwhile fails the read
                // where 2,048 reads in place would fault.
                page_bytes.resize(to - from, 0);
                if !crate::host::read_into(from as *const u8, &mut page_bytes) {
                    continue;
                }
                // A record across a page boundary is no page of its own.
                if from / crate::watch::PAGE == (to - 1) / crate::watch::PAGE {
                    out.pages += 1;
                }
                out.views += u64::from(crate::watch::guarded(from, to));
                out.bytes += (to - from) as u64;
                let Some((first, count)) = part_records(from, to, start as usize, step, mirrored_count) else {
                    continue;
                };
                let records = &page_bytes[..];
                out.looked += count;
                // Only the records that are not the ones last seen
                // there (`host::Copied::changes`).
                changed.clear();
                // SAFETY: the parts are ranges of the heap apart from one
                // another, and only records that lie whole in one are its.
                unsafe { copied.changes(first as u32, &records[..(count * step) as usize], &mut changed) };
                for &index in &changed {
                    let at = (u64::from(index) - first) as usize * step as usize;
                    let word = |n: usize| {
                        records
                            .get(at + 4 * n..at + 4 * n + 4)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u32::from_le_bytes)
                    };
                    if check && !crate::port_descriptors::was_taken(&told, index) {
                        // Renderer port #2's fallback: what no mark told of.
                        let view = !samplers && word(0) == VIEW_TAG;
                        crate::port_descriptors::missed(index, start + u64::from(index) * step, view, view && host.copied_tabled(index, frame));
                    }
                    if !samplers && word(0) == VIEW_TAG {
                        // A draw's own table: the draw makes what it
                        // reads of it (`draw.rs` `tables`).
                        if host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        // Buffer views and placed textures get no host
                        // slot from this anyway, they wait for a draw
                        // or a pass: noted some frames on, unless a
                        // draw's table turns out to hold them.
                        if matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                            out.wait.push(index);
                            continue;
                        }
                    }
                    // No view, in a slot that shows none: nothing to make or
                    // unmake (32,000 of 41,000 a frame on the water, run
                    // b2-water).
                    if word(0) != VIEW_TAG && host.shows_none(index) {
                        out.nothing += 1;
                        continue;
                    }
                    out.make.push(index);
                    out.kinds[if samplers {
                        3
                    } else if word(0) != VIEW_TAG {
                        0
                    } else if word(2) >> KIND_SHIFT == 0 {
                        1
                    } else {
                        2
                    }] += 1;
                }
            }
            *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
        });
        drop(copied);
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
        }
        spent[1] += since(began);
        let began = std::time::Instant::now();
        crate::land::each_view(true, make.len().div_ceil(SYNC_AT_A_TIME), &|n| {
            for &index in make.chunks(SYNC_AT_A_TIME).nth(n).unwrap_or_default() {
                host.mirror(index, start + u64::from(index) * step, false);
            }
        });
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
}

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    let [twins, moved, lost, biased] = [0, 1, 2, 3].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (LEONIDA_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null, {:.1} kept from 16 bytes before with a bias; LEONIDA_TWIN_BIAS=0: null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames,
            biased as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if pages == 0 {
        return;
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (LEONIDA_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

/// The parts of a heap to look at for the written byte ranges `taken`: the
/// records (of `step` bytes from `start`, the first `count`) any of them
/// touches, each in exactly one part. A part is a run of whole records within
/// one watch page, or a single record that crosses a page boundary, so that a
/// record written in two pieces, the second alone on the next page, is read
/// whole and a failed read of one page cannot hide its neighbour's records.
#[cfg(windows)]
fn sync_record_parts(mut taken: Vec<(usize, usize)>, start: usize, step: u64, count: u32) -> Vec<(usize, usize, bool)> {
    if !taken.is_sorted_by_key(|part| part.0) {
        taken.sort_unstable();
    }
    let mut parts = Vec::new();
    // The first record no part has yet: written ranges may overlap.
    let mut next = 0;
    for (from, to) in taken {
        if from >= to || from < start {
            continue;
        }
        let slots = changed_slots(from, to, start, step, count);
        crate::port_descriptors::each_page_run(start as u64, step, slots.start.max(next), slots.end, crate::watch::PAGE, |index, end| {
            parts.push((start + (index * step) as usize, start + (end * step) as usize, false));
        });
        next = next.max(slots.end);
    }
    parts
}

/// The records a part `[from, to)` holds, `(first slot, count)`: the parts are
/// whole records (`sync_record_parts`, the marks' runs), so the first record
/// starts the part and a record across a watch-page boundary is a part of its
/// own. `None` for a part with no record that has a host counterpart.
#[cfg(windows)]
fn part_records(from: usize, to: usize, start: usize, step: u64, mirrored_count: u32) -> Option<(u64, u64)> {
    let slots = changed_slots(from, to, start, step, mirrored_count);
    if slots.is_empty() || (start + (slots.start * step) as usize) != from {
        return None;
    }
    Some((slots.start, ((to - from) as u64 / step).min(slots.end - slots.start)))
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `LEONIDA_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("LEONIDA_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists and is the one numbered `id`
/// ([`host::HostHeap::id`]) that gave them: a heap made at the address of
/// a dropped one is not.
///
/// Ported from LoverCatys/ruff-lab d843417 (`LEONIDA_HEAP_ID_GUARD`).
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, id: u64, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release_many_for(id, &[(first, n)]);
    }
}

/// Gives back a list's dynamic slots (title heap, heap id, first, how many): the
/// registry's lock taken once, and each host heap's once for the tables that
/// follow each other in it (`LEONIDA_DYNAMIC_BITS=0`: each by itself, as
/// before).
#[cfg(windows)]
pub(crate) fn release_dynamic_many(tables: &[(usize, u64, u32, u32)]) {
    if !host::dynamic_bits() {
        for &(heap, id, first, n) in tables {
            release_dynamic(heap, id, first, n);
        }
        return;
    }
    if tables.is_empty() {
        return;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut runs: Vec<(u32, u32)> = Vec::with_capacity(tables.len());
    let mut rest = tables;
    while let Some(&(heap, id, ..)) = rest.first() {
        // (A run of one heap at one address and one number.)
        let same = rest.iter().take_while(|t| t.0 == heap && t.1 == id).count();
        runs.clear();
        runs.extend(rest[..same].iter().map(|&(_, _, first, n)| (first, n)));
        rest = &rest[same..];
        if heaps.iter().any(|&(_, _, h)| h == heap)
            // SAFETY: registered heaps are live (removed when dropped).
            && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
        {
            host.release_many_for(id, &runs);
        }
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`.
#[cfg(windows)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size);
    }
}

/// Hardware ray tracing: points the shader-visible heaps' slots that view the
/// console structure at `console_va` at the host structure `host_va`, just
/// built or made again elsewhere ([`host::HostHeap::refresh_tlas`]). (Ported
/// from Leslie-d-a/VIctory-NVIDIA-HWRT 61e389e0; original by dakisback2 ecc49d5b.)
#[cfg(windows)]
pub(crate) fn refresh_tlas_views(
    console_va: u64,
    host_va: u64,
    kept: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(_, _, at) in heaps.iter() {
        // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
        // the write lock on `SHADER_HEAPS`.
        let heap = unsafe { &*(at as *const Heap) };
        if !heap.samplers()
            && let Some(Some(host)) = heap.host.get()
        {
            host.refresh_tlas(console_va, host_va, kept);
        }
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        // A list of ours being recorded ahead of a frame may be at it, if
        // shaders see it (`crate::draw::passes_ahead`).
        if self.desc.flags & SHADER_VISIBLE != 0 && self.desc.kind == VIEWS_KIND {
            crate::draw::view_heap_gone(at);
        }
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        drop(heaps);
        #[cfg(windows)]
        crate::port_descriptors::let_go(self.start);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them; without the padding the title
/// leaves unwritten, which made nearly every view a shape of its own:
/// [`normal_placed`]).
/// `LEONIDA_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
/// (With [`list_lock_fast`] those lookups read [`PUBLISHED`] and take no
/// lock at all.)
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
});
pub(crate) const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `LEONIDA_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The view of placed memory with shape `shape` at `address`: what
/// [`shape_of`] took apart.
fn placed_whole(&(unordered, resource, rest): &Shape, address: u64) -> View {
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    View::Placed(unordered, resource, desc)
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet (`made` is
    /// then told it); `None` when the shapes are full (the view is then a
    /// table entry).
    fn shape(&mut self, shape: Shape, made: impl FnOnce(u32, &Shape)) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        made(at, &shape);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let shape = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        Some(placed_whole(shape, address))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet; `made` is then told the
    /// entry, its generation and the view) and that entry's generation.
    fn entry(&mut self, view: View, made: impl FnOnce(u32, u32, &View)) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                // (A reused entry keeps the generation `forget` gave it.)
                let (view, generation) = &self.list[i as usize];
                made(i, *generation, view);
                i
            }
        };
        [i, self.list[i as usize].1]
    }

    /// `resource` was released: the entries naming it are free for reuse,
    /// each under a new generation, which `freed` is told with the entry.
    fn forget(&mut self, resource: usize, mut freed: impl FnMut(u32, u32)) {
        let Some(entries) = self.by_resource.remove(&resource) else {
            return;
        };
        for i in entries {
            let (view, generation) = self.list[i as usize].clone();
            // Entries freed through a view's other resource may hold another
            // view by now.
            if self.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
                continue;
            }
            self.index.remove(&view);
            // (Below the bits that say a record is no table entry.)
            self.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
            freed(i, self.list[i as usize].1);
            // The view's other resource (a counter) keeps a stale entry, which
            // `forget` of that resource skips.
            self.free.push(i);
        }
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| views_write().shape(shape));
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

/// [`VIEWS`] held alone. What is made and freed through it is published as well ([`PUBLISHED`]), whatever
/// [`list_lock_fast`] says at the time: a reader that takes no lock must find every shape and entry there is
/// whenever it is switched on. (A table of a test's own is a plain [`Views`], and tells only whom its test names.)
struct ViewsWrite(std::sync::RwLockWriteGuard<'static, Views>);

fn views_write() -> ViewsWrite {
    ViewsWrite(VIEWS.write().unwrap_or_else(|e| e.into_inner()))
}

impl ViewsWrite {
    /// [`Views::shape`]; a new shape is published.
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        self.0.shape(shape, |number, made| PUBLISHED.shape_made(number, made))
    }

    /// [`Views::entry`]; an entry made for the view is published.
    fn entry(&mut self, view: View) -> [u32; 2] {
        self.0.entry(view, |i, generation, made| {
            view_generation_set(i, generation);
            PUBLISHED.entry_made(i, generation, made);
        })
    }

    /// [`Views::forget`]; every entry it frees is published as free.
    fn forget(&mut self, resource: usize) {
        self.0.forget(resource, |i, generation| {
            view_generation_set(i, generation);
            PUBLISHED.entry_freed(i, generation);
        });
    }
}

/// Whether the list threads read what a draw looks up most without the locks they took for it. Here that is a
/// view by its record words ([`view_at`]) and the placed R9G9B9E5 views of a table ([`r9_view_at`]): both come
/// from [`PUBLISHED`], which a reader only reads. Before, each took the [`VIEWS`] read lock, two changes of one
/// count that every list thread changes, for every slot a draw reads through a table; [`view_cache`] spares a
/// thread that only for the entries that share none of its 8,192 places with another. `resource.rs` asks the
/// same for its own lookups. Of the list threads' samples `view_at` was 16.7 %, the lock's contended read 4.2 %
/// and the scan of tables for R9G9B9E5 views 2.7 % (issue 2707's profile of a standing run, six list threads).
/// On by default; `LEONIDA_LIST_LOCK_FAST=0` takes the locks as before; by turns under A/B (the table is
/// published either way, so a reader finds all of it whenever this comes on).
pub(crate) fn list_lock_fast() -> bool {
    #[cfg(test)]
    if let Some(on) = LIST_LOCK_FAST_TEST.get() {
        return on;
    }
    #[cfg(windows)]
    {
        crate::toggled!("LEONIDA_LIST_LOCK_FAST")
    }
    #[cfg(not(windows))]
    {
        static ON: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var_os("LEONIDA_LIST_LOCK_FAST").is_none_or(|v| v != "0"));
        *ON
    }
}

#[cfg(test)]
thread_local! {
    /// A test's own setting of [`list_lock_fast`] on its thread.
    pub(crate) static LIST_LOCK_FAST_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Slots in a page of [`Slots`].
const SLOT_PAGE: usize = 1 << 10;

/// The table entries [`PUBLISHED`] has slots for: the first so many of [`Views::list`]. An entry past them is
/// read under the lock.
const ENTRIES_PUBLISHED: usize = 1 << 20;

/// A table entry or a shape as a reader that takes no lock reads it: sixteen words, each only ever read and
/// written whole, so that a reader and a writer at once are no data race, and the first of them, the head, tells
/// a reader whether the words it read were one view.
///
/// The head holds the entry's generation in its low half (a shape has none), then what the other words hold
/// ([`Slot::HELD`]), [`Slot::MARKED`], [`Slot::R9`], and from [`Slot::TURN`] up a count of the views the slot was
/// given. The other words are the view's own, two of them to each ([`Slot::hold`]).
///
/// The writers (one at a time: they hold the [`VIEWS`] write lock) change those words only between two heads: one
/// that says the slot holds no view, then the one that names the new view, a turn on. A reader looks at the head,
/// reads the words it names and looks at the head again ([`Slot::view`]). The same head both times says that no
/// word changed between the looks: a word changes only after a head that holds nothing was stored, and no head
/// that names a view comes twice (the generations go round in 2^30 - 1 steps and the turns in 2^27, so the same
/// pair comes again after 2^27 * (2^30 - 1) views in the one slot, over 10^17). Every load is `Acquire` and every
/// store `Release`, the words' too: a reader that read a word of a later view has thereby seen the head stored
/// that emptied the slot for it, so its second look cannot find the old head (with `Relaxed` words the memory
/// model would let it).
///
/// 128 bytes on a 64-byte boundary: the head and a view of a resource object are one cache line, and a writer at
/// the next slot takes none of a reader's.
#[repr(align(64))]
struct Slot([AtomicU64; 16]);

impl Slot {
    /// Where the head says what the words hold: 0 nothing, else 1 to 6, the kinds of [`View`] in their order.
    const HELD: u32 = 32;
    /// In the head: the view has a description of its own (a view of a resource object), or is unordered access
    /// (a view of placed memory).
    const MARKED: u64 = 1 << 35;
    /// In the head: a shader view of a placed R9G9B9E5 texture ([`View::r9_placed`]).
    const R9: u64 = 1 << 36;
    /// In the head, from this bit up: one more for every view the slot was given.
    const TURN: u64 = 1 << 37;
    /// The reads of a slot that a writer may overtake before the answer is left to the lock.
    const READS: usize = 3;

    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; 16])
    }

    /// Stores `words` in the slot's words from `at` on, two to each.
    fn put(&self, at: usize, words: &[u32]) {
        debug_assert!(at >= 1 && at + words.len().div_ceil(2) <= self.0.len());
        for (to, pair) in self.0[at..].iter().zip(words.chunks(2)) {
            let high = pair.get(1).copied().map_or(0, u64::from);
            to.store(u64::from(pair[0]) | high << 32, Release);
        }
    }

    /// The `N` words [`Slot::put`] stored from `at` on.
    fn get<const N: usize>(&self, at: usize) -> [u32; N] {
        debug_assert!(at >= 1 && at + N.div_ceil(2) <= self.0.len());
        let mut words = [0; N];
        for (pair, from) in words.chunks_mut(2).zip(&self.0[at..]) {
            let both = from.load(Acquire);
            pair[0] = both as u32;
            if let Some(high) = pair.get_mut(1) {
                *high = (both >> 32) as u32;
            }
        }
        words
    }

    /// The slot holds no view from now on, at `generation`. The turn its head is at.
    fn clear(&self, generation: u32) -> u64 {
        let turn = self.0[0].load(Acquire) & !(Self::TURN - 1);
        self.0[0].store(turn | u64::from(generation), Release);
        turn
    }

    /// Gives the slot `view` at `generation`: the view's words under a head that holds nothing (whatever the
    /// slot held), then the head that names them.
    fn hold(&self, generation: u32, view: &View) {
        let turn = self.clear(generation);
        let (kind, marked): (u64, bool) = match view {
            View::Constant(address, size) => {
                self.0[1].store(*address, Release);
                self.0[2].store(u64::from(*size), Release);
                (1, false)
            }
            View::Shader(resource, desc) => {
                self.0[1].store(*resource as u64, Release);
                if let Some(desc) = desc {
                    self.put(2, desc);
                }
                (2, desc.is_some())
            }
            View::Unordered(resource, counter, desc) => {
                self.0[1].store(*resource as u64, Release);
                self.0[2].store(*counter as u64, Release);
                if let Some(desc) = desc {
                    self.put(3, desc);
                }
                (3, desc.is_some())
            }
            View::Sampler(desc) => {
                self.put(1, desc);
                (4, false)
            }
            View::ConsoleSampler(desc) => {
                self.put(1, desc);
                (5, false)
            }
            View::Placed(unordered, resource, desc) => {
                self.put(1, resource);
                self.put(8, desc);
                (6, *unordered)
            }
        };
        let mut head = turn.wrapping_add(Self::TURN) | kind << Self::HELD | u64::from(generation);
        if marked {
            head |= Self::MARKED;
        }
        if view.r9_placed() {
            head |= Self::R9;
        }
        self.0[0].store(head, Release);
    }

    /// The view the slot's words hold, as the head `head` names it; `None` if that names none.
    fn held(&self, head: u64) -> Option<View> {
        let marked = head & Self::MARKED != 0;
        Some(match head >> Self::HELD & 7 {
            1 => View::Constant(self.0[1].load(Acquire), self.0[2].load(Acquire) as u32),
            2 => View::Shader(self.0[1].load(Acquire) as usize, marked.then(|| self.get(2))),
            3 => View::Unordered(
                self.0[1].load(Acquire) as usize,
                self.0[2].load(Acquire) as usize,
                marked.then(|| self.get(3)),
            ),
            4 => View::Sampler(self.get(1)),
            5 => View::ConsoleSampler(self.get(1)),
            6 => View::Placed(marked, self.get(1), self.get(8)),
            _ => return None,
        })
    }

    /// The view the slot holds at `generation`; with `r9`, only a shader view of a placed R9G9B9E5 texture, which
    /// the head says before a word is read. `Some(None)`: it holds no such view at that generation (another
    /// generation's, or none: a freed entry names nothing until it is used again). `None`: the slot changed under
    /// each of [`Slot::READS`] reads, and the caller asks under the lock. `between` is called between reading the
    /// words and the second look at the head (for the tests: a writer there).
    fn view(&self, generation: u32, r9: bool, mut between: impl FnMut()) -> Option<Option<View>> {
        for _ in 0..Self::READS {
            let head = self.0[0].load(Acquire);
            if head as u32 != generation || (r9 && head & Self::R9 == 0) {
                return Some(None);
            }
            let Some(view) = self.held(head) else {
                return Some(None);
            };
            between();
            if self.0[0].load(Acquire) == head {
                return Some(Some(view));
            }
        }
        None
    }
}

/// [`Slot`]s by number, in pages of [`SLOT_PAGE`] that are made as their numbers come into use and kept for the
/// run: a slot never moves and is never freed, so a reader keeps it without a lock.
struct Slots<const PAGES: usize>([AtomicPtr<Slot>; PAGES]);

impl<const PAGES: usize> Slots<PAGES> {
    const fn new() -> Self {
        Self([const { AtomicPtr::<Slot>::new(std::ptr::null_mut()) }; PAGES])
    }

    /// Slot `at`, if its page was made.
    fn get(&self, at: usize) -> Option<&Slot> {
        let page = self.0.get(at / SLOT_PAGE)?.load(Acquire);
        if page.is_null() {
            return None;
        }
        // SAFETY: a page that was stored is `SLOT_PAGE` slots, never freed or moved.
        Some(unsafe { &*page.add(at % SLOT_PAGE) })
    }

    /// Slot `at`, its page made if it was not there; `None` past the last page.
    fn make(&self, at: usize) -> Option<&Slot> {
        let place = self.0.get(at / SLOT_PAGE)?;
        let mut page = place.load(Acquire);
        if page.is_null() {
            let made = Box::into_raw((0..SLOT_PAGE).map(|_| Slot::new()).collect::<Box<[Slot]>>());
            page = match place.compare_exchange(page, made.cast(), AcqRel, Acquire) {
                Ok(_) => made.cast(),
                // Another thread's page came first (not in the run: the writers hold a lock). That one it is.
                Err(first) => {
                    // SAFETY: from `Box::into_raw` just above, and stored nowhere.
                    drop(unsafe { Box::from_raw(made) });
                    first
                }
            };
        }
        // SAFETY: as in `get`.
        Some(unsafe { &*page.add(at % SLOT_PAGE) })
    }
}

/// What of a table of views a reader finds without its lock, kept by the table's writers: `S` pages of the shapes
/// of placed views by their number, each as the view it gives at address 0 and written once; `E` pages of the
/// table's entries by their index, each with its generation; and whether a shader view of a placed R9G9B9E5
/// texture was ever among either. Whole cache lines of its own: what every lookup reads here (where the first
/// pages are, that flag) is written a few times in a run, and shares no line with a neighbor written more often.
#[repr(align(64))]
struct Published<const S: usize, const E: usize> {
    shapes: Slots<S>,
    entries: Slots<E>,
    r9: AtomicBool,
}

/// [`VIEWS`] as published ([`ViewsWrite`]): every shape it can number, and its first [`ENTRIES_PUBLISHED`] entries.
static PUBLISHED: Published<{ SHAPES / SLOT_PAGE }, { ENTRIES_PUBLISHED / SLOT_PAGE }> = Published::new();

impl<const S: usize, const E: usize> Published<S, E> {
    const fn new() -> Self {
        Self { shapes: Slots::new(), entries: Slots::new(), r9: AtomicBool::new(false) }
    }

    /// If `view` is a shader view of a placed R9G9B9E5 texture: there is one from now on. Said before the view
    /// itself is published, so that whoever has its record words finds it said.
    fn r9_made(&self, view: &View) {
        if view.r9_placed() && !self.r9.load(Acquire) {
            self.r9.store(true, Release);
        }
    }

    /// Whether a shader view of a placed R9G9B9E5 texture was ever made.
    #[cfg(any(windows, test))]
    fn any_r9(&self) -> bool {
        self.r9.load(Acquire)
    }

    /// Shape `number` is `shape`, for good.
    fn shape_made(&self, number: u32, shape: &Shape) {
        let view = placed_whole(shape, 0);
        self.r9_made(&view);
        // (Once: a shape never changes once it has a number.)
        if let Some(slot) = self.shapes.make(number as usize)
            && slot.0[0].load(Acquire) == 0
        {
            slot.hold(0, &view);
        }
    }

    /// Entry `i` holds `view` at `generation` from now on.
    fn entry_made(&self, i: u32, generation: u32, view: &View) {
        self.r9_made(view);
        if let Some(slot) = self.entries.make(i as usize) {
            slot.hold(generation, view);
        }
    }

    /// Entry `i` is free, at `generation`: the record words of the view it held name nothing from now on.
    fn entry_freed(&self, i: u32, generation: u32) {
        if let Some(slot) = self.entries.get(i as usize) {
            slot.clear(generation);
        }
    }

    /// The view of placed memory the record words name ([`placed_words`]), from its shape; with `r9`, only a
    /// shader view of an R9G9B9E5 texture, which the head says before a word is read. (One look at the head: a
    /// shape's slot does not change once written.)
    fn placed(&self, i: u32, generation: u32, r9: bool) -> Option<View> {
        let payload = payload(i, generation);
        let slot = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let head = slot.0[0].load(Acquire);
        if r9 && head & Slot::R9 == 0 {
            return None;
        }
        let View::Placed(unordered, resource, mut desc) = slot.held(head)? else {
            return None;
        };
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        Some(View::Placed(unordered, resource, desc))
    }

    /// Entry `i`'s view if `generation` is still its own, as [`Slot::view`] answers; `None` also for an entry
    /// past the published ones: the caller asks under the lock.
    fn entry(&self, i: u32, generation: u32, r9: bool) -> Option<Option<View>> {
        if i as usize >= E * SLOT_PAGE {
            return None;
        }
        match self.entries.get(i as usize) {
            Some(slot) => slot.view(generation, r9, || ()),
            // No entry of that page was made yet.
            None => Some(None),
        }
    }
}

/// Entry `i`'s view if `generation` is still its own, under the lock.
fn entry_locked(i: u32, generation: u32) -> Option<View> {
    let views = views_read();
    let (view, current) = views.list.get(i as usize)?;
    (*current == generation).then(|| view.clone())
}

/// Entry `i`'s view if `generation` is still its own (with `r9`, only a shader view of a placed R9G9B9E5
/// texture), from `published` ([`PUBLISHED`], or a test's smaller one), and under the lock where that leaves it.
fn entry_at<const S: usize, const E: usize>(
    published: &Published<S, E>,
    i: u32,
    generation: u32,
    r9: bool,
) -> Option<View> {
    published
        .entry(i, generation, r9)
        .unwrap_or_else(|| entry_locked(i, generation).filter(|view| !r9 || view.r9_placed()))
}

/// Whether [`view_at`] answers from what this thread read before: table entries from [`VIEW_CACHED`] while their
/// generation in [`VIEW_GENERATIONS`] is still the one read, and the shapes of placed views from [`SHAPES_SEEN`].
/// Every slot a draw reads through a table in place, and every view of placed memory, took the [`VIEWS`] read lock:
/// two changes of one count that all the list threads change, `view_at` 2.2 % of their samples on its own (profile
/// `listdrs`, 2026-11-29). From ReZOnGithub/VIctory-lap (GPL-3.0-or-later): the cache of table entries checked by
/// generation and the shapes per thread (242d0c6). Off unless `LEONIDA_VIEW_CACHE=1`; by turns under A/B.
/// (Asked only with [`list_lock_fast`] off: with it on, nothing here is read.)
fn view_cache() -> bool {
    #[cfg(windows)]
    {
        crate::asked!("LEONIDA_VIEW_CACHE")
    }
    #[cfg(not(windows))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("LEONIDA_VIEW_CACHE"))
    }
}

/// Table entries whose generation [`VIEW_GENERATIONS`] mirrors.
const VIEW_GENERATIONS_HELD: usize = 1 << 20;

/// The generation of each of the first [`VIEW_GENERATIONS_HELD`] table entries ([`Views::list`]), read without the
/// lock by [`view_cached`]. Fixed in size, so it never moves while read. Stored under the write lock wherever an
/// entry's generation is set ([`ViewsWrite`]): when an entry is made or reused, and when [`forget`] gives one a
/// new generation. Kept whether the cache is on or not, so that [`view_cache`] can change by turns. 0: no entry.
static VIEW_GENERATIONS: std::sync::LazyLock<Box<[std::sync::atomic::AtomicU32]>> =
    std::sync::LazyLock::new(|| (0..VIEW_GENERATIONS_HELD).map(|_| std::sync::atomic::AtomicU32::new(0)).collect());

/// Entry `i` has `generation` now (with the [`VIEWS`] write lock held).
fn view_generation_set(i: u32, generation: u32) {
    if let Some(at) = VIEW_GENERATIONS.get(i as usize) {
        at.store(generation, std::sync::atomic::Ordering::Release);
    }
}

/// Entries of the per-thread cache of table entries (direct-mapped by entry).
const VIEW_CACHE_SLOTS: usize = 8192;

thread_local! {
    /// Table entries [`view_at`] read on this thread: (entry, generation, view). Right while the entry's generation
    /// in [`VIEW_GENERATIONS`] is still the one kept: an entry's view changes only when it is used again, after
    /// [`forget`] gave it a new generation.
    static VIEW_CACHED: std::cell::RefCell<Vec<Option<(u32, u32, View)>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The shapes of placed views this thread read ([`Views::shapes`]), by their number: a shape never changes or
    /// goes once it has a number.
    static SHAPES_SEEN: std::cell::RefCell<Vec<Option<Shape>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// This thread's answers from the cache and reads under the lock, not yet in [`VIEW_CACHE_COUNTS`].
    static VIEW_CACHE_LOCAL: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// The views [`view_at`] answered from this thread's cache, and those it read under the lock with the cache on,
/// since the start (added 1,024 at a time).
pub(crate) static VIEW_CACHE_COUNTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn view_cache_counted(hit: bool) {
    VIEW_CACHE_LOCAL.with(|local| {
        let (mut hits, mut misses) = local.get();
        if hit {
            hits += 1;
        } else {
            misses += 1;
        }
        if hits + misses >= 1024 {
            use std::sync::atomic::Ordering::Relaxed;
            VIEW_CACHE_COUNTS[0].fetch_add(u64::from(hits), Relaxed);
            VIEW_CACHE_COUNTS[1].fetch_add(u64::from(misses), Relaxed);
            (hits, misses) = (0, 0);
        }
        local.set((hits, misses));
    });
}

/// The view this thread read for entry `i` at `generation`, if it kept it and `generation` is still the entry's.
fn view_cached(i: u32, generation: u32) -> Option<View> {
    let current = VIEW_GENERATIONS
        .get(i as usize)
        .is_some_and(|g| g.load(std::sync::atomic::Ordering::Acquire) == generation);
    if !current {
        return None;
    }
    VIEW_CACHED.with_borrow(|c| match c.get(i as usize % VIEW_CACHE_SLOTS) {
        Some(Some((at, g, view))) if *at == i && *g == generation => Some(view.clone()),
        _ => None,
    })
}

/// This thread read entry `i` at `generation` as `view` under the lock just now.
fn view_remember(i: u32, generation: u32, view: &View) {
    if i as usize >= VIEW_GENERATIONS_HELD {
        return;
    }
    VIEW_CACHED.with_borrow_mut(|c| {
        if c.is_empty() {
            c.resize(VIEW_CACHE_SLOTS, None);
        }
        c[i as usize % VIEW_CACHE_SLOTS] = Some((i, generation, view.clone()));
    });
}

/// The view of placed memory the record words name ([`placed_words`]), its shape from this thread's
/// [`SHAPES_SEEN`] once read.
fn placed_at(i: u32, generation: u32) -> Option<View> {
    let payload = payload(i, generation);
    let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
    let number = (payload >> PLACED_ADDRESS_BITS) as usize;
    let seen = SHAPES_SEEN.with_borrow(|s| s.get(number).copied().flatten());
    let shape = match seen {
        Some(shape) => shape,
        None => {
            let shape = *views_read().shapes.get(number)?;
            SHAPES_SEEN.with_borrow_mut(|s| {
                if s.len() <= number {
                    s.resize(number + 1, None);
                }
                s[number] = Some(shape);
            });
            shape
        }
    };
    Some(placed_whole(&shape, address))
}

/// Which of six kinds [`kept`] counts a view under: [`KIND_CONSTANT`],
/// [`KIND_SHADER`], [`KIND_UNORDERED`], [`KIND_SAMPLER`],
/// [`KIND_CONSOLE_SAMPLER`], [`KIND_PLACED`]. Plain indices, not an enum, so
/// the breakdown can be a plain array.
///
/// Gated the same as [`kept`]/[`views_kept`], their only callers (besides
/// the tests that check them directly): with `diagnostics` off, nothing
/// else in the file would use these, which `-D warnings` turns into a hard
/// error, not just a warning, in configurations that enable it.
#[cfg(all(windows, feature = "diagnostics"))]
const KIND_CONSTANT: usize = 0;
#[cfg(all(windows, feature = "diagnostics"))]
const KIND_SHADER: usize = 1;
#[cfg(all(windows, feature = "diagnostics"))]
const KIND_UNORDERED: usize = 2;
#[cfg(all(windows, feature = "diagnostics"))]
const KIND_SAMPLER: usize = 3;
#[cfg(all(windows, feature = "diagnostics"))]
const KIND_CONSOLE_SAMPLER: usize = 4;
#[cfg(all(windows, feature = "diagnostics"))]
const KIND_PLACED: usize = 5;

#[cfg(all(windows, feature = "diagnostics"))]
fn kind_index(view: &View) -> usize {
    match view {
        View::Constant(..) => KIND_CONSTANT,
        View::Shader(..) => KIND_SHADER,
        View::Unordered(..) => KIND_UNORDERED,
        View::Sampler(..) => KIND_SAMPLER,
        View::ConsoleSampler(..) => KIND_CONSOLE_SAMPLER,
        View::Placed(..) => KIND_PLACED,
    }
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `LEONIDA_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
///
/// The second element is the same table, by [`kind_index`]: for each of the
/// six `View` kinds, how many of its entries are occupied (named in
/// [`Views::index`] right now) versus sitting on [`Views::free`] (a freed
/// slot keeps its *last* occupant's kind — [`Views::entry`] only overwrites
/// `list[i].0` when the slot is reused — so a freed entry is counted by
/// what it last held, never by a "current" kind it no longer has), and that
/// kind's flat share of bytes: one `list` slot each, nothing more. That
/// share deliberately does **not** include: any spare `Vec` capacity beyond
/// `list.len()`, or `index`/`shapes`/`shape_index`'s own tree overhead —
/// none of those three are attributable to one kind, since the index does
/// not record which kind a key belongs to; **the first element's byte
/// estimate above folds those three in, undivided, on top of the same flat
/// per-entry share this breakdown also counts.** `by_resource`'s own
/// memory is not in either number — the first element's formula never
/// accounted for it either, so this breakdown is not omitting something
/// the original estimate had; neither number has ever included it.
/// Nothing the GPU/driver itself holds is in either number. **The six
/// kinds' third column does not sum to the first element's byte estimate
/// above, and is not meant to** — it answers "how many slots, of which
/// kind, and their flat share," not "where did every byte go." This
/// identifies which kinds hold entries; it says nothing about which
/// specific entries are still meaningful to the title, only how many there
/// are and whether the table itself still considers them occupied.
///
/// One pass over `Views::list`, plus one over the normally much smaller
/// `Views::free` (no separate scan, no temporary allocation sized by
/// `list.len()`, no second lock acquisition) — the same order of work the
/// first element alone already did. [`crate::copystat::log_memory`] calls
/// this once and logs both parts; nothing on the write path
/// ([`Views::entry`], [`forget`], [`words_for`]) is touched. `log_memory`
/// itself runs no more than once every 5 seconds
/// (`Host`'s `self.logged.elapsed() >= Duration::from_secs(5)` gate in
/// `host.rs`) — not "every sixth line," which is a different, unrelated
/// cadence belonging to [`log_memory_map`](crate::copystat) alone.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> ([u64; 8], [[u64; 3]; 6]) {
    kept(&views_read())
}

/// The counting itself, taking `views` directly rather than through
/// [`views_read`]: a pure function of one snapshot, so a test can check its
/// arithmetic against a `Views` value it builds and owns, with no shared
/// state and nothing to race against (see `kind_breakdown_is_exact_for_a_\
/// known_table` below). [`views_kept`] is the only real caller.
#[cfg(all(windows, feature = "diagnostics"))]
fn kept(views: &Views) -> ([u64; 8], [[u64; 3]; 6]) {
    use std::sync::atomic::Ordering::Relaxed;
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    // Pass 1, over `list`: every kind's total (occupied and free alike).
    let mut by_kind = [[0u64; 3]; 6];
    for (view, _) in &views.list {
        let k = kind_index(view);
        by_kind[k][0] += 1;
        by_kind[k][2] += each;
    }
    // Pass 2, over the normally much smaller `free`: move each freed
    // index's count from "occupied" to "free" within its own kind.
    for &i in &views.free {
        let k = kind_index(&views.list[i as usize].0);
        by_kind[k][0] -= 1;
        by_kind[k][1] += 1;
    }
    let constants = by_kind[KIND_CONSTANT][0] + by_kind[KIND_CONSTANT][1];
    let placed = by_kind[KIND_PLACED][0] + by_kind[KIND_PLACED][1];
    let summary = [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ];
    (summary, by_kind)
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// Whether this is a shader view of a placed R9G9B9E5 texture: of placed
    /// memory that is no buffer (dimension 1), in format 67. A draw's table
    /// is looked through for these (`host::table_r9g9b9e5_views`).
    fn r9_placed(&self) -> bool {
        matches!(self, View::Placed(false, resource, _) if resource[0] != 1 && resource[8] == 67)
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    views_write().forget(resource);
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own. A table
/// entry and the shape of a view of placed memory are read as published,
/// without a lock ([`list_lock_fast`]; an entry [`PUBLISHED`] leaves to the
/// lock, under it); with that off, under the lock or from this thread's
/// cache as before ([`view_cache`]).
fn view_at(i: u32, generation: u32) -> Option<View> {
    if list_lock_fast() {
        match generation >> KIND_SHIFT {
            0 => return entry_at(&PUBLISHED, i, generation, false),
            PLACED => return PUBLISHED.placed(i, generation, false),
            _ => {}
        }
    }
    let cache = view_cache();
    match generation >> KIND_SHIFT {
        0 => {
            if cache && let Some(view) = view_cached(i, generation) {
                view_cache_counted(true);
                return Some(view);
            }
            let found = {
                let views = views_read();
                let (view, current) = views.list.get(i as usize)?;
                (*current == generation).then(|| view.clone())
            };
            if cache {
                view_cache_counted(false);
                if let Some(view) = &found {
                    view_remember(i, generation, view);
                }
            }
            found
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED if cache => placed_at(i, generation),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

/// Whether a shader view of a placed R9G9B9E5 texture was ever made, as a shape or as a table entry. While none
/// was, no record names one, and a table need not be looked through for them (`host::table_r9g9b9e5_views`).
/// Not taken back: a view of placed memory has nothing that releases it.
#[cfg(windows)]
fn any_r9_views() -> bool {
    PUBLISHED.any_r9()
}

/// The view the record words `i` and `generation` name, if it is a shader view of a placed R9G9B9E5 texture
/// ([`View::r9_placed`]). Read as [`view_at`] reads with [`list_lock_fast`] on, whatever the switch says (what it
/// reads is published either way): the slot's head says whether the view is one before a word of it is read.
#[cfg(windows)]
fn r9_view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => entry_at(&PUBLISHED, i, generation, true),
        PLACED => PUBLISHED.placed(i, generation, true),
        _ => None,
    }
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
///
/// With no description it writes a null view (`Constant(0, 0)`, which a draw's table makes a
/// null view), as D3D12's `CreateConstantBufferView` does; before, the slot was left as it was
/// and a draw read stale constants through the view written there earlier. (makmatvey's fix,
/// Marvisak/VIctory#2449, by way of trustno1-coder/VIctory-NVIDIA 8d2d77c4 and
/// voidopcode/vilocity 12cf6fb; GPL-3.0.)
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    let view = match words(desc) {
        Some([lo, hi, size, _]) => View::Constant(u64::from(lo) | u64::from(hi) << 32, size),
        None => View::Constant(0, 0),
    };
    record(handle, view);
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = if placed_normal() { normal_placed(false, resource, desc) } else { (resource, desc) };
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let (resource, desc) = if placed_normal() { normal_placed(true, resource, desc) } else { (resource, desc) };
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Whether a placed view is kept without the bytes of its descriptions that no view reads
/// ([`normal_placed`]). On by default; `LEONIDA_PLACED_NORMAL=0` keeps them as the title gave
/// them, as before.
fn placed_normal() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_PLACED_NORMAL").is_none_or(|v| v != "0"))
}

/// A placed view's two descriptions with the words no view reads set to zero: the padding of
/// the resource description (word 1, before the 64-bit alignment, and word 13, after the
/// flags), the padding of a shader resource view's description (word 3: the union that
/// follows starts on 8 bytes), and the union's words past the member of the view's dimension
/// (`D3D12_BUFFER_SRV`, `D3D12_TEX2D_SRV` and the like say how many words each uses; an
/// unknown dimension keeps them all). Words 10 and on (the address and the console's own
/// fields) are kept.
///
/// The title leaves those words as its stack held them, so the same view was a shape of its
/// own nearly every time it was written ([`Shape`], which the [`Views`] were meant to hold as
/// many of as the title has kinds of textures and buffers), and a record of its own, which
/// the host takes for another view and makes its slot again. Measured in the fork this is
/// from, not here: of a million shapes word 3 held 131,392 values and word 9 36,413 (its run
/// vt-shapes); the 4,194,304 shapes the records can name were full after 20 minutes on the
/// water, every placed view written after that was a table entry that nothing lets go (5.6
/// million, 3.3 GB), and the frame time doubled (its run leak1).
///
/// From trustno1-coder/VIctory-NVIDIA 64d4931 (trustno1-coder, GPL-3.0), which has it from
/// its pull request 58 (regiumlepidi: 4eead67, 144aca0, 8bff6c2). Not taken: its fold of a
/// buffer view's first element into the address (`VICTORY_PLACED_FOLD`, off there: clothing
/// changed to other variants for single frames with it), and its cap on the table entries of
/// views without a resource (`VICTORY_OWNERLESS_VIEWS`).
fn normal_placed(unordered: bool, mut resource: [u32; 14], mut desc: [u32; 16]) -> ([u32; 14], [u32; 16]) {
    resource[1] = 0;
    resource[13] = 0;
    // Where the union starts, and the words of it the dimension's member uses.
    let (start, used) = if unordered {
        // D3D12_UAV_DIMENSION: buffer, 1D, 1D array, 2D, 2D array, 2D MS, 2D MS array, 3D.
        let used = match desc[1] {
            1 => 7,
            2 => 1,
            3 => 3,
            4 => 2,
            5 => 4,
            6 => 1,
            7 => 2,
            8 => 3,
            _ => 8,
        };
        (2, used)
    } else {
        desc[3] = 0;
        // D3D12_SRV_DIMENSION: buffer, 1D, 1D array, 2D, 2D array, 2D MS, 2D MS array, 3D,
        // cube, cube array, acceleration structure.
        let used = match desc[1] {
            1 => 5,
            2 => 3,
            3 => 5,
            4 => 4,
            5 => 6,
            6 => 1,
            7 => 2,
            8 => 3,
            9 => 3,
            10 => 5,
            11 => 2,
            _ => 6,
        };
        (4, used)
    };
    desc[(start + used).min(10)..10].fill(0);
    (resource, desc)
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        #[cfg(windows)]
        unsafe {
            crate::titlewrite::put(dst as *mut u8, src as *const u8, len as usize)
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    // Once per heap: a placed heap whose start is not a multiple of its record
    // size has records across the watch pages' boundaries.
    if placed && placement.address % u64::from(increment(desc.kind).unwrap_or(1).max(1)) != 0 {
        tracing::info!(
            kind = desc.kind,
            count = desc.count,
            start = format_args!("{:#x}", placement.address),
            step = increment(desc.kind).unwrap_or(0),
            rest_mod_32 = placement.address % 32,
            rest_mod_16 = placement.address % 16,
            "placed descriptor heap not aligned on its record size"
        );
    }
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    // Renderer port #2: the title's own stores tell this heap's slots.
    #[cfg(windows)]
    if placed && visible && desc.kind == VIEWS_KIND {
        crate::port_descriptors::adopt(start, desc.count);
    }
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    /// A table made afresh for a draw holds the descriptors its shader
    /// moves halves through (`HostShader::half_views`), also past the range
    /// starts its used-resource entries give: with one entry for a range
    /// from dword 0 and a 16-bit float buffer view at dword 8, the table
    /// takes two dynamic slots, so the next allocation does not land on the
    /// view's. (The case avt0m4t48 found in review on #927.)
    #[cfg(windows)]
    #[test]
    fn a_fresh_table_holds_the_half_views_past_its_range_starts() {
        use leonida_shader::{ResourceType, RootType, UsedResource};
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let list = device.new_list().expect("a host list");
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 2,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        let title = heap(h);
        let host_heap = title.host().expect("a host view heap");
        let (first, second) = (title.handle(0).unwrap(), title.handle(1).unwrap());
        // An R16G16B16A16_FLOAT buffer view of memory in the second slot.
        let memory = [0u64; 64];
        let address = memory.as_ptr() as u64;
        let resource = [1, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut words = [0u32; 16];
        words[..10].copy_from_slice(&[10, 1, 5768, 0, 0, 0, 64, 0, 0, 0]);
        words[10] = address as u32;
        words[11] = (address >> 32) as u32;
        create_placed_srv(std::ptr::null(), &resource, &words, second);
        assert!(view(second).as_ref().and_then(host::half_view).is_some());
        let mut state = crate::draw::State::default();
        state.set_heaps(&[h]);
        state.set_table(true, 1, first);
        let range = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 8,
            dwords: 4,
            user_data: 4,
            slot: 1,
        };
        let made = state.tables(&list, &crate::draw::TablePlan::new(&[range], &[]), &[(1, 8)], true);
        let [(1, offset)] = made[..] else {
            panic!("one fresh table for root parameter 1, not {:?}", &made[..]);
        };
        assert_ne!(offset, u32::MAX, "the table found no dynamic slots");
        let next = host_heap.dynamic(1).expect("a dynamic slot");
        host_heap.release(next, 1);
        drop(state);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        assert_eq!(
            next,
            offset / 32 + 2,
            "the next allocation took the table's second slot"
        );
    }

    /// The list of ours ahead of a frame (`crate::draw::passes_ahead`) is
    /// recorded for the view heap a draw had set while the title has it, and
    /// a heap the title lets go of is no longer looked at.
    #[cfg(windows)]
    #[test]
    fn the_list_ahead_of_a_frame_is_for_a_heap_the_title_still_has() {
        let Some(device) = crate::host::host() else {
            return; // no host GPU
        };
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 4,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, none, &mut h), S_OK);
        assert!(heap(h).host().is_some(), "a host view heap");
        let list = device.new_list().expect("a host list");
        let (recorded, theirs) = crate::draw::test_record_passes_ahead(Some((h as usize, 4)), &list);
        assert!(recorded, "the passes over a live heap are recorded");
        assert_eq!(theirs, h as usize);
        // The title's last reference: the heap is taken out before it is freed.
        assert_eq!(slot::<extern "system" fn(This) -> u32>(h, 0x10)(h), 0);
        let (recorded, theirs) = crate::draw::test_record_passes_ahead(None, &list);
        assert!(!recorded && theirs == 0, "a heap let go of is not looked at");
        // One that was never the title's (or whose address is nobody's now).
        let (recorded, _) = crate::draw::test_record_passes_ahead(Some((0x1000, 4)), &list);
        assert!(!recorded);
        let _ = crate::draw::test_record_passes_ahead(Some((0, 0)), &list);
        list.close();
    }

    /// A misaligned heap (start 16 below a page boundary, 32-byte records),
    /// a record across the boundary written in two pieces of 16 bytes, the
    /// second alone on the other page: the record is one part, whole. The old
    /// split cut the written range at the page, and the record whose first
    /// byte lay on the unwritten page was skipped (`div_ceil`), so this
    /// expectation fails on it by reasoning: it gave one part from the page
    /// start with no first record.
    #[cfg(windows)]
    #[test]
    fn record_across_a_watch_page_is_one_whole_part() {
        let page = crate::watch::PAGE;
        for step in [16usize, 32] {
            let start = page - 16;
            // Second piece only: 16 bytes from the page boundary.
            let parts = sync_record_parts(vec![(page, page + 16)], start, step as u64, 4);
            if step == 32 {
                assert_eq!(parts, vec![(start, start + 32, false)]);
            } else {
                // 16-byte records: the piece is record 1, within the page.
                assert_eq!(parts, vec![(page, page + 16, false)]);
            }
        }
        // Both pieces, written ranges overlapping: still the one record once.
        let parts = sync_record_parts(vec![(page - 16, page), (page, page + 16), (page + 4, page + 8)], page - 16, 32, 4);
        assert_eq!(parts, vec![(page - 16, page + 16, false)]);
        // A write of the first byte of the second page only.
        assert_eq!(sync_record_parts(vec![(page, page + 1)], page - 8, 32, 4), vec![(page - 8, page + 24, false)]);
    }

    /// The read loop's view of the parts of a misaligned heap: each part's
    /// first record starts it and the records counted lie whole inside it,
    /// for a record across the page boundary written by its second piece only.
    #[cfg(windows)]
    #[test]
    fn read_loop_takes_whole_records_of_each_part() {
        let page = crate::watch::PAGE;
        let (start, step, count) = (page - 16, 32u64, 4u32);
        let parts = sync_record_parts(vec![(page, page + 16), (page + 40, page + 41)], start, step, count);
        assert_eq!(parts, vec![(start, start + 32, false), (page + 16, page + 48, false)]);
        let found: Vec<_> = parts.iter().map(|&(a, b, _)| part_records(a, b, start, step, count)).collect();
        assert_eq!(found, vec![Some((0, 1)), Some((1, 1))]);
        // A part not starting on a record, or past the mirrored slots, is none.
        assert_eq!(part_records(start + 8, start + 40, start, step, count), None);
        assert_eq!(part_records(start + 4 * 32, start + 5 * 32, start, step, count), None);
    }

    /// A plan's parts, fed to the read loop's `part_records`: each starts on a
    /// record and holds whole ones, and on a heap 16 bytes into a page with
    /// 32-byte records, the record across a page's start (its second half alone
    /// on the page) is a part of its own, read whole. `plan_parts` makes the
    /// parts the read loop takes; this checks the two agree on where records
    /// begin.
    #[cfg(windows)]
    #[test]
    fn each_planned_part_starts_on_a_record_and_reads_the_straddler_whole() {
        let page = crate::watch::PAGE;
        let (step, count) = (32u64, 4096u32);
        let start = page - 16;
        let end = start + count as usize * step as usize;
        // The two pages the heap crosses, looked at whole by the fallback: the
        // record across the first one's start has its second half on it.
        let parts = crate::port_descriptors::plan_parts(
            start as u64,
            end as u64,
            step,
            count,
            &[],
            &[page, page + crate::watch::PAGE],
            crate::watch::PAGE,
        );
        let mut slots = Vec::new();
        for &(from, to, _) in &parts {
            let (first, n) = part_records(from, to, start, step, count)
                .unwrap_or_else(|| panic!("a part does not start on a record: {from:#x}..{to:#x}"));
            assert_eq!(start + (first * step) as usize, from, "a part's first record is not where it starts");
            assert_eq!((to - from) as u64, n * step, "a part holds a record in part: {from:#x}..{to:#x}");
            slots.push((first, n));
        }
        assert_eq!(slots, [(0, 1), (1, 2047), (2048, 1), (2049, 2047)], "{parts:?}");
        // Each record across a page's end (the heap's 16-byte offset puts one
        // there) is a part of its own, both halves.
        for at in [page - 16, page + crate::watch::PAGE - 16] {
            assert!(
                parts.contains(&(at, at + step as usize, true)),
                "the record at {at:#x} is not one whole part: {parts:?}"
            );
        }
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            let hold = TEST_SYNC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            drop(hold);
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// A constant buffer view made with no description is a null view over the slot, as in
    /// D3D12: the view there before is not read again (VIctory-NVIDIA 8d2d77c4).
    #[test]
    fn a_null_constant_view_replaces_the_view_there_before() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let at = slots.as_ptr() as u64;
        create_cbv(null, &[0x1000, 1, 256, 0], at);
        assert_eq!(view(at), Some(View::Constant(0x1_0000_1000, 256)));
        create_cbv(null, std::ptr::null(), at);
        assert_eq!(view(at), Some(View::Constant(0, 0)));
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        // (As a placed view is kept: without its padding, `normal_placed`.)
        let kept = |unordered: bool, desc: [u32; 16]| {
            let (r, d) = if placed_normal() { normal_placed(unordered, resource, desc) } else { (resource, desc) };
            View::Placed(unordered, r, d)
        };
        let View::Placed(_, kept_resource, _) = kept(false, desc) else { unreachable!() };
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == kept_resource,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == kept_resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(kept(false, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(kept(true, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(kept(false, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A placed view's resource description is keyed without its two padding words (1, after
    /// the dimension and before the 64-bit alignment; 13, after the flags: the 56 bytes of
    /// `D3D12_RESOURCE_DESC`) and with every field: descriptions that differ in the padding
    /// alone are one key, descriptions that differ in a field are two (`normal_placed`). The
    /// key of naixue2233/Yuk1-nvdia-gta6 67a30b2 (GPL-3.0; MystifiedSky/VIctory-NVIDIA-Improved
    /// 4eead67, pull request 58), the same words this tree already left out.
    #[test]
    fn placed_keys_leave_out_the_padding_and_keep_every_field() {
        let view = [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0, 0x7775_0000, 0xd, 0, 0, 0, 0];
        let texture = |pad: [u32; 2]| -> [u32; 14] { [3, pad[0], 0, 0, 8, 0, 8, 0x1_0001, 28, 1, 0, 0, 0, pad[1]] };
        for unordered in [false, true] {
            let key = |resource| normal_placed(unordered, resource, view);
            let plain = key(texture([0, 0]));
            assert_eq!(key(texture([0xaaaa_aaaa, 0xbbbb_bbbb])), plain, "the padding is no field");
            assert_eq!(key(texture([0x1234_5678, 0])), plain);
            assert_eq!(key(texture([0, 0x1234_5678])), plain);
            // dimension, alignment, width, height, depth and levels, format, samples, layout, flags
            for word in [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] {
                let mut other = texture([0, 0]);
                other[word] ^= 0x10;
                assert_ne!(key(other), plain, "word {word} is a field");
            }
        }
    }

    /// Placed views that differ only in words no view reads (the resource description's
    /// padding, a shader resource view's padding word, the union's words past the member of
    /// the view's dimension) are one shape and one record; a word the view's kind uses still
    /// tells them apart (`normal_placed`). After the tests of trustno1-coder/VIctory-NVIDIA
    /// 64d4931 and its pull request 58 (GPL-3.0).
    #[test]
    fn placed_views_that_differ_in_padding_alone_are_one_record() {
        if !inline() || !placed_normal() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // SAFETY: the handle is a slot of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        // A raw buffer view of 17 dwords (format 0x27, the raw flag) of a buffer 0x1_0000
        // bytes wide, at one of seven first elements; padding as a stack might leave it.
        let buffer = |junk: u32| -> [u32; 14] { [1, junk, 0, 0, 0x1_0000, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, junk ^ 0x5a5a] };
        let view_of = |junk: u32, first: u32| -> [u32; 16] {
            let mut d = [0u32; 16];
            d[..10].copy_from_slice(&[0x27, 1, 0x1688, junk, first, 0, 17, 0, 1, junk.rotate_left(7)]);
            (d[10], d[11], d[12]) = (0x7771_0000, 0xd, 0x16);
            d
        };
        let kept: [u32; 14] = [1, 0, 0, 0, 0x1_0000, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        let mut seen = Vec::new();
        for n in 0..500u32 {
            let junk = n.wrapping_mul(0x9e37_79b9) | 1;
            create_placed_srv(null, &buffer(junk), &view_of(junk.wrapping_mul(0x85eb_ca6b), n % 7), at);
            let Some(View::Placed(false, r, d)) = view(at) else { panic!("a placed view") };
            assert_eq!((r, d[3], d[4], d[6], d[8], d[9]), (kept, 0, n % 7, 17, 1, 0));
            assert_eq!((d[10], d[11], d[12]), (0x7771_0000, 0xd, 0x16), "the address and the console's words stay");
            seen.push(words(at));
        }
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 7, "one record for each first element, whatever the padding");
        // An unordered buffer view uses seven words of its union (2 to 8): word 9 goes; word
        // 3 is the high half of its first element and stays.
        let mut unordered = [0u32; 16];
        unordered[..10].copy_from_slice(&[0, 1, 16, 5, 64, 16, 0, 0, 0, 0xdead_beef]);
        (unordered[10], unordered[11]) = (0x7772_0000, 0xd);
        create_placed_uav(null, &buffer(3), &unordered, at);
        unordered[9] = 0;
        assert_eq!(view(at), Some(View::Placed(true, kept, unordered)));
        // A 2D texture's shader resource view uses four (4 to 7): words 3, 8 and 9 go.
        let texture = |junk: u32| -> [u32; 14] { [3, junk, 0, 0, 8, 0, 8, 0x1_0001, 28, 1, 0, 0, 0, junk] };
        let mut sampled = [28, 4, 0x1688, 0x77, 0, 1, 0, 0, 0x55, 0x66, 0x7773_0000, 0xd, 0, 0, 0, 0];
        create_placed_srv(null, &texture(9), &sampled, at);
        (sampled[3], sampled[8], sampled[9]) = (0, 0, 0);
        assert_eq!(view(at), Some(View::Placed(false, texture(0), sampled)));
        // A dimension not known here keeps every word of the union.
        let mut odd = [28, 99, 0x1688, 0x77, 1, 2, 3, 4, 5, 6, 0x7774_0000, 0xd, 0, 0, 0, 0];
        create_placed_srv(null, &texture(9), &odd, at);
        odd[3] = 0;
        assert_eq!(view(at), Some(View::Placed(false, texture(0), odd)));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// A view a thread kept for a table entry answers only while the entry's generation is the one it kept: once
    /// the resource is released, and when the entry is used again for another view, the old view is never the
    /// answer (`LEONIDA_VIEW_CACHE`). Placed views' shapes are kept per thread and stay right.
    #[test]
    fn kept_views_go_stale_with_their_entry() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let old = 0x7778_0000usize;
        create_srv(null, old as This, std::ptr::null(), a);
        let [_, i, generation] = record_at(a).expect("a record");
        let view = view_at(i, generation).expect("a view");
        view_remember(i, generation, &view);
        assert_eq!(view_cached(i, generation), Some(View::Shader(old, None)));
        forget(old);
        assert_eq!(view_cached(i, generation), None, "stale once released");
        assert_eq!(view_at(i, generation), None);
        let new = 0x7779_0000usize;
        create_srv(null, new as This, std::ptr::null(), b);
        let [_, j, newer] = record_at(b).expect("a record");
        // (The tests share the table: another may have taken the freed entry first.)
        if j == i {
            assert_ne!(newer, generation, "a used entry has a new generation");
        }
        assert_eq!(view_cached(i, generation), None, "the old words find nothing");
        assert_eq!(view_cached(j, newer), None, "not read on this thread yet");
        view_remember(j, newer, &view_at(j, newer).expect("a view"));
        assert_eq!(view_cached(j, newer), Some(View::Shader(new, None)));
        forget(new);
        assert_eq!(view_cached(j, newer), None);
        if inline() {
            // A placed view, twice from this thread's shapes: the same as under the lock, at either address.
            let texture: [u32; 14] = [3, 0, 0, 0, 8, 0, 8, 0x1_0001, 28, 1, 0, 0, 0, 0];
            for address in [0x7775_0000u32, 0x7776_0000] {
                let sampled = [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0, address, 0xd, 0, 0, 0, 0];
                create_placed_srv(null, &texture, &sampled, a);
                let [_, i, generation] = record_at(a).expect("a record");
                let locked = views_read().placed_of(i, generation);
                assert!(locked.is_some());
                assert_eq!(placed_at(i, generation), locked);
                assert_eq!(placed_at(i, generation), locked, "from the shape this thread kept");
            }
        }
    }

    /// A table of a test's own, with nothing in it.
    fn no_views() -> Views {
        Views {
            list: Vec::new(),
            index: Default::default(),
            by_resource: Default::default(),
            free: Vec::new(),
            shapes: Vec::new(),
            shape_index: Default::default(),
        }
    }

    /// A shader view of a placed 2D texture in `format` (67: R9G9B9E5) at `address`.
    fn placed_view(format: u32, address: u64) -> View {
        let texture = [3, 0, 0, 0, 8, 0, 8, 0x1_0001, format, 1, 0, 0, 0, 0];
        let desc = [format, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0, address as u32, (address >> 32) as u32, 0, 0, 0, 0];
        View::Placed(false, texture, desc)
    }

    /// The record words that name `view`, a view of placed memory, by its shape in the real table (whatever
    /// `LEONIDA_VIEW_INLINE` says).
    fn shape_words(view: &View) -> [u32; 2] {
        let View::Placed(unordered, resource, desc) = view else { unreachable!() };
        let (shape, address) = shape_of(*unordered, resource, desc);
        placed_words(views_write().shape(shape).expect("room for a shape"), address)
    }

    /// A view with `n` in every word, of a kind that changes with every other `n`: words of two of them are the
    /// view of no `n`.
    fn patterned(n: u32) -> View {
        fn words<const N: usize>(n: u32) -> [u32; N] {
            std::array::from_fn(|k| n.wrapping_mul(0x9e37_79b9) ^ (k as u32) << 24)
        }
        let [a, b, c] = words(n);
        let wide = |low: u32, high: u32| u64::from(high) << 32 | u64::from(low);
        match n / 2 % 8 {
            0 => View::Constant(wide(a, b), c),
            1 => View::Shader(wide(a, b) as usize, None),
            2 => View::Shader(wide(a, b) as usize, Some(words(n))),
            3 => View::Unordered(wide(a, b) as usize, wide(b, c) as usize, None),
            4 => View::Unordered(wide(a, b) as usize, wide(b, c) as usize, Some(words(n))),
            5 => View::Sampler(words(n)),
            6 => View::ConsoleSampler(words(n)),
            _ => View::Placed(n.is_multiple_of(4), words(n), words(n)),
        }
    }

    /// Says so when it goes, also when its thread panics: the threads that wait to be told then end, and the
    /// test fails where a check failed instead of waiting for them.
    struct Ended<'a>(&'a AtomicBool);

    impl Drop for Ended<'_> {
        fn drop(&mut self) {
            self.0.store(true, Release);
        }
    }

    /// A slot gives back each kind of view as it was given it, whatever it held before (a small view leaves the
    /// words of a larger one behind it), and only at the generation it was given it for.
    #[test]
    fn a_slot_holds_every_kind_of_view_whole() {
        let held = Slot::new();
        assert_eq!(held.view(0, false, || ()), Some(None), "nothing yet");
        let views = [
            View::Placed(true, [u32::MAX; 14], [u32::MAX; 16]),
            View::Constant(u64::MAX, u32::MAX),
            View::Shader(usize::MAX, Some([u32::MAX; 10])),
            View::Shader(1, None),
            View::Unordered(usize::MAX, usize::MAX - 1, Some(std::array::from_fn(|k| k as u32))),
            View::Unordered(2, 3, None),
            View::ConsoleSampler(std::array::from_fn(|k| !(k as u32))),
            View::Sampler(std::array::from_fn(|k| 0x8000_0000 | k as u32)),
            View::Placed(false, std::array::from_fn(|k| k as u32), std::array::from_fn(|k| 100 + k as u32)),
            View::Constant(0, 0),
        ];
        for (generation, view) in (1..).zip(views.into_iter().chain((0..64).map(patterned))) {
            held.hold(generation, &view);
            assert_eq!(held.view(generation, false, || ()), Some(Some(view)), "generation {generation}");
            assert_eq!(held.view(generation - 1, false, || ()), Some(None), "the generation before");
            assert_eq!(held.view(generation + 1, false, || ()), Some(None), "the generation after");
        }
    }

    /// The record words of a freed entry name nothing: not at the generation it had, and not at its new one
    /// until it is used again, whatever words lie in the slot meanwhile; then the new words name the new view,
    /// and the old ones still nothing.
    #[test]
    fn a_freed_slot_names_nothing_until_it_is_used_again() {
        let held = Slot::new();
        let (old, new) = (View::Shader(0x7b30_0000, Some([7; 10])), View::Placed(false, [8; 14], [9; 16]));
        held.hold(5, &old);
        held.clear(6);
        assert_eq!(held.view(5, false, || ()), Some(None), "stale once freed");
        assert_eq!(held.view(6, false, || ()), Some(None), "free");
        // As a writer leaves it between its two heads: words of the next view, under a head that holds nothing.
        held.put(1, &[8; 14]);
        assert_eq!(held.view(5, false, || ()), Some(None));
        assert_eq!(held.view(6, false, || ()), Some(None), "words without their head");
        held.hold(6, &new);
        assert_eq!(held.view(5, false, || ()), Some(None), "the old words find nothing");
        assert_eq!(held.view(6, false, || ()), Some(Some(new)));
    }

    /// A writer that frees an entry and uses it again between a reader's two looks at the head: what the reader
    /// read is not its answer (its words could be of both views), and its second read ends at the head. The
    /// same with the generation come round to what it was, as after 2^30 - 1 uses, and a view of the same kind:
    /// only the turn tells the two heads apart, and the answer is the new view.
    #[test]
    fn a_read_that_a_reuse_overtakes_is_read_again() {
        let held = Slot::new();
        let (old, new) = (patterned(14), patterned(15));
        held.hold(3, &old);
        let mut looks = 0;
        let found = held.view(3, false, || {
            if looks == 0 {
                held.clear(4);
                held.hold(4, &new);
            }
            looks += 1;
        });
        assert_eq!((found, looks), (Some(None), 1), "freed: the second read ends at the head");
        assert_eq!(held.view(4, false, || ()), Some(Some(new)));

        let (old, new) = (patterned(30), patterned(31));
        held.clear(9);
        held.hold(9, &old);
        let before = held.0[0].load(Acquire);
        let mut looks = 0;
        let found = held.view(9, false, || {
            if looks == 0 {
                held.clear(9);
                held.hold(9, &new);
            }
            looks += 1;
        });
        assert_eq!(held.0[0].load(Acquire).wrapping_sub(before), Slot::TURN, "a turn on, and nothing else");
        assert_eq!((found, looks), (Some(Some(new)), 2));
    }

    /// A slot that changes under every read is left to the lock after [`Slot::READS`] of them.
    #[test]
    fn a_slot_that_changes_under_every_read_is_left_to_the_lock() {
        let held = Slot::new();
        held.hold(9, &patterned(0));
        let mut looks = 0;
        let found = held.view(9, false, || {
            looks += 1;
            held.clear(9);
            held.hold(9, &patterned(looks));
        });
        assert_eq!((found, looks as usize), (None, Slot::READS));
        assert_eq!(held.view(9, false, || ()), Some(Some(patterned(looks))), "whole, once it is left alone");
    }

    /// Threads that ask for a slot of one page at once get the one page; past the last page there is no slot.
    #[test]
    fn a_page_of_slots_is_made_once() {
        const AT: usize = SLOT_PAGE + 5;
        let slots = Slots::<2>::new();
        assert!(slots.get(AT).is_none(), "no page before a slot of it is asked for");
        let made = [const { std::sync::atomic::AtomicUsize::new(0) }; 6];
        let gate = std::sync::Barrier::new(made.len());
        std::thread::scope(|scope| {
            let (slots, gate) = (&slots, &gate);
            for made in &made {
                scope.spawn(move || {
                    gate.wait();
                    made.store(std::ptr::from_ref(slots.make(AT).expect("in the second page")) as usize, Release);
                });
            }
        });
        let there = std::ptr::from_ref(slots.get(AT).expect("made")) as usize;
        assert!(made.iter().all(|made| made.load(Acquire) == there), "more pages than one");
        assert!(slots.get(5).is_none(), "the first page was not asked for");
        assert!(slots.make(2 * SLOT_PAGE).is_none() && slots.get(2 * SLOT_PAGE).is_none(), "past the last page");
    }

    /// [`Published::any_r9`] says no until a shader view of a placed R9G9B9E5 texture is made, as a shape or as a
    /// table entry (one past the published entries too: it has no slot, and is said all the same). Unordered
    /// access to such a texture and a buffer in that format are none.
    #[test]
    fn a_placed_r9_view_is_said_from_the_first_one_on() {
        let shape = |view: &View| {
            let View::Placed(unordered, resource, desc) = view else { unreachable!() };
            shape_of(*unordered, resource, desc).0
        };
        let r9 = placed_view(67, 0x2_0000);
        let View::Placed(_, texture, desc) = r9.clone() else { unreachable!() };
        let mut buffer = texture;
        buffer[0] = 1;
        let others = [placed_view(28, 0x2_0000), View::Placed(true, texture, desc), View::Placed(false, buffer, desc)];
        let published = Published::<1, 1>::new();
        assert!(!published.any_r9());
        for (number, view) in (0..).zip(&others) {
            published.shape_made(number, &shape(view));
            published.entry_made(number, 1, view);
        }
        published.entry_made(3, 1, &View::Shader(0x7b40_0000, None));
        assert!(!published.any_r9(), "none of these is one");
        published.shape_made(3, &shape(&r9));
        assert!(published.any_r9(), "a shape of one");

        let published = Published::<1, 1>::new();
        published.entry_made(3, 1, &r9);
        assert!(published.any_r9(), "a table entry");

        let published = Published::<1, 1>::new();
        published.entry_made(SLOT_PAGE as u32, 1, &r9);
        assert!(published.any_r9(), "an entry past the published ones");
        assert_eq!(published.entry(SLOT_PAGE as u32, 1, true), None, "which the lock answers for");
    }

    /// The record words of a released resource's view stay stale when a view of placed memory, which nothing
    /// releases, is the next in their entry; the reader of R9G9B9E5 views finds that view by its own words alone.
    #[test]
    fn old_words_stay_stale_when_a_placed_view_takes_their_entry() {
        let published = Published::<1, 1>::new();
        let owned = View::Shader(0x7b50_0000, Some([3; 10]));
        let (r9, plain) = (placed_view(67, 0x3_0000), placed_view(28, 0x3_0000));
        assert_eq!(published.entry(40, 1, false), Some(None), "no page yet");
        published.entry_made(40, 1, &owned);
        assert_eq!(published.entry(40, 1, false), Some(Some(owned)));
        assert_eq!(published.entry(40, 1, true), Some(None), "no placed view");
        assert_eq!(published.entry(41, 1, false), Some(None), "no entry there yet");
        published.entry_freed(40, 2);
        for only_r9 in [false, true] {
            assert_eq!(published.entry(40, 1, only_r9), Some(None), "stale once freed");
            assert_eq!(published.entry(40, 2, only_r9), Some(None), "free");
        }
        published.entry_made(40, 2, &r9);
        published.entry_made(41, 1, &plain);
        for only_r9 in [false, true] {
            assert_eq!(published.entry(40, 1, only_r9), Some(None), "the old words");
            assert_eq!(published.entry(40, 2, only_r9), Some(Some(r9.clone())));
            assert_eq!(published.entry(40, 3, only_r9), Some(None), "a generation it never had");
        }
        assert_eq!(published.entry(41, 1, false), Some(Some(plain)));
        assert_eq!(published.entry(41, 1, true), Some(None), "no R9G9B9E5 texture");
    }

    /// A published shape names the view the table names under its lock, at any address; the reader of R9G9B9E5
    /// views only by the shape of one. A number no shape has names nothing.
    #[test]
    fn published_shapes_name_the_views_the_table_names() {
        let mut views = no_views();
        let published = Published::<1, 1>::new();
        let View::Placed(_, texture, desc) = placed_view(67, 0) else { unreachable!() };
        let cases = [
            (placed_view(28, 0xd_4940_0000), false),
            (placed_view(67, 0xff_ffff_ffff), true),
            (placed_view(67, 0), true),
            (View::Placed(true, texture, desc), false),
        ];
        for (view, is_r9) in &cases {
            let View::Placed(unordered, resource, desc) = view else { unreachable!() };
            let (shape, address) = shape_of(*unordered, resource, desc);
            let number = views.shape(shape, |number, made| published.shape_made(number, made));
            let [i, generation] = placed_words(number.expect("room for a shape"), address);
            assert_eq!(views.placed_of(i, generation).as_ref(), Some(view), "the table's own answer");
            assert_eq!(published.placed(i, generation, false).as_ref(), Some(view));
            assert_eq!(published.placed(i, generation, true).as_ref(), is_r9.then_some(view));
        }
        assert_eq!(views.shapes.len(), 3, "one shape for the two addresses");
        let [i, generation] = placed_words(3, 0x1000);
        assert_eq!(views.placed_of(i, generation), None);
        assert_eq!(published.placed(i, generation, false), None, "a shape not made yet");
        let [i, generation] = placed_words(SLOT_PAGE as u32, 0x1000);
        assert_eq!(published.placed(i, generation, false), None, "a page not made yet");
    }

    /// A table tells what it makes and frees, once each, with the generation its readers must ask at: an entry
    /// freed through either resource of its view, and used again for a view of placed memory, which no resource
    /// owns and no release frees. (A table of a test's own tells only whom the test names.)
    #[test]
    fn a_table_tells_what_it_makes_and_frees() {
        let mut views = no_views();
        let published = Published::<1, 1>::new();
        let told = std::cell::Cell::new((0, 0));
        let entry = |views: &mut Views, view: View| {
            views.entry(view, |i, generation, made| {
                told.set((told.get().0 + 1, told.get().1));
                published.entry_made(i, generation, made);
            })
        };
        let forget = |views: &mut Views, resource: usize| {
            views.forget(resource, |i, generation| {
                told.set((told.get().0, told.get().1 + 1));
                published.entry_freed(i, generation);
            });
        };
        let (resource, counter) = (0x7b60_0000, 0x7b60_0100);
        let owned = View::Unordered(resource, counter, None);
        assert_eq!(entry(&mut views, owned.clone()), [0, 1]);
        assert_eq!(entry(&mut views, owned.clone()), [0, 1], "the same view again");
        assert_eq!(told.get(), (1, 0), "made once");
        assert_eq!(published.entry(0, 1, false), Some(Some(owned.clone())));
        forget(&mut views, counter);
        assert_eq!(told.get(), (1, 1));
        assert_eq!(published.entry(0, 1, false), Some(None), "stale");
        let placed = placed_view(67, 0x100_0000_0000);
        assert_eq!(entry(&mut views, placed.clone()), [0, 2], "the freed entry, at the generation `forget` gave it");
        // The first view's other resource still notes the entry, another view's by now.
        forget(&mut views, resource);
        assert_eq!(told.get(), (2, 1), "the placed view is not freed");
        assert_eq!(published.entry(0, 1, true), Some(None), "the old words");
        assert_eq!(published.entry(0, 2, true), Some(Some(placed)));
        assert_eq!(entry(&mut views, owned), [1, 1], "a new entry");
        assert_eq!(told.get(), (3, 1));
    }

    /// An entry past the published ones is read under the lock, by the reader of R9G9B9E5 views too. (Published
    /// here with one page, in place of [`PUBLISHED`]'s 2^20 entries.)
    #[test]
    fn entries_past_the_published_ones_are_read_under_the_lock() {
        // Resources no other test names.
        const BASE: usize = 0x7b70_0000_0000;
        let small = Published::<1, 1>::new();
        // Views until one's entry is past the page (other tests free entries and use them meanwhile).
        let mut made = 0;
        let (i, generation, view) = loop {
            assert!(made < 1 << 16, "no entry past the first page");
            let view = View::Shader(BASE + made, None);
            made += 1;
            let [i, generation] = views_write().entry(view.clone());
            if i as usize >= SLOT_PAGE {
                break (i, generation, view);
            }
        };
        assert_eq!(small.entry(i, generation, false), None, "not for it to say");
        assert_eq!(entry_at(&small, i, generation, false), Some(view.clone()));
        assert_eq!(entry_at(&small, i, generation, true), None, "no placed view");
        assert_eq!(entry_at(&PUBLISHED, i, generation, false), Some(view));
        // A placed R9G9B9E5 view in such an entry (nothing frees one: the first that comes past the page).
        let (j, placed_generation, r9) = (0..64u64)
            .find_map(|n| {
                let r9 = placed_view(67, 0x7b71_0000 + n * 0x1_0000);
                let [j, generation] = views_write().entry(r9.clone());
                (j as usize >= SLOT_PAGE).then_some((j, generation, r9))
            })
            .expect("an entry past the first page");
        assert_eq!(entry_at(&small, j, placed_generation, true), Some(r9));
        assert_eq!(entry_at(&small, j, placed_generation ^ 1, true), None, "another generation");
        for released in BASE..BASE + made {
            forget(released);
        }
        assert_eq!(entry_at(&small, i, generation, false), None, "released");
        assert_eq!(entry_at(&PUBLISHED, i, generation, false), None);
    }

    /// Either way the switch is, record words name the same view: of every kind as a table entry, a constant
    /// buffer view and a view of placed memory held whole; and nothing once the view's resource is released.
    #[test]
    fn both_sides_of_the_switch_name_the_same_views() {
        let resource = 0x7b20_0000_0000usize;
        let views = [
            View::Constant(0x1234_5678_9abc, 0x300),
            View::Shader(resource, None),
            View::Shader(resource, Some(std::array::from_fn(|k| 0x7b21_0000 + k as u32))),
            View::Unordered(resource + 1, 0, None),
            View::Unordered(resource + 2, resource + 3, Some([0x7b22_0000; 10])),
            View::Sampler(std::array::from_fn(|k| 0x7b23_0000 + k as u32)),
            View::ConsoleSampler(std::array::from_fn(|k| 0x7b24_0000 + k as u32)),
            placed_view(28, 0x7b25_0000),
            placed_view(67, 0x7b25_0000),
        ];
        let mut named: Vec<([u32; 2], View)> =
            views.iter().map(|view| (views_write().entry(view.clone()), view.clone())).collect();
        named.push((constant_words(0x1234_5678_9abc, 0x300).expect("fits"), views[0].clone()));
        named.push((shape_words(&views[8]), views[8].clone()));
        let both = |[i, generation]: [u32; 2]| {
            let [fast, locked] = [true, false].map(|fast| {
                LIST_LOCK_FAST_TEST.set(Some(fast));
                view_at(i, generation)
            });
            LIST_LOCK_FAST_TEST.set(None);
            assert_eq!(fast, locked, "{i} {generation:#x}");
            fast
        };
        for (words, view) in &named {
            assert_eq!(both(*words).as_ref(), Some(view));
        }
        for released in resource..resource + 4 {
            forget(released);
        }
        for (words, view) in &named {
            let kept = view.resources() == [0, 0];
            assert_eq!(both(*words).as_ref(), kept.then_some(view), "{view:?}");
        }
    }

    /// With the table held alone a reader still reads a table entry and a view of placed memory, from what is
    /// published: it waits for no lock.
    #[test]
    fn views_are_read_while_the_table_is_held_alone() {
        let resource = 0x7ba0_0000_0000usize;
        let owned = View::Shader(resource, Some([0x7ba0; 10]));
        let placed = placed_view(67, 0x7ba1_0000);
        let [i, generation] = views_write().entry(owned.clone());
        let [j, kind] = shape_words(&placed);
        let (answer, answered) = std::sync::mpsc::channel();
        let alone = views_write();
        let found = std::thread::scope(|scope| {
            scope.spawn(move || {
                LIST_LOCK_FAST_TEST.set(Some(true));
                #[cfg(windows)]
                let r9 = r9_view_at(j, kind);
                #[cfg(not(windows))]
                let r9 = view_at(j, kind);
                let _ = answer.send([view_at(i, generation), view_at(j, kind), r9]);
            });
            let found = answered.recv_timeout(std::time::Duration::from_secs(20));
            // (Let go before the scope ends: a reader that waits for the lock after all can then end, and the
            // test fail below.)
            drop(alone);
            found
        });
        forget(resource);
        let found = found.expect("the reader waited for the table's lock");
        assert_eq!(found, [Some(owned), Some(placed.clone()), Some(placed)]);
    }

    /// Six readers of one entry that a writer frees and uses again without a pause, for a view of another kind
    /// or another view of the same: at a generation's own words a reader finds that generation's view whole, or
    /// nothing once the writer has begun to free it; at the words of the generation before, nothing.
    #[test]
    fn six_readers_of_an_entry_freed_and_reused_read_whole_views() {
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        const READERS: usize = 6;
        const ROUNDS: u32 = 50_000;
        const READS: u64 = 5_000;
        const ENTRY: u32 = 77;
        let published = Published::<1, 1>::new();
        // The generation whose view the entry holds (`patterned` of it), and the last the writer began to free.
        let (current, freeing) = (AtomicU32::new(1), AtomicU32::new(0));
        let reads = [const { AtomicU64::new(0) }; READERS];
        let done = AtomicBool::new(false);
        published.entry_made(ENTRY, 1, &patterned(1));
        std::thread::scope(|scope| {
            let (published, current, freeing, done) = (&published, &current, &freeing, &done);
            let _ended = Ended(done);
            let readers: Vec<_> = reads
                .iter()
                .map(|reads| {
                    scope.spawn(move || {
                        while !done.load(Acquire) {
                            let generation = current.load(Acquire);
                            match published.entry(ENTRY, generation, false) {
                                Some(Some(view)) => assert_eq!(view, patterned(generation), "generation {generation}"),
                                // Freed meanwhile: then the writer had begun to.
                                Some(None) => assert!(freeing.load(Acquire) >= generation, "{generation} not freed"),
                                None => panic!("a generation is given once: no read is overtaken twice"),
                            }
                            assert_eq!(published.entry(ENTRY, generation - 1, false), Some(None), "freed before");
                            reads.fetch_add(1, Relaxed);
                        }
                    })
                })
                .collect();
            let mut generation = 1;
            while readers.iter().all(|reader| !reader.is_finished())
                && (generation < ROUNDS || reads.iter().any(|r| r.load(Relaxed) < READS))
            {
                assert!(generation < GENERATIONS - 1, "the readers did not run");
                freeing.store(generation, Release);
                generation += 1;
                published.entry_freed(ENTRY, generation);
                published.entry_made(ENTRY, generation, &patterned(generation));
                // (As long as a read takes, so that a reader finds the view there as often as freed.)
                assert_eq!(published.entry(ENTRY, generation, false), Some(Some(patterned(generation))));
                current.store(generation, Release);
            }
        });
    }

    /// The same with the entry at one generation throughout, as when the generations have gone round: only the
    /// turn in the head tells a view from the next. A reader finds nothing (between the writer's two heads), or
    /// a whole view that is no older than the last it read, or leaves it to the lock.
    #[test]
    fn six_readers_of_an_entry_rewritten_at_one_generation_read_whole_views() {
        use std::sync::atomic::Ordering::Relaxed;
        const READERS: usize = 6;
        const ROUNDS: u32 = 50_000;
        const READS: u64 = 2_000;
        const ENTRY: u32 = 78;
        // Round `n`'s view: `n` in every word.
        let view_of = |n: u32| View::Placed(false, [n; 14], [n; 16]);
        let published = Published::<1, 1>::new();
        let whole = [const { AtomicU64::new(0) }; READERS];
        let done = AtomicBool::new(false);
        published.entry_made(ENTRY, 1, &view_of(0));
        std::thread::scope(|scope| {
            let (published, done) = (&published, &done);
            let _ended = Ended(done);
            let readers: Vec<_> = whole
                .iter()
                .map(|whole| {
                    scope.spawn(move || {
                        let mut last = 0;
                        while !done.load(Acquire) {
                            match published.entry(ENTRY, 1, false) {
                                Some(Some(View::Placed(false, resource, desc))) => {
                                    let n = resource[0];
                                    let one = resource.iter().chain(&desc).all(|&word| word == n);
                                    assert!(one, "words of two views: {resource:x?} {desc:x?}");
                                    assert!(n >= last, "round {n} after round {last}");
                                    last = n;
                                    whole.fetch_add(1, Relaxed);
                                }
                                Some(Some(view)) => panic!("no view the writer gave: {view:?}"),
                                // Between the writer's two heads, or overtaken at every read.
                                Some(None) | None => {}
                            }
                        }
                    })
                })
                .collect();
            let mut n = 0;
            while readers.iter().all(|reader| !reader.is_finished())
                && (n < ROUNDS || whole.iter().any(|w| w.load(Relaxed) < READS))
            {
                assert!(n < u32::MAX, "the readers did not run");
                n += 1;
                published.entry_freed(ENTRY, 1);
                published.entry_made(ENTRY, 1, &view_of(n));
                // (As long as two reads take, so that a reader finds the view whole as often as not.)
                for _ in 0..2 {
                    assert_eq!(published.entry(ENTRY, 1, false), Some(Some(view_of(n))));
                }
            }
        });
    }

    /// Six readers of the views of resources that a writer makes and releases one after another, mostly in the
    /// one entry, each reader with the switch by turns: a view's record words name that view, or nothing once
    /// its release has begun, and never the view made in its entry after it; the words of the view before name
    /// nothing. The same of what is published, read directly.
    #[test]
    fn six_readers_of_views_released_under_them_never_read_another_view() {
        use std::sync::atomic::Ordering::Relaxed;
        const READERS: usize = 6;
        const ROUNDS: u64 = 3_000;
        const READS: u64 = 1_000;
        // Resources no other test names: round `n`'s, and after it the counter of its view.
        const BASE: usize = 0x7b90_0000_0000;
        let view_of = |n: u64| {
            let resource = BASE + 2 * n as usize;
            let desc = Some(std::array::from_fn(|k| (n as u32).wrapping_mul(0x9e37_79b9) ^ k as u32));
            if n.is_multiple_of(3) {
                View::Unordered(resource, resource + 1, desc)
            } else {
                View::Shader(resource, desc)
            }
        };
        // The round under way, the record words of its view and those of the round before's: read and written
        // whole (under this lock of the test's own; the table's is not held across a lookup).
        let mut words = words_for(view_of(0));
        let shared = std::sync::Mutex::new((0u64, words, [0u32; 2]));
        // The rounds below this were released, or are being.
        let released = AtomicU64::new(0);
        let reads = [const { AtomicU64::new(0) }; READERS];
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let (shared, released, done) = (&shared, &released, &done);
            let _ended = Ended(done);
            let readers: Vec<_> = reads
                .iter()
                .map(|reads| {
                    scope.spawn(move || {
                        let mut fast = false;
                        while !done.load(Acquire) {
                            let (n, [i, generation], before) = *shared.lock().unwrap();
                            // By turns, as under A/B.
                            fast = !fast;
                            LIST_LOCK_FAST_TEST.set(Some(fast));
                            match view_at(i, generation) {
                                Some(view) => assert_eq!(view, view_of(n), "round {n}"),
                                None => assert!(released.load(Acquire) > n, "round {n} was not released"),
                            }
                            match PUBLISHED.entry(i, generation, false).expect("freed once: overtaken once at most") {
                                Some(view) => assert_eq!(view, view_of(n), "round {n}, as published"),
                                None => assert!(released.load(Acquire) > n, "round {n} was not released"),
                            }
                            if n > 0 {
                                assert_eq!(view_at(before[0], before[1]), None, "round {} was released", n - 1);
                                assert_eq!(PUBLISHED.entry(before[0], before[1], false), Some(None));
                            }
                            reads.fetch_add(1, Relaxed);
                        }
                    })
                })
                .collect();
            let mut n = 0;
            loop {
                // (As long as some reads take, so that a reader finds the view there as often as released.)
                for _ in 0..4 {
                    assert_eq!(view_at(words[0], words[1]), Some(view_of(n)));
                }
                released.store(n + 1, Release);
                forget(BASE + 2 * n as usize);
                forget(BASE + 2 * n as usize + 1);
                assert_eq!(view_at(words[0], words[1]), None, "stale at once");
                let enough = n + 1 >= ROUNDS && reads.iter().all(|r| r.load(Relaxed) >= READS);
                if enough || readers.iter().any(|reader| reader.is_finished()) {
                    break;
                }
                assert!(n < 1 << 28, "the readers did not run");
                n += 1;
                let before = words;
                words = words_for(view_of(n));
                *shared.lock().unwrap() = (n, words, before);
            }
        });
    }

    /// [`r9_view_at`] finds a shader view of a placed R9G9B9E5 texture by either kind of record words, and no
    /// other view; not by the words of a released resource's view either, whose entry such a view has taken.
    /// With one made, [`any_r9_views`] says so.
    #[cfg(windows)]
    #[test]
    fn placed_r9_views_are_found_by_their_record_words() {
        let (r9, plain) = (placed_view(67, 0x7b80_0000), placed_view(28, 0x7b80_0000));
        let owner = 0x7b81_0000_0000usize;
        let owned = words_for(View::Shader(owner, None));
        forget(owner);
        // (With the table to itself, the entry made next is the one just freed.)
        let entry = views_write().entry(r9.clone());
        // (Each on its own: the table is held alone until the statement that took it ends.)
        let plain_entry = views_write().entry(plain.clone());
        let cases = [
            (entry, Some(&r9)),
            (shape_words(&r9), Some(&r9)),
            (plain_entry, None),
            (shape_words(&plain), None),
            (owned, None),
            (constant_words(0x7b82_0000, 256).expect("fits"), None),
        ];
        assert!(any_r9_views());
        for ([i, generation], view) in cases {
            assert_eq!(r9_view_at(i, generation).as_ref(), view, "{i} {generation:#x}");
        }
        assert_eq!(r9_view_at(entry[0], entry[1] ^ 1), None, "another generation of its entry");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    // --- Memory-validation pass (MEMORY_VALIDATION.md): the two tests below
    // check [`kept`]'s per-kind counting arithmetic -- the contribution's
    // own scope, per a later review round that narrowed it to exactly this.
    // Both build and own a local `Views` value; neither touches the real,
    // shared `VIEWS` static, a raw pointer, or any unsafe code, so neither
    // can race another test or any hot-path call, and both need
    // `feature = "diagnostics"` to exist at all (the same gate `kept`
    // itself has). Earlier revisions of this pass also carried tests that
    // validated specific `MEMORY_DEEP_RESEARCH.md` §1.5 hypotheses
    // (`Sampler`/`ConsoleSampler`/overflow-`Constant` entries being
    // unreachable by `forget`; distinct descriptions of one live resource
    // accumulating) and a timing benchmark -- removed from this
    // contribution after a review found real soundness issues in them (an
    // undefined-behavior `transmute` of a partially-initialized struct,
    // writes through pointers derived from `as_ptr()` rather than
    // `as_mut_ptr()`, and a race on `Views::free`'s exact membership
    // between dropping one lock and taking another, under this file's
    // real parallel test execution). Those findings were already reached
    // and recorded honestly in `MEMORY_VALIDATION.md` before their tests
    // existed; removing the tests does not retract the findings, only the
    // since-judged-unnecessary extra surface of carrying them as committed,
    // unsafe-code-adjacent tests for a contribution scoped to the
    // breakdown's own counters. See `MEMORY_VALIDATION.md`'s "Update,
    // round 3" for the full reasoning.

    /// [`kept`]'s per-kind arithmetic, checked against a `Views` value this
    /// test builds and owns — no shared state, nothing to race against.
    /// Three `Shader` entries (one on the free list), one `Sampler`, two
    /// `Placed`, and one freed slot whose last occupant was a `Constant`
    /// (freed slots keep their last view's word until reused, so they are
    /// still classified by it — see [`kept`]'s doc comment).
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn kind_breakdown_is_exact_for_a_known_table() {
        let list = vec![
            (View::Shader(1, None), 1),
            (View::Shader(2, None), 1),
            (View::Shader(3, None), 1), // index 2: on the free list below
            (View::Sampler([0; 13]), 1),
            (View::Placed(false, [0; 14], [0; 16]), 1),
            (View::Placed(true, [1; 14], [1; 16]), 1),
            (View::Constant(0x1000, 256), 2), // index 6: on the free list below
        ];
        let free = vec![6, 2];
        let views = Views {
            list,
            index: Default::default(),
            by_resource: Default::default(),
            free,
            shapes: Vec::new(),
            shape_index: Default::default(),
        };
        let (summary, by_kind) = kept(&views);
        let each = size_of::<(View, u32)>() as u64;
        assert_eq!(by_kind[KIND_CONSTANT], [0, 1, each], "Constant: none occupied, one freed");
        assert_eq!(by_kind[KIND_SHADER], [2, 1, 3 * each], "Shader: two occupied, one freed");
        assert_eq!(by_kind[KIND_UNORDERED], [0, 0, 0], "Unordered: none at all");
        assert_eq!(by_kind[KIND_SAMPLER], [1, 0, each], "Sampler: one occupied, none freed");
        assert_eq!(by_kind[KIND_CONSOLE_SAMPLER], [0, 0, 0], "ConsoleSampler: none at all");
        assert_eq!(by_kind[KIND_PLACED], [2, 0, 2 * each], "Placed: two occupied, none freed");
        // The breakdown must account for every entry exactly once: this is
        // the property that would catch a kind miscounted or double-counted
        // if this test's per-kind numbers above were ever wrong together.
        let (total_occupied, total_free): (u64, u64) =
            by_kind.iter().fold((0, 0), |(o, f), k| (o + k[0], f + k[1]));
        assert_eq!(total_occupied + total_free, views.list.len() as u64);
        assert_eq!(total_free, views.free.len() as u64);
        // Cross-checked against the existing summary's own Constant/Placed
        // totals (occupied + free, same definition `kept` always used).
        assert_eq!(summary[0], views.list.len() as u64);
        assert_eq!(summary[1], views.free.len() as u64);
        assert_eq!(summary[3], by_kind[KIND_CONSTANT][0] + by_kind[KIND_CONSTANT][1], "constants");
        assert_eq!(summary[4], by_kind[KIND_PLACED][0] + by_kind[KIND_PLACED][1], "placed");
    }

    /// A second, isolated fixture (its own `Views`, no shared state),
    /// requested after an independent review of the first one noted it
    /// left `index` empty despite having "occupied" entries, and checked
    /// `Unordered`/`ConsoleSampler` only at zero. This one gives every one
    /// of the six kinds a real occupied entry (not just a zero case), then
    /// exercises the exact property the now-removed "a kind's entry count
    /// never shrinks" assertion got wrong: reusing a freed index for a
    /// *different* kind — exactly what [`Views::entry`]'s `free.pop()`
    /// path does, overwriting `list[i].0` in place — moves one unit from
    /// the old kind's total to the new kind's, with nothing actually
    /// removed from the table as a whole.
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn kind_breakdown_covers_all_six_kinds_and_cross_kind_recycling() {
        let each = size_of::<(View, u32)>() as u64;
        // One occupied entry of every kind; nothing free yet.
        let before = Views {
            list: vec![
                (View::Shader(0x9_1000, None), 1),        // index 0: recycled below
                (View::Unordered(0x9_2000, 0, None), 1),  // index 1
                (View::Sampler([7; 13]), 1),               // index 2
                (View::ConsoleSampler([8; 27]), 1),         // index 3
                (View::Placed(false, [0; 14], [0; 16]), 1), // index 4: freed below
                (View::Constant(0x9_3000, 256), 1),         // index 5
            ],
            index: Default::default(),
            by_resource: Default::default(),
            free: Vec::new(),
            shapes: Vec::new(),
            shape_index: Default::default(),
        };
        let (_, before_kind) = kept(&before);
        for (k, name) in [
            (KIND_CONSTANT, "Constant"),
            (KIND_SHADER, "Shader"),
            (KIND_UNORDERED, "Unordered"),
            (KIND_SAMPLER, "Sampler"),
            (KIND_CONSOLE_SAMPLER, "ConsoleSampler"),
            (KIND_PLACED, "Placed"),
        ] {
            assert_eq!(before_kind[k], [1, 0, each], "{name}: exactly one occupied entry, none free");
        }

        // Index 0 (a Shader) is recycled for an Unordered view -- the same
        // in-place overwrite `Views::entry`'s `free.pop()` branch performs
        // (`self.list[i as usize].0 = view.clone()`) -- and index 4 (the
        // Placed entry) is freed and left that way.
        let before_len = before.list.len();
        let mut after = before;
        after.list[0] = (View::Unordered(0x9_4000, 0, None), 2);
        after.free = vec![4];
        let (_, after_kind) = kept(&after);
        assert_eq!(after_kind[KIND_SHADER], [0, 0, 0], "Shader's only entry is gone -- recycled into a different kind, not freed as Shader");
        assert_eq!(after_kind[KIND_UNORDERED], [2, 0, 2 * each], "Unordered now holds its own entry plus the recycled one");
        assert_eq!(after_kind[KIND_PLACED], [0, 1, each], "Placed's one entry is now on the free list, still counted as Placed");
        // The two kinds untouched by either change are exactly unchanged.
        assert_eq!(after_kind[KIND_SAMPLER], before_kind[KIND_SAMPLER]);
        assert_eq!(after_kind[KIND_CONSOLE_SAMPLER], before_kind[KIND_CONSOLE_SAMPLER]);
        assert_eq!(after_kind[KIND_CONSTANT], before_kind[KIND_CONSTANT]);
        // The property the removed assertion got wrong, stated directly:
        // Shader's total (occupied + free) dropped from 1 to 0 even though
        // nothing was freed FOR Shader -- its slot was recycled away
        // entirely into a different kind. A real "nothing shrinks" check
        // only holds for `list.len()` as a whole (unchanged here, 6 either
        // way), never for one kind's own total.
        let shader_total = |k: &[[u64; 3]; 6]| k[KIND_SHADER][0] + k[KIND_SHADER][1];
        assert!(shader_total(&after_kind) < shader_total(&before_kind));
        assert_eq!(before_len, after.list.len(), "list.len() itself is unaffected by recycling");
    }

    /// A copy of no bytes that starts inside a placed shader-visible heap
    /// touches none of it (renderer port #7 then asks no journal round for
    /// it), and a length that runs past the top of memory does not
    /// overflow. After ahmetbagci's fix in TaynanGT/Vice-Tay (0f102de).
    #[cfg(windows)]
    #[test]
    fn in_shader_heap_takes_no_empty_range_and_does_not_overflow() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as usize;
        let desc = HeapDesc { kind: VIEWS_KIND, count: 64, flags: SHADER_VISIBLE, nodes: 1 };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, Placement { address: address as u64, size: 64 * 32 }, &mut h), S_OK);
        assert!(in_shader_heap(address + 32, 32));
        assert!(!in_shader_heap(address + 32, 0), "no bytes copied");
        assert!(!in_shader_heap(address, 0), "no bytes copied, at its start");
        assert!(in_shader_heap(address + 32, usize::MAX), "to the top of memory");
        assert!(!in_shader_heap(usize::MAX, 1));
        assert_eq!(release(h), 0);
    }
}

//! The title's graphics heap as plain private memory, with a write-only twin
//! in the card's memory (`LEONIDA_HEAP_TWIN=1`; experimental, off by default).
//!
//! Adapted from Darner (GPL-3.0-or-later, as this layer), `crates/darner-gpu/src/heap_twin.rs` and the
//! private heap of its `darner-hle` `xmem`: the mechanism is theirs, written again here onto this layer's
//! write journal (`crate::watch`), `crate::port`'s placement and `crate::shadow::Shadow`'s in-place form.
//! Left out: their 256-byte constant buffers (`DARNER_CBV_ALIGN`, a patch of the title's code), their
//! write sites, the per-list stamps and the parallel sync.
//!
//! Off, nothing here runs: every function returns at its first look ([`asked`] false, or no range).
//!
//! On, for the build whose heap is known ([`KIND`], [`TOTAL`]), `leonida-hle`'s `xmem` makes the title's
//! graphics heap one block of private memory below 4 GiB, committed at once and watched for writes by the
//! kernel, instead of views of a section; the title's splits and page mappings in it do nothing. Its part
//! after the first [`PREFIX`] bytes (the 174 MB buffer at 0x34e10000 that `crate::port` describes, where the
//! title's ring of constants lies) gets a twin of the same size in the card's memory the CPU maps (a GPU
//! upload heap: the resizable BAR), at the same offsets. Title buffers and windows there are placed in the
//! twin: the card reads and writes the twin, the CPU keeps the title's own memory, cached, which is what
//! renderer port 1 lacked (the same heap opened in place for the card: 290 ms a frame on an RTX 4060 Ti,
//! because the CPU's 31,000 fills a frame read memory opened for the card; `d3d12/docs/findings.md`).
//! Before each host submission the 4 KiB parts the CPU wrote since are copied up ([`sync`]): one
//! write-only stream, the CPU never reads the card's memory. A thread of ours ([`ahead`]) does the same
//! each time the title submits, so that most of our submissions find theirs done.
//!
//! What the twin assumes (a run that breaks one shows a wrong picture, not a crash):
//! 1. The title does not rewrite bytes a list it submitted still reads (the console's rule). Our
//!    submissions run behind the title's: a sync copies what the title wrote since, newer than what that
//!    list was recorded against.
//! 2. A 4 KiB part the CPU wrote holds no bytes that shaders wrote and that are read later: the CPU's part
//!    is copied over them. (A title buffer copy of ours made while a submission's one asking stands is
//!    noted by `crate::watch::wrote` as its whole 64 KiB pages: those are copied up whole.)
//! 3. Nothing on the CPU needs what shaders wrote in the twin: it is never copied back.
//! 4. The physical pages the title gives for the heap stay unused, its splits and page mappings do
//!    nothing: the title must not rely on two views of the same pages in it.
//! 5. The driver offers GPU upload heaps. Without, the heap is still private memory, copied as any other.
//! 6. The twin's bytes are not counted in the card's budget.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, Once, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// `LEONIDA_HEAP_TWIN=1`, read once (the heap is made once).
pub(crate) fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LEONIDA_HEAP_TWIN").is_ok_and(|v| v.trim() == "1"))
}

/// The allocation type the title asks its 32-bit graphics heap with (game_scarlett_master.exe 1.0.2.1;
/// `crate::port`).
pub(crate) const KIND: u32 = 0x4_2000;
/// Its bytes: 185 MB (0x34310000 to 0x34ea0000 in every run so far, `crate::port`).
pub(crate) const TOTAL: usize = 0xb90_0000;
/// Its first bytes, which get no twin: from 0x34310000 to the 174 MB buffer at 0x34e10000.
pub(crate) const PREFIX: usize = 0xb0_0000;

/// Whether a reservation of `size` bytes with allocation type `kind` is the known heap.
pub(crate) fn is_the_heap(kind: u32, size: usize) -> bool {
    kind == KIND && size == TOTAL
}

/// Whether `xmem` makes this reservation private memory: asked for and the known heap.
pub(crate) fn wanted(kind: u32, size: usize) -> bool {
    asked() && is_the_heap(kind, size)
}

/// The part of the private heap to twin, `[start, end)` (end 0: none), set by [`heap_private`].
static PENDING: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// The part to twin of a private heap at `[at, at + len)`: what follows [`PREFIX`].
fn twin_part(at: usize, len: usize) -> Option<(usize, usize)> {
    (len > PREFIX).then(|| (at + PREFIX, at + len))
}

/// The title's heap is private memory at `[at, at + len)` (`xmem`): its twin is made when the first
/// buffer in it is placed (the host device may not be there yet).
pub(crate) fn heap_private(at: usize, len: usize) {
    if !asked() {
        return;
    }
    let Some((start, end)) = twin_part(at, len) else { return };
    PENDING[0].store(start, SeqCst);
    PENDING[1].store(end, SeqCst);
    tracing::info!(
        at = format_args!("{at:#x}"),
        mb = len >> 20,
        twin = format_args!("{start:#x}..{end:#x}"),
        "the title's graphics heap is private memory the kernel watches; its twin is made with the first buffer placed in it (LEONIDA_HEAP_TWIN)"
    );
}

struct Twin {
    /// Title memory `[start, end)`.
    start: usize,
    end: usize,
    /// The twin mapped for the CPU (written, never read).
    mapped: usize,
    heap: ID3D12Heap,
    /// Kept: the mapping lives as long as it.
    _buffer: ID3D12Resource,
    /// Of each [`CHUNK`]: whether the card reads it (something was placed there). Only those are kept up
    /// to date; the journal keeps the others' writes until they are.
    used: Vec<AtomicBool>,
    /// Of each chunk: the asking (`crate::watch`) up to which the twin holds the CPU's writes (0: none).
    after: Mutex<Vec<u64>>,
}

// SAFETY: D3D12 objects are free-threaded; `mapped` is an address.
unsafe impl Send for Twin {}
// SAFETY: as above.
unsafe impl Sync for Twin {}

/// The unit the twin keeps up to date: 2 MiB (Darner's: asking the kernel about the whole heap at once
/// took about a millisecond).
const CHUNK: usize = 2 << 20;
/// Chunks one asking covers at most (32 MiB).
const PIECE: usize = 16;

static TWIN: OnceLock<Twin> = OnceLock::new();
/// The twin's `[start, end)` for the quick look on hot paths (end 0: none).
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the last line: syncs made, syncs left out (covered), 4 KiB parts copied, microseconds of the
/// syncs, askings the kernel could not answer, syncs ahead, their microseconds, buffers placed, placements
/// refused.
static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Whether the twin is made.
#[inline]
pub(crate) fn active() -> bool {
    RANGE[1].load(Relaxed) != 0
}

/// Whether `[at, at + len)` lies in `[start, end)` (an end of 0: nothing does).
#[inline]
fn inside(start: u64, end: u64, at: u64, len: u64) -> bool {
    end != 0 && at >= start && at.checked_add(len).is_some_and(|e| e <= end)
}

/// The twin holding `[at, at + len)`.
#[inline]
fn of(at: u64, len: u64) -> Option<&'static Twin> {
    if !inside(RANGE[0].load(Relaxed), RANGE[1].load(Relaxed), at, len) {
        return None;
    }
    TWIN.get()
}

/// Whether `[at, at + len)` lies in the part to twin, made or not.
#[inline]
fn pending_holds(at: u64, len: u64) -> bool {
    inside(PENDING[0].load(Relaxed) as u64, PENDING[1].load(Relaxed) as u64, at, len)
}

/// The 64 KiB pages around title memory `[start, start + len)`, as `[at, end)`.
fn around(start: u64, len: u64) -> (u64, u64) {
    const K64: u64 = 64 << 10;
    (start & !(K64 - 1), (start + len.max(1)).next_multiple_of(K64))
}

/// Title memory `[start, start + len)` placed in the twin, if it lies in the part to twin (the twin made
/// first if it is not); `None` leaves the caller to do what it did before (`crate::port::place_for`).
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<crate::inplace::Placed> {
    let (at, end) = around(start, len);
    if !pending_holds(at, end - at) {
        return None;
    }
    let host = crate::host::host()?;
    ensure(host);
    let placed = place(&host.device, at, end, start);
    match placed {
        Ok(placed) => {
            crate::inplace::counted(window, len);
            let n = STATS[7].fetch_add(1, Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                tracing::info!(start = format_args!("{start:#x}"), len, window, "title memory placed in the graphics heap's twin (LEONIDA_HEAP_TWIN)");
            }
            Some(placed)
        }
        Err(why) => {
            let n = STATS[8].fetch_add(1, Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(start = format_args!("{start:#x}"), len, window, why, "not placed in the graphics heap's twin: a copy as before (LEONIDA_HEAP_TWIN)");
            }
            None
        }
    }
}

/// Makes the twin of the pending part, once.
fn ensure(host: &crate::host::Host) {
    static TRIED: Once = Once::new();
    TRIED.call_once(|| {
        let (start, end) = (PENDING[0].load(SeqCst), PENDING[1].load(SeqCst));
        if let Err(why) = make(host, start, end) {
            tracing::warn!(why, "no twin of the title's graphics heap: its copies are made as for other memory (LEONIDA_HEAP_TWIN)");
        }
    });
}

fn make(host: &crate::host::Host, start: usize, end: usize) -> Result<(), String> {
    if end <= start {
        return Err("no heap".into());
    }
    if !host.mapped_card_memory() {
        return Err("the driver has no GPU upload heaps (no resizable BAR)".into());
    }
    // (Asked once now: the journal holds the writes since the heap was made, which the first sync
    // copies with every chunk's asking at 0.)
    if crate::watch::writes(start, end, false).is_none() {
        return Err("the kernel does not watch its writes".into());
    }
    let len = end - start;
    // (A heap's memory starts zeroed, as the title's fresh memory is.)
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: len as u64,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    unsafe { host.device.CreateHeap(&desc, &mut heap) }.map_err(|e| format!("no GPU upload heap of {} MB: {e}", len >> 20))?;
    let heap = heap.ok_or("no heap")?;
    let buffer = place_plain(&host.device, &heap, 0, len as u64).map_err(|e| format!("no buffer: {e}"))?;
    let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
    let none = D3D12_RANGE { Begin: 0, End: 0 };
    // SAFETY: a live buffer in a CPU-visible heap.
    unsafe { buffer.Map(0, Some(&none), Some(&mut data)) }.map_err(|e| format!("not mapped: {e}"))?;
    crate::host::name(&buffer, || format!("twin of the title's graphics heap {start:#x}+{len:#x}"));
    let chunks = len.div_ceil(CHUNK);
    let twin = Twin {
        start,
        end,
        mapped: data as usize,
        heap,
        _buffer: buffer,
        used: (0..chunks).map(|_| AtomicBool::new(false)).collect(),
        after: Mutex::new(vec![0; chunks]),
    };
    if TWIN.set(twin).is_err() {
        return Err("a twin is made already".into());
    }
    RANGE[0].store(start as u64, SeqCst);
    RANGE[1].store(end as u64, SeqCst);
    ahead();
    tracing::info!(
        start = format_args!("{start:#x}"),
        mb = len >> 20,
        "the title's graphics heap: a twin in the card's memory, written by the CPU before submissions (LEONIDA_HEAP_TWIN)"
    );
    Ok(())
}

/// A buffer over `size` bytes of `heap` from `offset`, which shaders may read and write.
fn place_plain(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut placed: Option<ID3D12Resource> = None;
    // SAFETY: plain creation in a live heap.
    unsafe { device.CreatePlacedResource(heap, offset, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut placed)? };
    placed.ok_or_else(windows::core::Error::empty)
}

/// A buffer over title memory `[at, end)` (64 KiB aligned) in the twin, for the title memory from `start`.
fn place(device: &ID3D12Device, at: u64, end: u64, start: u64) -> Result<crate::inplace::Placed, String> {
    let t = of(at, end - at).ok_or("no twin")?;
    // (The card reads it from now on: its chunks are kept up to date.)
    note_used(t, at as usize, (end - at) as usize);
    let buffer = place_plain(device, &t.heap, at - t.start as u64, end - at).map_err(|e| e.to_string())?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(crate::inplace::Placed { buffer, heap: t.heap.clone(), gpu, bias: start - at })
}

/// The chunks of a twin from `start` with `chunks` of them that hold `[at, at + len)` (a `len` of 0
/// counts as one byte), as `first..=last`.
fn chunk_span(start: usize, chunks: usize, at: usize, len: usize) -> (usize, usize) {
    let len = len.max(1);
    let first = (at - start) / CHUNK;
    let last = ((at + len - 1 - start) / CHUNK).min(chunks - 1);
    (first, last)
}

fn note_used(t: &Twin, at: usize, len: usize) {
    let (first, last) = chunk_span(t.start, t.used.len(), at, len);
    for used in &t.used[first..=last] {
        // A chunk the card reads from now on was never synced: the next sync is not left out, even if one
        // since the title's latest submission is complete (it left this chunk out).
        if !used.swap(true, SeqCst) {
            OURS.store(true, SeqCst);
        }
    }
}

/// The title's submissions, counted ([`title_submits`]), and the count read when the last complete
/// sync began: what the title wrote before a submission counted up to it is in the twin.
static SEQ: AtomicU64 = AtomicU64::new(0);
static SYNCED: AtomicU64 = AtomicU64::new(0);
/// Steps of ours wrote title memory, where is not known, since the last sync.
static OURS: AtomicBool = AtomicBool::new(false);

/// The title submits (its `ExecuteCommandLists`): counted, and the thread ahead woken.
pub(crate) fn title_submits() {
    if !active() {
        return;
    }
    SEQ.fetch_add(1, SeqCst);
    WAKE.1.notify_one();
}

/// A step of ours wrote title memory somewhere: the next sync is not left out.
pub(crate) fn ours() {
    if active() {
        OURS.store(true, SeqCst);
    }
}

/// Whether a host submission's sync can be left out: none of our steps wrote since, the title submitted
/// at least once, and a sync begun after the title's latest submission (`seq`, which is at least the one
/// of every list in it) was complete. (Darner stamps each list with its own submission; the latest is a
/// count no lower, so this leaves out fewer, never more.)
fn covered(ours: bool, seq: u64, synced: u64) -> bool {
    !ours && seq != 0 && synced >= seq
}

/// One sync at a time.
static SYNC_LOCK: Mutex<()> = Mutex::new(());
/// Wakes [`ahead`] when the title submits.
static WAKE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Before a host submission: the 4 KiB parts of twinned memory the CPU wrote since the last sync are
/// copied up, unless a sync covered them already.
pub(crate) fn sync() {
    if !active() {
        return;
    }
    let ours = OURS.swap(false, SeqCst);
    if covered(ours, SEQ.load(SeqCst), SYNCED.load(SeqCst)) {
        STATS[1].fetch_add(1, Relaxed);
        return;
    }
    let started = std::time::Instant::now();
    // The one ahead ([`ahead`]) may be covering it.
    let _one = SYNC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if covered(ours, SEQ.load(SeqCst), SYNCED.load(SeqCst)) {
        STATS[1].fetch_add(1, Relaxed);
    } else {
        // (Not all answered: what is pending keeps the next sync from being left out.)
        if !sync_all() {
            OURS.store(true, SeqCst);
        }
        STATS[0].fetch_add(1, Relaxed);
    }
    STATS[3].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
}

/// The twin brought up to date (the lock held); false if the kernel could not answer for some of it.
fn sync_all() -> bool {
    // (Read before the kernel is asked: what the title wrote before this count is in its answer.)
    let seq = SEQ.load(SeqCst);
    let Some(t) = TWIN.get() else { return true };
    let all = sync_twin(t);
    if all {
        SYNCED.fetch_max(seq, SeqCst);
    }
    all
}

/// A thread of ours syncing the twin each time the title submits, ahead of our submissions.
fn ahead() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("leonida-heap-twin".into()).spawn(|| {
            loop {
                {
                    let mut g = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
                    while SEQ.load(SeqCst) <= SYNCED.load(SeqCst) {
                        g = WAKE.1.wait_timeout(g, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
                    }
                }
                let started = std::time::Instant::now();
                let all = {
                    let _one = SYNC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    sync_all()
                };
                STATS[5].fetch_add(1, Relaxed);
                STATS[6].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                // (The kernel did not answer: not again at once, the submissions' own syncs ask meanwhile.)
                if !all {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            }
        });
    });
}

/// The runs of used chunks among `n` (`used(c)`), each of one asking (`epoch(c)`: a run never mixes two,
/// so an old write of the CPU is not copied again over what shaders wrote since) and of `most` chunks at
/// most, as `(first, end)`.
fn pieces(n: usize, used: impl Fn(usize) -> bool, epoch: impl Fn(usize) -> u64, most: usize) -> Vec<(usize, usize)> {
    let mut pieces = Vec::new();
    let mut c = 0;
    while c < n {
        if !used(c) {
            c += 1;
            continue;
        }
        let first = c;
        while c < n && c - first < most && used(c) && epoch(c) == epoch(first) {
            c += 1;
        }
        pieces.push((first, c));
    }
    pieces
}

/// [`sync`] of the twin, piece by piece; false if the kernel could not answer for some of it.
fn sync_twin(t: &Twin) -> bool {
    let mut after = t.after.lock().unwrap_or_else(|e| e.into_inner());
    let runs = pieces(t.used.len(), |c| t.used[c].load(SeqCst), |c| after[c], PIECE);
    let mut all = true;
    for (first, end) in runs {
        let since = after[first];
        let (from, to) = (t.start + first * CHUNK, (t.start + end * CHUNK).min(t.end));
        // SAFETY: `[from, to)` lies in the twin, which is mapped for as long as the process.
        match unsafe { sync_range(from, to, t.mapped + (from - t.start), since) } {
            Some(now) => after[first..end].iter_mut().for_each(|a| *a = now),
            None => {
                STATS[4].fetch_add(1, Relaxed);
                all = false;
            }
        }
    }
    all
}

/// Copies up what the CPU wrote in title memory `[from, to)` after the asking `since`, to `twin` (the
/// twin's byte for `from`); the asking it stands under now (`None`: the kernel could not answer).
///
/// # Safety
/// `[from, to)` is committed memory the kernel watches, and `twin` has room for `to - from` bytes.
unsafe fn sync_range(from: usize, to: usize, twin: usize, since: u64) -> Option<u64> {
    let (now, pages) = crate::watch::writes(from, to, false)?;
    // Only the pages found written after `since`, and of each the 4 KiB parts written since.
    let pages: Vec<(usize, u64)> = pages.into_iter().filter(|&(_, asking)| asking > since).map(|(p, _)| (p, since)).collect();
    let parts = crate::watch::parts_written(&pages);
    let pages: Vec<usize> = pages.iter().map(|&(p, _)| p).collect();
    let mut copied = 0u64;
    for (a, b) in copy_runs(&pages, &parts, from, to) {
        // SAFETY: `[a, b)` lies in `[from, to)`; the caller's promise.
        unsafe { std::ptr::copy_nonoverlapping(a as *const u8, (twin + (a - from)) as *mut u8, b - a) };
        copied += (b - a).div_ceil(4096) as u64;
    }
    STATS[2].fetch_add(copied, Relaxed);
    Some(now)
}

/// The byte ranges to copy for written `pages` (`crate::watch::PAGE` page numbers, each with its written
/// 4 KiB parts in `parts`, a bit each), joined where they follow one another and cut to `[from, to)`.
fn copy_runs(pages: &[usize], parts: &[u16], from: usize, to: usize) -> Vec<(usize, usize)> {
    let page = crate::watch::PAGE;
    let part = page / 16;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&p, &mask) in pages.iter().zip(parts) {
        for k in (0..16).filter(|k| mask >> k & 1 != 0) {
            let at = p * page + k * part;
            match runs.last_mut() {
                Some((_, e)) if *e == at => *e = at + part,
                _ => runs.push((at, at + part)),
            }
        }
    }
    runs.into_iter().map(|(a, b)| (a.max(from), b.min(to))).filter(|(a, b)| b > a).collect()
}

/// A step of ours copied `len` bytes into title memory at `at`: the same bytes go into the twin now, if
/// it has them.
pub(crate) fn wrote_through(at: usize, len: usize) {
    let Some(t) = of(at as u64, len as u64) else { return };
    // SAFETY: the title's memory just written and the twin at the same offset, both inside the twin's range.
    unsafe { std::ptr::copy_nonoverlapping(at as *const u8, (t.mapped + (at - t.start)) as *mut u8, len) };
}

/// For the frame-rate line.
pub(crate) fn log(frames: f64) {
    if !active() {
        return;
    }
    let s = STATS.each_ref().map(|s| s.swap(0, Relaxed) as f64 / frames.max(1e-9));
    tracing::info!(
        "the twin of the title's graphics heap (LEONIDA_HEAP_TWIN=1), per frame: {:.1} syncs ({:.1} left out, covered), {:.0} parts of 4 KiB \
         copied ({:.1} MB), {:.2} ms; {:.1} askings the kernel could not answer; ahead: {:.1} syncs, {:.2} ms; {:.1} buffers placed, {:.1} refused",
        s[0],
        s[1],
        s[2],
        s[2] * 4096.0 / f64::from(1 << 20),
        s[3] / 1000.0,
        s[4],
        s[5],
        s[6] / 1000.0,
        s[7],
        s[8],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_known_heap_is_wanted() {
        assert!(is_the_heap(0x4_2000, 0xb90_0000));
        assert!(!is_the_heap(0x4_2000, 0xb90_0000 + 0x1_0000));
        assert!(!is_the_heap(0x2040_6000, 0xb90_0000));
        // The 174 MB buffer of `crate::port` starts where the twin does.
        assert_eq!(0x3431_0000 + PREFIX, 0x34e1_0000);
        assert_eq!(twin_part(0x3431_0000, TOTAL), Some((0x34e1_0000, 0x3431_0000 + TOTAL)));
        assert_eq!(twin_part(0x3431_0000, PREFIX), None);
    }

    #[test]
    fn off_unless_asked() {
        // Tests do not set the switch: nothing is wanted, made or placed, and every hot path's look says so.
        if asked() {
            return;
        }
        assert!(!wanted(KIND, TOTAL));
        heap_private(0x3431_0000, TOTAL);
        assert_eq!(PENDING[1].load(SeqCst), 0);
        assert!(!active());
        assert!(of(0x34e1_0000, 0x100).is_none());
        assert!(place_for(0x34e1_0000, 0x100, false).is_none());
        title_submits();
        ours();
        sync();
        assert_eq!(SEQ.load(SeqCst), 0);
        assert!(!OURS.load(SeqCst));
    }

    #[test]
    fn ranges_inside() {
        assert!(inside(0x1000, 0x3000, 0x1000, 0x2000));
        assert!(inside(0x1000, 0x3000, 0x2fff, 1));
        assert!(!inside(0x1000, 0x3000, 0x2fff, 2));
        assert!(!inside(0x1000, 0x3000, 0xfff, 1));
        assert!(!inside(0, 0, 0, 0));
        assert!(!inside(0x1000, u64::MAX, u64::MAX - 1, 4));
    }

    #[test]
    fn placements_cover_whole_64k_pages() {
        assert_eq!(around(0x34e1_0040, 0x100), (0x34e1_0000, 0x34e2_0000));
        assert_eq!(around(0x34e1_0000, 0x1_0000), (0x34e1_0000, 0x34e2_0000));
        assert_eq!(around(0x34e1_ffff, 2), (0x34e1_0000, 0x34e3_0000));
        assert_eq!(around(0x34e1_0000, 0), (0x34e1_0000, 0x34e2_0000));
    }

    #[test]
    fn chunks_of_a_range() {
        let start = 0x1000_0000;
        assert_eq!(chunk_span(start, 8, start, 0), (0, 0));
        assert_eq!(chunk_span(start, 8, start, CHUNK), (0, 0));
        assert_eq!(chunk_span(start, 8, start, CHUNK + 1), (0, 1));
        assert_eq!(chunk_span(start, 8, start + CHUNK - 1, 2), (0, 1));
        assert_eq!(chunk_span(start, 2, start + CHUNK, 4 * CHUNK), (1, 1));
    }

    #[test]
    fn pieces_are_used_runs_of_one_epoch() {
        let used = [false, true, true, true, false, true, false, false, true, true];
        let at = |c: usize| used[c];
        assert_eq!(pieces(used.len(), at, |_| 0, usize::MAX), vec![(1, 4), (5, 6), (8, 10)]);
        assert_eq!(pieces(used.len(), at, |_| 0, 2), vec![(1, 3), (3, 4), (5, 6), (8, 10)]);
        assert!(pieces(4, |_| false, |_| 0, 16).is_empty());
        // Two epochs in one run of used chunks: cut where they differ.
        let epochs = [0, 7, 7, 9, 0, 0, 0, 0, 3, 3];
        assert_eq!(pieces(used.len(), at, |c| epochs[c], usize::MAX), vec![(1, 3), (3, 4), (5, 6), (8, 10)]);
    }

    #[test]
    fn written_parts_become_joined_copies() {
        let page = crate::watch::PAGE;
        let part = page / 16;
        let runs = copy_runs(&[2, 3], &[0b1000_0000_0000_0011, 1], 0, usize::MAX);
        assert_eq!(runs, vec![(2 * page, 2 * page + 2 * part), (2 * page + 15 * part, 3 * page + part)]);
        let runs = copy_runs(&[2], &[u16::MAX], 2 * page + part / 2, 2 * page + part);
        assert_eq!(runs, vec![(2 * page + part / 2, 2 * page + part)]);
        assert!(copy_runs(&[2], &[1], 3 * page, 4 * page).is_empty());
        assert!(copy_runs(&[2], &[0], 0, usize::MAX).is_empty());
    }

    #[test]
    fn a_sync_is_left_out_only_when_covered() {
        assert!(covered(false, 5, 5));
        assert!(covered(false, 5, 7));
        assert!(!covered(false, 5, 4));
        assert!(!covered(true, 5, 9));
        assert!(!covered(false, 0, 9));
    }

    /// Write-watched private memory, as `xmem` makes the heap: only what the CPU wrote after an asking
    /// reaches the twin at the next sync, by 4 KiB parts, and a second sync with nothing written copies
    /// nothing.
    #[test]
    fn a_sync_copies_only_the_parts_written_since() {
        use windows_sys::Win32::System::Memory as mem;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let page = crate::watch::PAGE;
        let len = 4 * page;
        // SAFETY: fresh memory of ours, freed at the end.
        let at = unsafe {
            mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE)
        } as usize;
        assert_ne!(at, 0);
        assert_eq!(at % page, 0);
        let mut twin = vec![0u8; len];
        let tw = twin.as_mut_ptr() as usize;
        // SAFETY: `[at, at + len)` is committed and watched; the twin has `len` bytes.
        let first = unsafe { sync_range(at, at + len, tw, 0) }.expect("the kernel watches it");
        // Two writes: one byte in page 1, part 3; a whole part in page 2, part 0.
        // SAFETY: inside the memory made above.
        unsafe {
            *((at + page + 3 * 4096 + 17) as *mut u8) = 0xa5;
            std::ptr::write_bytes((at + 2 * page) as *mut u8, 0x3c, 4096);
        }
        // SAFETY: as above.
        let second = unsafe { sync_range(at, at + len, tw, first) }.expect("answered");
        assert!(second > first);
        assert_eq!(twin[page + 3 * 4096 + 17], 0xa5);
        assert!(twin[2 * page..2 * page + 4096].iter().all(|&b| b == 0x3c));
        // A part not written stays as the twin had it (zero), even where the CPU's memory is not: written
        // here behind the watch's back would be another story, so the twin is changed instead.
        twin[3 * page] = 0x77;
        // SAFETY: as above.
        let third = unsafe { sync_range(at, at + len, tw, second) }.expect("answered");
        assert!(third >= second);
        assert_eq!(twin[3 * page], 0x77, "nothing written since: nothing copied");
        // SAFETY: the memory made above.
        unsafe { mem::VirtualFree(at as *mut _, 0, mem::MEM_RELEASE) };
    }
}

//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`LEONIDA_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `LEONIDA_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`LEONIDA_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("LEONIDA_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "leonida: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept while host memory is not pressured.
const KEPT_CARD: u64 = 256 << 20;
const KEPT_HOST: u64 = 768 << 20;
/// Cap under host memory pressure (keeps the hot working send buffer without pinning hundreds of MiB).
const KEPT_PRESSURED: u64 = 64 << 20;

fn kept_for(card: bool, pressured: bool, critical_commit: bool) -> u64 {
    if critical_commit {
        0
    } else if pressured {
        KEPT_PRESSURED
    } else if card {
        KEPT_CARD
    } else {
        KEPT_HOST
    }
}

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    kept_for(on_card(), crate::residency::pressured(), crate::residency::critical_commit())
}

/// Evicts the largest items from `spare` until total bytes are at or below `limit`,
/// returning evicted items so the caller can drop them outside the mutex.
fn evict_over_limit<T>(spare: &mut Vec<T>, limit: u64, size_of: impl Fn(&T) -> u64) -> Vec<T> {
    if limit == 0 {
        return std::mem::take(spare);
    }
    spare.sort_by_key(|m| std::cmp::Reverse(size_of(m)));
    let mut total: u64 = spare.iter().fold(0u64, |acc, m| acc.saturating_add(size_of(m)));
    let mut keep_from = 0;
    while keep_from < spare.len() && total > limit {
        total = total.saturating_sub(size_of(&spare[keep_from]));
        keep_from += 1;
    }
    if keep_from > 0 {
        spare.drain(..keep_from).collect()
    } else {
        Vec::new()
    }
}

/// Inserts `item` into `spare` if it can fit within `limit`, then evicts excess
/// largest entries down to `limit`. Always trims pre-existing entries even when
/// `limit == 0` or `size_of(&item) > limit`, returning everything to drop outside
/// the mutex.
fn return_and_trim<T>(spare: &mut Vec<T>, item: T, limit: u64, size_of: impl Fn(&T) -> u64) -> Vec<T> {
    if limit == 0 || size_of(&item) > limit {
        let mut evicted = evict_over_limit(spare, limit, size_of);
        evicted.push(item);
        return evicted;
    }
    spare.push(item);
    evict_over_limit(spare, limit, size_of)
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`LEONIDA_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let limit = kept();
    let evicted = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        return_and_trim(&mut spare, memory, limit, |m| m.size)
    };
    drop(evicted);
}

/// Drops excess idle send buffers when host memory is pressured or system commit is critical.
pub(super) fn trim() {
    let limit = kept();
    let evicted = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.is_empty() {
            return;
        }
        evict_over_limit(&mut spare, limit, |m| m.size)
    };
    drop(evicted);
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides (with [`take_beside`],
/// and of waiting for the copies given to the kept threads: [`Own::settle`]).
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Whether the long copies of [`take`] run on the kept threads while the
/// thread that prepares the submission records the list that sends them,
/// and are waited for before that list is closed ([`Own::settle`];
/// `LEONIDA_SEND_TAKE_BESIDE=0`: waited for in `take`, as before; `check`:
/// the bytes are compared with where they came from when they are waited
/// for, which reads upload memory and is slow; `LEONIDA_AB` can name it).
///
/// The list names offsets only, and until it is closed nothing reads the
/// memory or writes the CPU sides the bytes come from: the card reads the
/// memory when the list runs, the copies at their place in the lists and
/// the next submission's refreshes come after `Host::card_before`, and a
/// landing leaves out what was taken for a later send. A take of less than
/// 512 KiB is copied at once (`crate::shadow::copy_all_beside`).
///
/// Here `take` was 2.4 to 2.6 ms a frame of the submitting thread for 18 to
/// 32 MB (medians over the frame lines of runs d8-lprof to d12-bkab that
/// sent more than 5 MB); `copy_all` copies a take of up to 4 MiB on that
/// thread alone. After ReZOnGithub/VIctory-lap 003e55a (GPL-3.0-or-later):
/// there "17.6 MB a frame at the boat, 1.9 to 2.1 ms a frame of the thread
/// that prepares submissions", and A/B run ab_g12 (boat phases): "frame
/// median -0.52 +-0.32 ms, mean -0.45 +-0.39; the preparing thread's time
/// in the take 2.1 -> 0.5 ms a frame, its work 33.5 -> 32.5"; with `check`,
/// run sm10: "3,351 takes, 2,513 MB, 0 that differed". Here (Series X, RTX
/// 4060 Ti, 2026-11-29): `check` moving, 21,883 takes of 49,572 MB compared, 0
/// that differed; in turns of 4 s with three other switches the submitting
/// thread worked -0.54 +-0.33 ms a frame standing, the frame's mean -0.82
/// +-0.54 standing and its median -1.41 +-1.51 moving.
fn take_beside() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("LEONIDA_SEND_TAKE_BESIDE") {
        return u8::from(on);
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LEONIDA_SEND_TAKE_BESIDE").as_deref() {
        Ok("0") => 0,
        Ok("check") => 2,
        _ => 1,
    })
}

/// `LEONIDA_SEND_TAKE_BESIDE=check`, since the start: takes compared when
/// they were waited for, bytes compared, and takes that were not the bytes
/// they came from (must be 0).
static BESIDE_CHECK: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// For the frame line, with `LEONIDA_SEND_TAKE_BESIDE=check`.
#[cfg(feature = "diagnostics")]
pub(crate) fn beside_line() -> Option<String> {
    (take_beside() == 2).then(|| {
        format!(
            "submissions' own bytes copied beside (LEONIDA_SEND_TAKE_BESIDE=check), since the start: {} takes compared when waited for, {} MB, {} that differed (must be 0)",
            BESIDE_CHECK[0].load(Ordering::Relaxed),
            BESIDE_CHECK[1].load(Ordering::Relaxed) >> 20,
            BESIDE_CHECK[2].load(Ordering::Relaxed)
        )
    })
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    /// The long copies into the memory, while they are not waited for
    /// ([`take_beside`]). (First: dropped, it waits, before the memory
    /// goes.)
    beside: Option<crate::shadow::Beside>,
    /// With `LEONIDA_SEND_TAKE_BESIDE=check`: those copies (from, to,
    /// bytes).
    moved: Vec<(usize, usize, usize)>,
    memory: Memory,
    copies: Vec<Copy>,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    for (_, ranges) in dirty {
        let mut runs = Vec::new();
        for &(a, b) in ranges.iter().filter(|r| !short(r)) {
            runs.push((a, at, b - a));
            at += ((b - a) as u64).next_multiple_of(16);
        }
        let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.data + copy.pairs.0 as usize;
        for ranges in ranges.chunks(RUNS_AT_A_TIME) {
            let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words > 0 {
                work.push((from, ranges, to));
                to += words * 8;
            }
        }
    }
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    crate::land::each_under(work.len(), &one);
    STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    let mode = take_beside();
    let moved = if mode == 2 { moves.clone() } else { Vec::new() };
    let beside = if mode == 0 {
        crate::shadow::copy_all(moves);
        None
    } else {
        Some(crate::shadow::copy_all_beside(moves))
    };
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { beside, moved, memory, copies })
}

impl Own {
    /// The bytes are all in the memory when this returns ([`take_beside`]):
    /// called before anything reads the memory, the card included (the list
    /// that sends them goes to the queue), and before the CPU sides they
    /// came from are written again.
    pub(super) fn settle(&self) {
        let Some(beside) = &self.beside else {
            return;
        };
        let began = std::time::Instant::now();
        beside.join();
        STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        if !self.moved.is_empty() {
            let mut bytes = 0;
            let same = self.moved.iter().all(|&(src, dst, len)| {
                bytes += len as u64;
                // SAFETY: both sides of a copy of `take`: a copy's CPU side
                // (the caller holds the copy) and the memory; no one writes
                // either now.
                unsafe { std::slice::from_raw_parts(src as *const u8, len) == std::slice::from_raw_parts(dst as *const u8, len) }
            });
            BESIDE_CHECK[0].fetch_add(1, Ordering::Relaxed);
            BESIDE_CHECK[1].fetch_add(bytes, Ordering::Relaxed);
            if !same {
                let n = BESIDE_CHECK[2].fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    tracing::warn!(n, "a submission's own bytes, copied beside, are not the bytes they came from when waited for (LEONIDA_SEND_TAKE_BESIDE=check)");
                }
            }
        }
    }

    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, &self.memory.buffer, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, self.memory.buffer.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory, to be kept until the submission has run. (The copies
    /// given to the kept threads are waited for before it returns, if
    /// [`Own::settle`] has not.)
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_for_scales_down_under_pressure_and_zeroes_on_critical_commit() {
        assert_eq!(kept_for(false, false, false), 768 << 20);
        assert_eq!(kept_for(true, false, false), 256 << 20);
        assert_eq!(kept_for(false, true, false), 64 << 20);
        assert_eq!(kept_for(true, true, false), 64 << 20);
        assert_eq!(kept_for(false, false, true), 0);
        assert_eq!(kept_for(false, true, true), 0);
        assert_eq!(kept_for(true, true, true), 0);
    }

    #[test]
    fn evict_over_limit_drops_largest_first_and_zeroes_on_zero_limit() {
        let mut spare = vec![8u64 << 20, 64 << 20, 32 << 20, 128 << 20, 16 << 20];
        let evicted = evict_over_limit(&mut spare, KEPT_PRESSURED, |&s| s);
        assert_eq!(evicted, vec![128 << 20, 64 << 20]);
        assert_eq!(spare, vec![32 << 20, 16 << 20, 8 << 20]);
        assert!(spare.iter().sum::<u64>() <= KEPT_PRESSURED);

        let evicted_all = evict_over_limit(&mut spare, 0, |&s| s);
        assert_eq!(evicted_all, vec![32 << 20, 16 << 20, 8 << 20]);
        assert!(spare.is_empty());
    }

    #[test]
    fn return_and_trim_evicts_cached_entries_when_limit_shrinks() {
        // Incoming buffer exceeds pressured limit (64 MiB): drop incoming AND trim pre-existing cached buffers.
        let mut spare = vec![32u64 << 20, 64 << 20, 16 << 20];
        let evicted = return_and_trim(&mut spare, 128 << 20, KEPT_PRESSURED, |&s| s);
        assert_eq!(evicted, vec![64 << 20, 128 << 20]);
        assert_eq!(spare, vec![32 << 20, 16 << 20]);
        assert!(spare.iter().sum::<u64>() <= KEPT_PRESSURED);

        // Critical commit (limit = 0): drop both incoming and every cached buffer.
        let evicted_zero = return_and_trim(&mut spare, 8 << 20, 0, |&s| s);
        assert_eq!(evicted_zero, vec![32 << 20, 16 << 20, 8 << 20]);
        assert!(spare.is_empty());
    }
}

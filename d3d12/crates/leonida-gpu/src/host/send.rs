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
    len <= SHORT && at % 4 == 0 && len % 4 == 0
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

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if on_card() { 256 << 20 } else { 768 << 20 }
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
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own<'a> {
    memory: Memory,
    copies: Vec<Copy>,
    pending: Vec<WordJob<'a>>,
}

type WordJob<'a> = (usize, &'a [(usize, usize)], usize);

/// Sources are mapped CPU sides and destinations are disjoint assigned
/// intervals in the submission's upload. Both are kept until the pool joins.
fn pack_words((from, ranges, dst): WordJob<'_>) {
    let mut to = dst as *mut [u32; 2];
    for &(a, b) in ranges.iter().filter(|&&(a, b)| short(a, b - a)) {
        for offset in (a..b).step_by(4) {
            // SAFETY: the layout reserves one pair per word in these ranges.
            unsafe {
                let word = ((from + offset) as *const u32).read_unaligned();
                to.write([offset as u32, word]);
                to = to.add(1);
            }
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) static STAGED_WORDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
pub(super) static PACK_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

fn chunk_layout() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("LEONIDA_SEND_CHUNK_LAYOUT") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("LEONIDA_SEND_CHUNK_LAYOUT"))
}

#[cfg(feature = "diagnostics")]
pub(super) static CHUNKED_RANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Lay out a copy's long transfers and count each packer's words in the same
/// walk. A job's destination starts relative to the scatter table. The table
/// follows the last long transfer, so only job offsets need fixing up.
fn plan_chunks<'a>(source: usize, ranges: &'a [(usize, usize)], at: &mut u64, work: &mut Vec<WordJob<'a>>) -> Copy {
    let first_job = work.len();
    let mut runs = Vec::new();
    let mut words = 0usize;
    for chunk in ranges.chunks(RUNS_AT_A_TIME) {
        let before = words;
        for &(a, b) in chunk {
            let len = b - a;
            if short(a, len) {
                words += len / 4;
            } else {
                runs.push((a, *at, len));
                *at += (len as u64).next_multiple_of(16);
            }
        }
        if words != before {
            work.push((source, chunk, before * 8));
        }
    }
    let pairs = (*at, words as u32);
    for (_, _, dst) in &mut work[first_job..] {
        *dst += *at as usize;
    }
    *at += (words as u64 * 8).next_multiple_of(16);
    Copy { runs, pairs }
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take<'a>(host: &Host, dirty: &'a [(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own<'a>> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    let mut work = Vec::new();
    let chunked = chunk_layout();
    for (shadow, ranges) in dirty {
        if chunked {
            copies.push(plan_chunks(shadow.card_data() as usize, ranges, &mut at, &mut work));
            continue;
        }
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
    for (_, _, dst) in &mut work {
        *dst += memory.data;
    }
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        if chunked {
            continue;
        }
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
    let words = copies.iter().map(|c| u64::from(c.pairs.1)).sum::<u64>();
    #[cfg(feature = "diagnostics")]
    if chunked {
        CHUNKED_RANGES.fetch_add(dirty.iter().map(|(_, ranges)| ranges.len() as u64).sum(), Ordering::Relaxed);
    }
    let pending = if work.len() >= 2 && words >= 4096 && crate::toggled!("LEONIDA_LINE_STAGES", default = false) && !upcheck::on() {
        #[cfg(feature = "diagnostics")]
        STAGED_WORDS.fetch_add(words, Ordering::Relaxed);
        work
    } else {
        crate::land::each_under(work.len(), &|i| pack_words(work[i]));
        Vec::new()
    };
    STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(words, Ordering::Relaxed);
    crate::shadow::copy_all(moves);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies, pending })
}

impl Own<'_> {
    /// The recorder only names upload offsets. The borrowed ranges and upload
    /// stay live through the worker join, including a failed close or unwind.
    /// The card can first read the words after this returns.
    pub(super) fn pack_while<R>(&self, record: impl FnOnce() -> R) -> R {
        if self.pending.is_empty() { return record() }
        #[cfg(feature = "diagnostics")]
        let mut recorded = None;
        let result = crate::land::each_under_while(self.pending.len(), &|i| pack_words(self.pending[i]), || {
            let result = record();
            #[cfg(feature = "diagnostics")]
            { recorded = Some(std::time::Instant::now()); }
            result
        });
        #[cfg(feature = "diagnostics")]
        if let Some(recorded) = recorded {
            let elapsed = recorded.elapsed();
            STATS[3].fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
            PACK_WAIT_NS.fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
        }
        result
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

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_layout_matches_serial_uploads_across_copies_and_worker_boundaries() {
        // Payload, alignment padding and untouched sentinels are all compared.
        // First and last chunks contain both kinds of transfers. The middle
        // chunk contains only long transfers, so it must receive no word job.
        let mut cursor = 0;
        let ranges: Vec<_> = (0..(RUNS_AT_A_TIME * 2 + 19))
            .map(|i| {
                let len = if (RUNS_AT_A_TIME..2 * RUNS_AT_A_TIME).contains(&i) {
                    260
                } else {
                    [0, 4, 8, 12, 252, 256, 257][i % 7]
                };
                let start = cursor + usize::from(i % 13 == 0);
                cursor = (start + len + 4).next_multiple_of(4);
                (start, start + len)
            })
            .collect();
        let sources = [0x35, 0xba].map(|salt| (0..cursor).map(|i| (i as u8).wrapping_add(salt)).collect::<Vec<_>>());
        let inputs = [&ranges[..], &[][..], &ranges[..37]];
        let owners = [0, 0, 1];
        let mut wanted = vec![0xcc; 16];
        let mut jobs = Vec::new();
        let mut at = wanted.len() as u64;
        let mut copies = Vec::new();
        for (&input, owner) in inputs.iter().zip(owners) {
            let source = &sources[owner];
            let copy = plan_chunks(source.as_ptr() as usize, input, &mut at, &mut jobs);
            let mut runs = Vec::new();
            for &(a, b) in input.iter().filter(|&&(a, b)| !short(a, b - a)) {
                runs.push((a, wanted.len() as u64, b - a));
                wanted.extend_from_slice(&source[a..b]);
                wanted.resize(wanted.len().next_multiple_of(16), 0xcc);
            }
            let table = wanted.len();
            for &(a, b) in input.iter().filter(|&&(a, b)| short(a, b - a)) {
                for offset in (a..b).step_by(4) {
                    wanted.extend_from_slice(&(offset as u32).to_ne_bytes());
                    wanted.extend_from_slice(&source[offset..offset + 4]);
                }
            }
            assert_eq!(copy.runs, runs);
            assert_eq!(copy.pairs, (table as u64, ((wanted.len() - table) / 8) as u32));
            wanted.resize(wanted.len().next_multiple_of(16), 0xcc);
            assert_eq!(at, wanted.len() as u64);
            copies.push(copy);
        }
        assert_eq!(jobs.len(), 3);
        let mut upload = vec![0xccccccccu32; wanted.len() / 4 + 4];
        let mapped = upload.as_mut_ptr() as usize;
        for (copy, owner) in copies.iter().zip(owners) {
            for &(a, dst, len) in &copy.runs {
                // SAFETY: checked against the reference layout above.
                unsafe { std::ptr::copy_nonoverlapping(sources[owner].as_ptr().add(a), (mapped + dst as usize) as *mut u8, len) };
            }
        }
        // Execute in reverse to cover independent, out-of-order worker completion.
        for (src, part, offset) in jobs.into_iter().rev() {
            pack_words((src, part, mapped + offset));
        }
        wanted.extend_from_slice(&[0xcc; 16]);
        assert!(upload.iter().flat_map(|word| word.to_ne_bytes()).eq(wanted));
    }

    #[test]
    fn staged_word_jobs_write_exact_pairs_and_keep_their_boundaries() {
        let source = [11u32, 23, 37, 41, 53, 61];
        let mut output = [[u32::MAX; 2]; 7];
        let from = source.as_ptr() as usize;
        let to = output.as_mut_ptr();
        let first = [(0, 8), (9, 11), (0, 0)];
        let second = [(12, 16), (16, 24)];
        let jobs = [
            (from, &first[..], to.wrapping_add(1) as usize),
            (from, &second[..], to.wrapping_add(3) as usize),
        ];
        let closed = crate::land::each_under_while(jobs.len(), &|i| pack_words(jobs[i]), || 42);
        assert_eq!(closed, 42);
        assert_eq!(output, [[u32::MAX; 2], [0, 11], [4, 23], [12, 41], [16, 53], [20, 61], [u32::MAX; 2]]);
    }
}

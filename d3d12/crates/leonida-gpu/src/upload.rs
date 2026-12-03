//! Memory `allocate_upload` (`list.rs`) hands out: the title's CPU writes
//! it and its shaders read it at the same address (the structure builder's
//! instance descriptions lie there).
//!
//! The console's GPU addresses have 40 bits, and a translated shader that
//! reads by address has no more (`leonida_shader`'s `Lower::memory`): memory
//! from the process heap lies above 2^40 and was read at another address, as
//! zeros. So upload memory is taken in blocks of 64 KiB out of arenas in
//! [4 GiB, 2^37 - 64 KiB) (the title's range, [`crate::title_range`]), as
//! upstream VIctory 0f637570 and 6d021fe3 place it (there an allocation of its
//! own each); where no arena can be had, from the process heap (read as zeros
//! by address, but not null). An arena is a title buffer to the host copies
//! ([`crate::shadow`]) and lives as long as the process: the directory of
//! memory by address ([`crate::memory`]) keeps the copy it found at an
//! address for good, so the same addresses must stay the same copy.
//! `LEONIDA_UPLOAD_LOW=0`: from the process heap, as before.
//!
//! Early low-window pool fallback, out-of-reach [2^37, 2^40) arena placement,
//! and failed-search backoff adapted from Kemerd/VIctory-NVIDIA-RT (`cbe02a6f9c`,
//! `3e7e69cccf`, `1527faeac4`, GPL-3.0) and trustno1-coder/VIctory-NVIDIA
//! (`30b979ee48`, `e69e39c55b`, `0dd6ed89f7`, GPL-3.0).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::title_range::{self, Miss, Range, Where};

/// What blocks are cut on: a page of the directory of memory by address.
const BLOCK: usize = 64 << 10;
/// An upload arena's size, if one request does not need more.
const ARENA: usize = 4 << 20;
/// The size of an [`EARLY`] or [`POOL`] reservation: `memory.rs`'s `ARENA`.
const EARLY_PIECE: usize = 64 << 20;
/// Address-space reservations kept at the top of [4 GiB, 2^37 - 64 KiB) for
/// uploads when [`crate::title_range`] is not holding the range.
const POOL_PIECES: usize = 32;

const LOW_START: usize = title_range::LOW;
/// Exclusive upper bound of the shader-reachable low window: stops below
/// `MEMORY_PAGES - 1` (`0x1f_ffff`), which `lower.rs` and `memory.rs` keep
/// permanently empty as the out-of-range clamp sentinel.
const LOW_END: usize = title_range::HIGH;
const _: () = assert!(LOW_END == (leonida_shader::emit::MEMORY_PAGES as usize - 1) * BLOCK);
const OUT_START: usize = 1 << 37;
const OUT_END: usize = 1 << 40;

const MEM_WRITE_WATCH: u32 = 0x20_0000;
const MEM_TOP_DOWN: u32 = 0x10_0000;
const WINDOW_RETRY: Duration = Duration::from_secs(1);

struct Arena {
    at: usize,
    /// Per block whether it is handed out.
    taken: Vec<bool>,
}

static ARENAS: Mutex<Vec<Arena>> = Mutex::new(Vec::new());

/// Upload memory of one request, zeroed, given back when dropped.
pub(crate) struct Upload(Kind);

enum Kind {
    /// Address, bytes.
    Low(usize, usize),
    Heap(Vec<u8>),
}

fn low() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_UPLOAD_LOW").is_none_or(|v| v != "0"))
}

/// The first place of `n` free blocks side by side.
fn gap(taken: &[bool], n: usize) -> Option<usize> {
    let mut free = 0;
    for (i, &t) in taken.iter().enumerate() {
        free = if t { 0 } else { free + 1 };
        if free == n {
            return Some(i + 1 - n);
        }
    }
    None
}

/// `VirtualAlloc2` in `[lowest, end)`: its address, or the Win32 error code.
fn allocate_between(len: usize, kind: u32, lowest: usize, end: usize) -> Result<usize, u32> {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MemExtendedParameterAddressRequirements,
        PAGE_READWRITE, VirtualAlloc2,
    };
    if len == 0 || lowest >= end {
        return Err(0);
    }
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut _,
        HighestEndingAddress: (end - 1) as *mut _,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a fresh allocation; `parameter` points at `requirements`, which
    // outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            std::ptr::null_mut(),
            std::ptr::null(),
            len,
            kind,
            PAGE_READWRITE,
            &mut parameter,
            1,
        )
    } as usize;
    if at == 0 {
        // SAFETY: plain query of the calling thread's error slot.
        Err(unsafe { GetLastError() })
    } else {
        Ok(at)
    }
}

fn allocate_in_window(len: usize, kind: u32) -> Result<usize, u32> {
    allocate_between(len, kind, LOW_START, LOW_END)
}

/// Fresh zeroed write-watched memory of `len` bytes in `[lowest, end)`.
fn reserve_between(len: usize, lowest: usize, end: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
    allocate_between(len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, lowest, end).ok()
}

/// `len` bytes committed and watched in `[from, to)`: the address, or `0`.
fn allocate(len: usize, from: usize, to: usize) -> usize {
    reserve_between(len, from, to).unwrap_or(0)
}

/// Last failed search in `[4 GiB, 2^37 - 64 KiB)`: when it failed, and the
/// smallest byte length that found no room since it expired.
static WINDOW_FULL: Mutex<Option<(Instant, usize)>> = Mutex::new(None);

fn window_allows_at(state: &mut Option<(Instant, usize)>, len: usize, now: Instant) -> bool {
    if let Some((at, failed_len)) = *state {
        if now.duration_since(at) < WINDOW_RETRY {
            if len >= failed_len {
                return false;
            }
        } else {
            *state = None;
        }
    }
    true
}

fn note_window_failed_at(state: &mut Option<(Instant, usize)>, len: usize, now: Instant) {
    match state {
        Some((at, failed_len)) if now.duration_since(*at) < WINDOW_RETRY => {
            *failed_len = (*failed_len).min(len);
        }
        _ => *state = Some((now, len)),
    }
}

fn reserve_in_low_window(len: usize) -> Option<usize> {
    let now = Instant::now();
    {
        let mut full = WINDOW_FULL.lock().unwrap_or_else(|e| e.into_inner());
        if !window_allows_at(&mut full, len, now) {
            return None;
        }
    }
    let got = reserve_between(len, LOW_START, LOW_END);
    if got.is_none() {
        let mut full = WINDOW_FULL.lock().unwrap_or_else(|e| e.into_inner());
        note_window_failed_at(&mut full, len, Instant::now());
    }
    got
}

fn title_range_is_held() -> bool {
    title_range::kept()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some()
}

/// Pieces of write-watched address space ([`EARLY_PIECE`] each) reserved at
/// startup (`LEONIDA_LOW_EARLY_MB`, 3,200 with `LEONIDA_BVH_BUILDER=1`, else
/// 0) in `[2^37, 2^40)` (or `[4 GiB, 2^37 - 64 KiB)` if the upper window stops
/// early and [`crate::title_range`] is not holding the low range) for
/// `memory.rs`'s 64 MiB arenas. Separate 64 MiB reservations keep
/// `GetWriteWatch` from walking a single multi-gigabyte VAD per submission.
static EARLY: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn early_pieces_for_mb(mb: usize) -> usize {
    mb / (EARLY_PIECE >> 20)
}

/// Reserves [`EARLY`] once.
pub(crate) fn reserve_early() {
    use windows_sys::Win32::System::Memory::MEM_RESERVE;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let builder = std::env::var_os("LEONIDA_BVH_BUILDER").is_some_and(|v| v == "1");
        let mb = std::env::var("LEONIDA_LOW_EARLY_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(if builder { 3200 } else { 0 });
        let held = title_range_is_held();
        let pieces = {
            let mut early = EARLY.lock().unwrap_or_else(|e| e.into_inner());
            for _ in 0..early_pieces_for_mb(mb) {
                let got = allocate_between(EARLY_PIECE, MEM_RESERVE | MEM_WRITE_WATCH, OUT_START, OUT_END)
                    .or_else(|_| {
                        if held {
                            Err(0)
                        } else {
                            allocate_in_window(EARLY_PIECE, MEM_RESERVE | MEM_WRITE_WATCH)
                        }
                    });
                let Ok(at) = got else {
                    break;
                };
                early.push(at);
            }
            // Lowest first when popped.
            early.sort_unstable_by(|a, b| b.cmp(a));
            early.len()
        };
        if mb > 0 {
            tracing::info!(
                mb,
                pieces,
                "write-watched arena space reserved early (LEONIDA_LOW_EARLY_MB)"
            );
        }
    });
}

fn commit_early_piece(pieces: &Mutex<Vec<usize>>, commit: impl FnOnce(usize) -> bool) -> Option<usize> {
    let mut pieces = pieces.lock().unwrap_or_else(|e| e.into_inner());
    let &at = pieces.last()?;
    if commit(at) {
        return pieces.pop();
    }
    None
}

/// A whole [`EARLY`] piece, committed, for a request of its size.
fn from_early(len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    if len != EARLY_PIECE {
        return None;
    }
    commit_early_piece(&EARLY, |at| {
        // SAFETY: an uncommitted reservation of our own of size `EARLY_PIECE`.
        (unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) } as usize) == at
    })
}

/// Per piece of the low-window upload pool: its start and bytes handed out.
static POOL: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Reserves early arena space ([`reserve_early`]) in `[2^37, 2^40)` and, when
/// [`crate::title_range`] is not holding `[4 GiB, 2^37 - 64 KiB)`, the fallback
/// top-down low-window upload pool (address space only, nothing committed),
/// before the title's mappings or Streamline/NGX/CUDA fill the low range.
pub fn reserve_space() {
    use windows_sys::Win32::System::Memory::MEM_RESERVE;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !title_range_is_held() {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            for _ in 0..POOL_PIECES {
                let Ok(at) = allocate_in_window(EARLY_PIECE, MEM_RESERVE | MEM_WRITE_WATCH | MEM_TOP_DOWN) else {
                    break;
                };
                pool.push((at, 0));
            }
        }
        reserve_early();
    });
}

fn commit_pool_slice(
    pool: &Mutex<Vec<(usize, usize)>>,
    len: usize,
    commit: impl FnOnce(usize, usize) -> bool,
) -> Option<usize> {
    if len == 0 || len > EARLY_PIECE {
        return None;
    }
    let len = len.div_ceil(BLOCK).checked_mul(BLOCK)?;
    if len > EARLY_PIECE {
        return None;
    }
    let mut pool = pool.lock().unwrap_or_else(|e| e.into_inner());
    let (start, used) = pool.iter_mut().find(|(_, used)| EARLY_PIECE - *used >= len)?;
    let want = *start + *used;
    if commit(want, len) {
        *used += len;
        return Some(want);
    }
    None
}

/// `len` bytes of [`POOL`] committed, from the first piece with room.
fn from_pool(len: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    static TOLD: std::sync::Once = std::sync::Once::new();
    let got = commit_pool_slice(&POOL, len, |want, aligned| {
        // SAFETY: committing pages inside our own reservation, none handed out before.
        (unsafe { VirtualAlloc(want as *const _, aligned, MEM_COMMIT, PAGE_READWRITE) } as usize) == want
    });
    if got.is_some() {
        TOLD.call_once(|| {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            let lowest = pool.iter().map(|p| p.0).min().unwrap_or(0);
            tracing::info!(
                pieces = pool.len(),
                lowest = format_args!("{lowest:#x}"),
                "address space for memory shaders read by address, reserved at the start"
            );
        });
    }
    got
}

/// Independent zeroed write-watched reservation in `[4 GiB, 2^37 - 64 KiB)`,
/// placed in `range` when it is held and falling back to the host low window
/// (with [`WINDOW_FULL`] backoff) otherwise. Every returned address is the base
/// of an independent `VirtualAlloc2` reservation.
fn reserve_in(range: &Mutex<Option<Range>>, len: usize) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let anywhere = Where::Anywhere {
        lowest: title_range::LOW,
        highest: title_range::HIGH - 1,
        top_down: false,
    };
    match title_range::place(range, len, 0, anywhere, |from, to| allocate(len, from, to)) {
        Ok(at) => return Some(at),
        Err(Miss::NotOurs) => {}
        Err(miss) => {
            static MISSED: AtomicU64 = AtomicU64::new(0);
            let n = MISSED.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::warn!(
                    len,
                    times = n,
                    ?miss,
                    "an arena was not placed in the title's range; asked of the host below 2^37"
                );
            }
        }
    }
    let got = reserve_in_low_window(len);
    if got.is_none() {
        static NONE: AtomicU64 = AtomicU64::new(0);
        let n = NONE.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            let error = std::io::Error::last_os_error();
            tracing::warn!(
                len,
                times = n,
                %error,
                "no arena below 2^37, where shaders reach memory by address"
            );
        }
    }
    got
}

/// Fresh zeroed memory in `[4 GiB, 2^37 - 64 KiB)` (where the directory of
/// memory by address reaches, `MEMORY_PAGES`, short of its empty last page),
/// write-watched as the title's own pools are (copies then take only written
/// pages): in the title's range ([`crate::title_range`]) where it is held, or
/// from the fallback [`POOL`] / low window when it is not.
pub(crate) fn reserve(len: usize) -> Option<usize> {
    if len == 0 {
        return None;
    }
    reserve_space();
    if title_range_is_held() {
        reserve_in(title_range::kept(), len)
    } else {
        from_pool(len).or_else(|| reserve_in(title_range::kept(), len))
    }
}

/// Fresh zeroed write-watched memory for host-side buffers that no shader ever
/// addresses by CPU pointer (`crate::memory`'s directory and 64 MiB arenas:
/// shaders read them through a numbered D3D12 UAV buffer and an offset).
///
/// Placed in `[2^37, 2^40)` first (or committed from [`EARLY`]) so
/// `[4 GiB, 2^37 - 64 KiB)` stays free for the title's mappings and [`Upload`],
/// and so arenas still succeed after Streamline/NGX/CUDA and title heaps fill
/// the low window; falls back to `reserve_in` (`[4 GiB, 2^37 - 64 KiB)`) only
/// if `[2^37, 2^40)` has no room. Every returned address is the base of an
/// independent `VirtualAlloc2` reservation, so [`release`] can always
/// `MEM_RELEASE` it (and re-hold it in [`crate::title_range`] if it came from
/// the low window).
pub(crate) fn reserve_out_of_reach(len: usize) -> Option<usize> {
    if len == 0 {
        return None;
    }
    reserve_space();
    from_early(len)
        .or_else(|| reserve_between(len, OUT_START, OUT_END))
        .or_else(|| reserve_in(title_range::kept(), len))
}

/// The last Win32 error of this thread, for a log line after a failed call.
pub(crate) fn last_error() -> u32 {
    // SAFETY: plain query of the calling thread's error slot.
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

/// Gives back a whole `VirtualAlloc2` reservation from [`reserve_out_of_reach`].
/// If `at` lies inside `[4 GiB, 2^37 - 64 KiB)` and [`crate::title_range`] is
/// holding the range, the freed span is held again.
pub(crate) fn release(at: usize) {
    release_in(title_range::kept(), at);
}

fn release_in(range: &Mutex<Option<Range>>, at: usize) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    if at == 0 {
        return;
    }
    // SAFETY: `at` is the base of an independent reservation that nothing
    // else references once its caller gives it back.
    let freed = unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    if freed != 0 && (title_range::LOW..title_range::HIGH).contains(&at) {
        title_range::freed(range, at);
    }
}

impl Upload {
    fn from_heap(len: usize) -> Option<Self> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).ok()?;
        bytes.resize(len, 0);
        Some(Upload(Kind::Heap(bytes)))
    }

    pub(crate) fn new(len: usize) -> Option<Upload> {
        if !low() {
            return Self::from_heap(len);
        }
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        Upload::new_in(&mut arenas, len, reserve)
    }

    /// An upload of `len` bytes from `arenas`, with a new one from `reserve` if it must, else
    /// from the process heap; `None` only if the heap has no room either.
    fn new_in(
        arenas: &mut Vec<Arena>,
        len: usize,
        reserve: impl FnOnce(usize) -> Option<usize>,
    ) -> Option<Upload> {
        let n = len.max(1).div_ceil(BLOCK);
        let found = arenas.iter().enumerate().find_map(|(a, arena)| Some((a, gap(&arena.taken, n)?)));
        let (a, first) = match found {
            Some(place) => place,
            None => {
                let blocks = n.max(ARENA / BLOCK);
                let bytes = blocks.checked_mul(BLOCK)?;
                let Some(at) = reserve(bytes) else {
                    // Memory shaders read as zeros by address, rather than null: the title
                    // writes through what it is handed.
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            len,
                            "lists' uploads from the process heap: no arena below 2^37 (shaders \
                             that read them by address read zeros)"
                        )
                    });
                    return Self::from_heap(len);
                };
                crate::shadow::register(at, at as u64, bytes as u64);
                tracing::info!(
                    at = format_args!("{at:#x}"),
                    bytes,
                    "memory for lists' uploads, where shaders reach it by address"
                );
                arenas.push(Arena { at, taken: vec![false; blocks] });
                (arenas.len() - 1, 0)
            }
        };
        let arena = &mut arenas[a];
        arena.taken[first..first + n].fill(true);
        let at = arena.at + first * BLOCK;
        // SAFETY: the blocks are the arena's and nobody else's now.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0, len) };
        Some(Upload(Kind::Low(at, len)))
    }

    pub(crate) fn start(&mut self) -> *mut u8 {
        match &mut self.0 {
            Kind::Low(at, _) => *at as *mut u8,
            Kind::Heap(block) => block.as_mut_ptr(),
        }
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        let Kind::Low(at, len) = self.0 else { return };
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(arena) = arenas.iter_mut().find(|a| (a.at..a.at + a.taken.len() * BLOCK).contains(&at)) {
            let first = (at - arena.at) / BLOCK;
            arena.taken[first..first + len.max(1).div_ceil(BLOCK)].fill(false);
        }
    }
}

/// The block handed out that holds `address`: its start and bytes (whole
/// [`BLOCK`]s).
pub(crate) fn block(address: usize) -> Option<(usize, usize)> {
    let arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
    let arena = arenas.iter().find(|a| (a.at..a.at + a.taken.len() * BLOCK).contains(&address))?;
    let first = (address - arena.at) / BLOCK;
    let n = arena.taken[first..].iter().take_while(|t| **t).count();
    (n > 0).then_some((arena.at + first * BLOCK, n * BLOCK))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Serializes tests that reserve, release, and `VirtualQuery` `[OUT_START, OUT_END)`
    /// so parallel test threads cannot reclaim a just-freed VA span before `MEM_FREE` is checked.
    static OUT_TEST_LOCK: Mutex<()> = Mutex::new(());

    pub(crate) fn out_of_reach_test_lock() -> std::sync::MutexGuard<'static, ()> {
        OUT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn blocks_lie_below_40_bits_and_are_used_again_zeroed() {
        let mut a = Upload::new(100).unwrap();
        let mut b = Upload::new(BLOCK + 1).unwrap();
        let (pa, pb) = (a.start(), b.start());
        assert!((pa as usize) >= LOW_START && (pa as usize) < LOW_END);
        assert!((pb as usize) >= LOW_START && (pb as usize) + 2 * BLOCK <= LOW_END);
        assert!((pa as usize).is_multiple_of(BLOCK) && pa != pb);
        // SAFETY: 100 bytes were handed out.
        unsafe { pa.write_bytes(0xab, 100) };
        drop(a);
        // The lowest free place (another test may have taken it meanwhile;
        // zeroed either way).
        let mut c = Upload::new(100).unwrap();
        // SAFETY: as above.
        assert!(unsafe { std::slice::from_raw_parts(c.start(), 100) }.iter().all(|&x| x == 0));
        // More than an arena.
        let mut d = Upload::new(ARENA + 1).unwrap();
        // SAFETY: the bytes were handed out.
        unsafe { d.start().add(ARENA).write(1) };
        drop(b);
    }

    #[test]
    fn uploads_come_from_the_heap_when_no_arena_can_be_had() {
        let mut arenas = Vec::new();
        let mut upload = Upload::new_in(&mut arenas, 100, |_| None)
            .expect("no arena could be had and allocate_upload would hand out null");
        let start = upload.start();
        assert!(!start.is_null());
        assert!(matches!(upload.0, Kind::Heap(_)));
        // SAFETY: 100 bytes were handed out.
        assert!(unsafe { std::slice::from_raw_parts(start, 100) }.iter().all(|&x| x == 0));
        assert!(arenas.is_empty());
    }

    #[test]
    fn arenas_take_the_held_range_and_keep_others_out() {
        use crate::title_range::tests::{release, reserve_within, test_range};
        let (range, lo) = test_range(1 << 30, 88 << 30);
        let range = Mutex::new(Some(range));
        let at = reserve_in(&range, ARENA).expect("an arena");
        let held = lo..lo + (1 << 30);
        assert!(held.contains(&at), "the arena {at:#x} is not in the held range at {lo:#x}");
        // As CUDA's `cuInit` asks, anywhere in the range: refused.
        let foreign = reserve_within(lo, lo + (1 << 30), 256 << 20);
        assert_eq!(foreign, 0, "another reservation was let into the range");
        release(at);
    }

    #[test]
    fn without_a_held_range_arenas_come_from_the_host_below_the_directory_end() {
        let at = reserve_in(&Mutex::new(None), BLOCK).expect("an arena");
        assert!(at >= title_range::LOW && at + BLOCK <= title_range::HIGH, "{at:#x}");
        crate::title_range::tests::release(at);
    }

    #[test]
    fn release_reholds_title_range_spans_and_leaves_out_of_reach_free() {
        use crate::title_range::tests::{foreign_fits_at, test_range};
        use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
        let _out_lock = out_of_reach_test_lock();

        let size = 1 << 30;
        let (range, lo) = test_range(size, 84 << 30);
        let range = Mutex::new(Some(range));

        // Out-of-reach [2^37, 2^40) allocation: `release_in` frees it via `VirtualFree`
        // without touching the held `title_range`.
        let out = reserve_out_of_reach(2 * BLOCK).expect("out-of-reach reservation");
        assert!((OUT_START..OUT_END).contains(&out), "{out:#x}");
        release_in(&range, out);
        // SAFETY: plain query of the released address.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        assert_ne!(unsafe { VirtualQuery(out as *const _, &mut mbi, size_of_val(&mbi)) }, 0);
        assert_eq!(mbi.State, MEM_FREE);
        assert_eq!(range.lock().unwrap().as_ref().unwrap().held(), size);

        // Fallback allocation inside a held `title_range`: `release_in` frees it and
        // immediately re-holds the span so foreign reservations cannot claim it.
        let in_range = reserve_in(&range, ARENA).expect("in-range reservation");
        assert!((lo..lo + size).contains(&in_range), "{in_range:#x}");
        assert_eq!(range.lock().unwrap().as_ref().unwrap().held(), size - ARENA);
        release_in(&range, in_range);
        assert_eq!(range.lock().unwrap().as_ref().unwrap().held(), size);
        assert!(!foreign_fits_at(in_range, BLOCK), "released title_range span was left open");
    }

    #[test]
    fn a_gap_is_blocks_side_by_side() {
        assert_eq!(gap(&[true, false, true, false, false, true], 1), Some(1));
        assert_eq!(gap(&[true, false, true, false, false, true], 2), Some(3));
        assert_eq!(gap(&[true, false, true, false, false, true], 3), None);
    }

    #[test]
    fn a_failed_commit_keeps_its_reservation_for_the_next_try() {
        let pieces = Mutex::new(vec![0x1_0000, 0x2_0000]);
        assert_eq!(
            commit_early_piece(&pieces, |at| {
                assert_eq!(at, 0x2_0000);
                false
            }),
            None
        );
        assert_eq!(commit_early_piece(&pieces, |at| at == 0x2_0000), Some(0x2_0000));
        assert_eq!(commit_early_piece(&pieces, |_| true), Some(0x1_0000));

        let pool = Mutex::new(vec![(0x10_0000, 0)]);
        assert_eq!(commit_pool_slice(&pool, BLOCK, |_, _| false), None);
        assert_eq!(commit_pool_slice(&pool, BLOCK, |want, aligned| want == 0x10_0000 && aligned == BLOCK), Some(0x10_0000));
        assert_eq!(commit_pool_slice(&pool, 1, |want, aligned| want == 0x10_0000 + BLOCK && aligned == BLOCK), Some(0x10_0000 + BLOCK));
    }

    #[test]
    fn unrepresentable_or_empty_sizes_return_none_and_heap_fallback_zeroes() {
        assert!(Upload::new(usize::MAX).is_none());
        assert!(from_pool(usize::MAX).is_none());
        assert!(from_pool(0).is_none());
        assert!(reserve(0).is_none());
        assert!(reserve_out_of_reach(0).is_none());
        assert_eq!(early_pieces_for_mb(3200), 50);
        assert_eq!(early_pieces_for_mb(63), 0);
        assert_eq!(early_pieces_for_mb(usize::MAX), usize::MAX / 64);
        let upload = Upload::from_heap(128).unwrap();
        let Kind::Heap(bytes) = &upload.0 else {
            panic!("expected a heap upload");
        };
        assert_eq!(bytes.as_slice(), &[0u8; 128]);
        assert!(Upload::from_heap(usize::MAX).is_none());
    }

    #[test]
    fn window_backoff_suppresses_repeated_scans_until_expiry() {
        let t0 = Instant::now();
        let mut state = None;
        assert!(window_allows_at(&mut state, EARLY_PIECE, t0));
        note_window_failed_at(&mut state, EARLY_PIECE, t0);
        // 2,000 subsequent 64 MiB asks in the same frame skip the kernel scan.
        for _ in 0..2_000 {
            assert!(!window_allows_at(&mut state, EARLY_PIECE, t0 + Duration::from_millis(50)));
        }
        // A smaller 4 MiB upload still gets one chance to find a 4 MiB hole.
        assert!(window_allows_at(&mut state, ARENA, t0 + Duration::from_millis(50)));
        note_window_failed_at(&mut state, ARENA, t0 + Duration::from_millis(60));
        assert!(!window_allows_at(&mut state, ARENA, t0 + Duration::from_millis(70)));
        // Past the retry window, scanning resumes.
        assert!(window_allows_at(&mut state, EARLY_PIECE, t0 + WINDOW_RETRY + Duration::from_millis(1)));
    }

    #[test]
    fn out_of_reach_places_write_watched_memory_above_37_bits_and_releases_cleanly() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        let _out_lock = out_of_reach_test_lock();
        // A bounded 128 MiB test window in [4 GiB, 2^37 - 64 KiB) filled completely by two
        // 64 MiB reservations: searching that sub-window fails at once without
        // touching the rest of the process address space.
        let near = allocate_in_window(2 * EARLY_PIECE, MEM_RESERVE).expect("128 MiB test window");
        assert!(allocate_between(EARLY_PIECE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, near, near + 2 * EARLY_PIECE).is_err());
        release(near);

        // `reserve_out_of_reach` places its write-watched allocation in [2^37, 2^40),
        // tracks dirty 4 KiB sub-parts through `watch::writes`, and `release` frees it.
        let len = 2 * BLOCK;
        let at = reserve_out_of_reach(len).expect("out-of-reach write-watched block");
        assert!((OUT_START..OUT_END).contains(&at), "expected [2^37, 2^40), got {at:#x}");
        let (_, initial) = crate::watch::writes(at, at + len, false).expect("write-watched");
        assert!(initial.is_empty());
        // SAFETY: writing one byte in the second 4 KiB page of the second 64 KiB block.
        unsafe { ((at + BLOCK + 4096) as *mut u8).write_volatile(0x5a) };
        let (asking, dirty) = crate::watch::writes(at, at + len, false).expect("write-watched");
        assert_eq!(dirty, vec![(at / BLOCK + 1, asking)]);

        release(at);
        // SAFETY: plain query of the released address.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let queried = unsafe { VirtualQuery(at as *const _, &mut mbi, size_of_val(&mbi)) };
        assert_ne!(queried, 0);
        assert_eq!(mbi.State, MEM_FREE);
    }

    #[test]
    fn pool_slices_lie_in_low_37bit_window_below_sentinel_and_track_writes_independently() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
        let sentinel_start = (leonida_shader::emit::MEMORY_PAGES as usize - 1) * BLOCK;
        assert_eq!(LOW_END, sentinel_start);
        reserve_space();
        {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!pool.is_empty());
            for &(start, _) in pool.iter() {
                assert!(
                    start >= LOW_START && start + EARLY_PIECE <= sentinel_start,
                    "pool piece {start:#x}..{:#x} reaches sentinel {sentinel_start:#x}",
                    start + EARLY_PIECE
                );
            }
        }
        // Highest top-down block in the low window stays strictly below
        // `MEMORY_PAGES - 1` and passes `memory.rs`'s mappability check.
        let top = allocate_in_window(BLOCK, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH | MEM_TOP_DOWN)
            .expect("top-down block below sentinel");
        assert!(top + BLOCK <= sentinel_start);
        assert!(crate::memory::mappable_page((top / BLOCK) as u64));
        assert!(!crate::memory::mappable_page(u64::from(leonida_shader::emit::MEMORY_PAGES) - 1));
        release(top);

        let a = from_pool(BLOCK).expect("first 64 KiB pool slice");
        let b = from_pool(BLOCK).expect("second 64 KiB pool slice");
        assert!((LOW_START..LOW_END).contains(&a) && (LOW_START..LOW_END).contains(&b));
        assert_ne!(a, b);
        assert!(crate::memory::mappable_page((a / BLOCK) as u64));
        assert!(crate::memory::mappable_page((b / BLOCK) as u64));
        let (before_a, _) = crate::watch::writes(a, a + BLOCK, false).expect("slice a write-watched");
        let (before_b, _) = crate::watch::writes(b, b + BLOCK, false).expect("slice b write-watched");
        // SAFETY: writing to slice `a` advances `a`'s write-watch asking while leaving `b` untouched.
        unsafe { (a as *mut u32).write_volatile(0x1234_5678) };
        let (after_a, dirty_a) = crate::watch::writes(a, a + BLOCK, false).unwrap();
        let (_, dirty_b) = crate::watch::writes(b, b + BLOCK, false).unwrap();
        assert!(after_a > before_a);
        assert_eq!(dirty_a, vec![(a / BLOCK, after_a)]);
        assert!(dirty_b.iter().all(|&(_, w)| w <= before_b));
    }
}

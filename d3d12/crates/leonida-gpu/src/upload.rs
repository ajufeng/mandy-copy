//! Memory `allocate_upload` (`list.rs`) hands out: the title's CPU writes
//! it and its shaders read it at the same address (the structure builder's
//! instance descriptions lie there).
//!
//! The console's GPU addresses have 40 bits, and a translated shader that
//! reads by address has no more (`leonida_shader`'s `Lower::memory`): memory
//! from the process heap lies above 2^40 and was read at another address, as
//! zeros. So this memory is taken in blocks of 64 KiB out of arenas in
//! [4 GiB, 2^37 - 64 KiB) (the title's range, [`crate::title_range`]), as
//! upstream VIctory 0f637570 and 6d021fe3 place it (there an allocation of its
//! own each); where no arena can be had, from the process heap (read as zeros
//! by address, but not null). An arena is a title buffer to the host copies
//! ([`crate::shadow`]) and lives as long as the process: the directory of
//! memory by address ([`crate::memory`]) keeps the copy it found at an
//! address for good, so the same addresses must stay the same copy.
//! `LEONIDA_UPLOAD_LOW=0`: from the process heap, as before.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::title_range::{self, Miss, Range, Where};

/// What blocks are cut on: a page of the directory of memory by address.
const BLOCK: usize = 64 << 10;
/// An arena's size, if one request does not need more.
const ARENA: usize = 4 << 20;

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

/// Fresh zeroed memory in [4 GiB, 2^37 - 64 KiB) (where the directory of
/// memory by address reaches, `MEMORY_PAGES`, short of its empty last page),
/// write-watched as the title's own pools are (copies then take only written
/// pages): in the title's range ([`crate::title_range`]) where it is held.
pub(crate) fn reserve(len: usize) -> Option<usize> {
    reserve_in(title_range::kept(), len)
}

fn reserve_in(range: &Mutex<Option<Range>>, len: usize) -> Option<usize> {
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
    let at = allocate(len, title_range::LOW, title_range::HIGH);
    if at == 0 {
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
    (at != 0).then_some(at)
}

/// `len` bytes committed and watched in [from, to): the address, or 0.
fn allocate(len: usize, from: usize, to: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_RESERVE, MemExtendedParameterAddressRequirements,
        PAGE_READWRITE, VirtualAlloc2,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: from as *mut _,
        HighestEndingAddress: (to - 1) as *mut _,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a fresh allocation; the parameter points at `requirements`,
    // which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            std::ptr::null_mut(),
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
            &mut parameter,
            1,
        )
    };
    at as usize
}

impl Upload {
    pub(crate) fn new(len: usize) -> Option<Upload> {
        if !low() {
            return Some(Upload(Kind::Heap(vec![0; len])));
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
                let Some(at) = reserve(blocks * BLOCK) else {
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
                    let mut block = Vec::new();
                    block.try_reserve_exact(len).ok()?;
                    block.resize(len, 0);
                    return Some(Upload(Kind::Heap(block)));
                };
                crate::shadow::register(at, at as u64, (blocks * BLOCK) as u64);
                tracing::info!(at = format_args!("{at:#x}"), bytes = blocks * BLOCK, "memory for lists' uploads, where shaders reach it by address");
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
mod tests {
    use super::*;

    #[test]
    fn blocks_lie_below_40_bits_and_are_used_again_zeroed() {
        let mut a = Upload::new(100).unwrap();
        let mut b = Upload::new(BLOCK + 1).unwrap();
        let (pa, pb) = (a.start(), b.start());
        assert!((pa as usize) >= 1 << 32 && (pb as usize) + 2 * BLOCK <= 1 << 40);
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
    fn a_gap_is_blocks_side_by_side() {
        assert_eq!(gap(&[true, false, true, false, false, true], 1), Some(1));
        assert_eq!(gap(&[true, false, true, false, false, true], 2), Some(3));
        assert_eq!(gap(&[true, false, true, false, false, true], 3), None);
    }
}

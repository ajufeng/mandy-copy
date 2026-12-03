//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `LEONIDA_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::{Condvar, Mutex};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 85 % ([`crate::host::keep_freed`]), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let pressure = crate::residency::pressured();
    let limit = spares(memory, crate::host::keep_freed() && !pressure);
    SPARES.store(limit, Ordering::Relaxed);
    let tick = now();
    // A full pool can become idle while another subsystem needs the VRAM.
    // A busy allocator observes the new limit on its next allocation or tick.
    if let Ok(mut pool) = TEXTURES.try_lock() {
        pool.reclaim(tick, limit, true);
        TEXTURE_BLOCKS.store(pool.blocks(), Ordering::Relaxed);
    }
    if let Ok(mut pool) = STAGING.try_lock() {
        let staging_limit = if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else {
            limit
        };
        pool.reclaim(tick, staging_limit, true);
        STAGING_BLOCKS.store(pool.blocks(), Ordering::Relaxed);
    }
    small::room(
        tick,
        if crate::residency::critical_commit() {
            0
        } else if pressure {
            1
        } else {
            small::KEPT
        },
    );
}

pub(crate) mod small;

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => SPARE_KEPT,
        _ => SPARE,
    }
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`LEONIDA_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("LEONIDA_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges {
    map: BTreeMap<u64, u64>,
    free_bytes: u64,
}

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges { map: BTreeMap::from([(0, size)]), free_bytes: size }
    }

    fn free_bytes(&self) -> u64 {
        self.free_bytes
    }

    /// The lowest `(range_start, aligned_at)` fitting `len` bytes at a multiple
    /// of `align`, without mutating the map.
    fn find(&self, len: u64, align: u64) -> Option<(u64, u64)> {
        if self.free_bytes < len {
            return None;
        }
        self.map.iter().find_map(|(&start, &size)| {
            let at = start.next_multiple_of(align);
            let end = at.checked_add(len)?;
            (end <= start + size).then_some((start, at))
        })
    }

    fn take_at(&mut self, range_start: u64, at: u64, len: u64) {
        let size = self.map.remove(&range_start).expect("range_start returned by Ranges::find");
        if at > range_start {
            self.map.insert(range_start, at - range_start);
        }
        if at + len < range_start + size {
            self.map.insert(at + len, range_start + size - at - len);
        }
        self.free_bytes -= len;
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (range_start, at) = self.find(len, align)?;
        self.take_at(range_start, at, len);
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        self.free_bytes += len;
        if let Some((&before, &size)) = self.map.range(..start).next_back()
            && before + size == start
        {
            self.map.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.map.remove(&(start + len)) {
            len += size;
        }
        self.map.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.free_bytes == size && self.map.get(&0) == Some(&size)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// Bytes currently held by live pieces (not yet returned via [`Pool::give_at`]).
    live_bytes: u64,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, Piece)>,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    retry_growth_at: u64,
    /// Blocks being made with the lock not held ([`take_unlocked`]).
    growing: usize,
}

/// What [`Pool::take_or_need`] found.
enum Taken<B> {
    /// A piece, its block's memory, whether that part was used before, and
    /// whether a block should be made ahead now.
    Piece(Piece, B, bool, bool),
    /// No block has room: one is to be made first.
    NeedBlock,
    /// Not pooled (no bytes, or too many), or a block failed to be made less
    /// than half a second ago.
    Refused,
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Pool { blocks: Vec::new(), resting: VecDeque::new(), spare: 0, most, retry_growth_at: 0, growing: 0 }
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        loop {
            match self.take_or_need(len, align, now, ripe) {
                Taken::Piece(piece, memory, again, ahead) => {
                    if ahead && let Some(memory) = self.grow(now, &mut make) {
                        self.add(memory, ripe.started);
                    }
                    return Some((piece, memory, again));
                }
                Taken::NeedBlock => {
                    let memory = self.grow(now, &mut make)?;
                    self.add(memory, ripe.started);
                }
                Taken::Refused => return None,
            }
        }
    }

    /// [`Pool::take_ripe`] without making anything: a piece (and whether a
    /// block should be made ahead now), or that a block is needed first, so
    /// that the caller can make it with no lock held ([`grow_unlocked`]).
    fn take_or_need(&mut self, len: u64, align: u64, now: u64, ripe: Ripe) -> Taken<B> {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { BLOCK } else { BLOCK / 2 } {
            return Taken::Refused;
        }
        self.rested(now);
        // Pack into the fullest live ripe block first so sparse, draining (0 live bytes),
        // and empty blocks are left undisturbed to drain and be reclaimed instead of being
        // re-pinned by lower-index first-fit allocation.
        let mut best: Option<((u8, u64, u64, std::cmp::Reverse<usize>), usize, u64, u64)> = None;
        for (i, block) in self.blocks.iter().enumerate() {
            let Some(block) = block else { continue };
            if !ripe.is(block) || block.free.free_bytes() < len {
                continue;
            }
            let tier = if block.live_bytes > 0 {
                2
            } else if !block.free.whole(BLOCK) {
                1
            } else {
                0
            };
            let key = (tier, block.live_bytes, BLOCK - block.free.free_bytes(), std::cmp::Reverse(i));
            if best.is_some_and(|(best_key, ..)| key <= best_key) {
                continue;
            }
            if let Some((range_start, start)) = block.free.find(len, align) {
                best = Some((key, i, range_start, start));
            }
        }
        let mut found = best.map(|(_, i, range_start, start)| {
            let block = self.blocks[i].as_mut().expect("selected block exists");
            block.free.take_at(range_start, start, len);
            (i, start)
        });
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        // A failed 64 MiB block must not trigger another driver call for each
        // small texture. Existing free ranges remain usable during backoff.
        // (A block being made meanwhile may have room: wait for it.)
        let Some((i, start)) = found else {
            return if now < self.retry_growth_at && self.growing == 0 { Taken::Refused } else { Taken::NeedBlock };
        };
        let mut ahead = false;
        if ripe.ahead > 0 {
            if !self.blocks[i].as_ref().is_some_and(|b| ripe.is(b)) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(BLOCK)).count();
            ahead = empty + self.growing < ripe.ahead && now >= self.retry_growth_at;
        }
        let Some(block) = self.blocks[i].as_mut() else { return Taken::Refused };
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        block.live_bytes += len;
        Taken::Piece(Piece { block: i, start, len }, block.memory.clone(), again, ahead)
    }

    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Option<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        let block = make();
        if block.is_none() {
            self.growth_failed(now);
        }
        block
    }

    /// A block could not be made: no other attempt for half a second from
    /// `now` (a later one than an earlier failure's, never an earlier one).
    fn growth_failed(&mut self, now: u64) {
        self.retry_growth_at = self.retry_growth_at.max(now.saturating_add(500));
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block {
            memory,
            free: Ranges::new(BLOCK),
            live_bytes: 0,
            used_to: 0,
            made,
            since: crate::host::now_ms(),
        });
        i
    }

    fn give(&mut self, piece: Piece, now: u64) {
        self.give_at(piece, now + REST);
    }

    /// Gives `piece` back to be used again from `ready` (ms) on (a pool of
    /// pieces that waited for their submissions elsewhere, [`small`]: at
    /// once).
    fn give_at(&mut self, piece: Piece, ready: u64) {
        if let Some(block) = self.blocks.get_mut(piece.block).and_then(Option::as_mut) {
            block.live_bytes = block.live_bytes.saturating_sub(piece.len);
        }
        self.resting.push_back((ready, piece));
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    fn rested(&mut self, now: u64) {
        self.reclaim(now, SPARES.load(Ordering::Relaxed), false);
    }

    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        let mut any = false;
        while let Some(&(ready, piece)) = self.resting.front()
            && ready <= now
        {
            self.resting.pop_front();
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                any |= block.free.whole(BLOCK);
            }
        }
        // (Without a piece given back too, once there is less room.)
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if sweep || any || most < previous {
            let mut spare = 0;
            for block in &mut self.blocks {
                if block.as_ref().is_some_and(|b| b.free.whole(BLOCK)) {
                    spare += 1;
                    if spare > most {
                        *block = None;
                    }
                }
            }
        }
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_KEPT));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new(STAGING_KEPT));
/// A block of each made ([`take_unlocked`]).
static TEXTURES_GROWN: Condvar = Condvar::new();
static STAGING_GROWN: Condvar = Condvar::new();
/// Blocks of staging buffers now (as [`TEXTURE_BLOCKS`]).
static STAGING_BLOCKS: AtomicUsize = AtomicUsize::new(0);

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    match m.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            let guard = m.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            LOCK_WAITS.add(started.elapsed());
            guard
        }
    }
}

/// How many times something took time, the time in all and the longest
/// (µs), for the memory line.
#[cfg(feature = "diagnostics")]
struct Timed([AtomicU64; 3]);

#[cfg(feature = "diagnostics")]
impl Timed {
    const fn new() -> Timed {
        Timed([AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)])
    }

    fn add(&self, took: std::time::Duration) {
        let us = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
        self.0[0].fetch_add(1, Ordering::Relaxed);
        self.0[1].fetch_add(us, Ordering::Relaxed);
        self.0[2].fetch_max(us, Ordering::Relaxed);
    }

    /// Times, ms in all, longest ms.
    fn read(&self) -> (u64, f64, f64) {
        let [n, all, most] = &self.0;
        (n.load(Ordering::Relaxed), all.load(Ordering::Relaxed) as f64 / 1e3, most.load(Ordering::Relaxed) as f64 / 1e3)
    }
}

/// Waits for the lock of a pool of blocks, and for a block another thread
/// makes ([`take_unlocked`]).
#[cfg(feature = "diagnostics")]
static LOCK_WAITS: Timed = Timed::new();
/// Blocks made (`CreateHeap` or an upload buffer, made resident, mapped).
#[cfg(feature = "diagnostics")]
static BLOCKS_MADE: Timed = Timed::new();

/// `make`, the blocks it makes timed into [`BLOCKS_MADE`].
fn timed<B>(mut make: impl FnMut() -> Option<B>) -> impl FnMut() -> Option<B> {
    move || {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let made = make();
        #[cfg(feature = "diagnostics")]
        if made.is_some() {
            BLOCKS_MADE.add(started.elapsed());
        }
        made
    }
}

/// Whether a new block is made with its pool's lock released
/// (`LEONIDA_POOL_GROW_UNLOCKED`, on; `0`: under it, as before). Making one is
/// `CreateHeap` or a 64 MiB upload buffer, `MakeResident` and the wait for its
/// mapping: up to 270 ms in the world on an RTX 3080, 961 ms with the card
/// over its budget.
/// With blocks made ahead ([`ahead`]) one is made each time one is begun.
/// Under the lock, every texture let go, the sweep's [`room`] and every
/// other texture waited for it.
fn grow_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_POOL_GROW_UNLOCKED").is_none_or(|v| v != "0"))
}

/// [`Pool::take_ripe`] on `pool`, its blocks made while its lock is not held
/// ([`grow_unlocked`]). One block at a time is made for want of room: a
/// thread that needs one while another makes it waits for that one
/// (`grown`). `blocks` is set to the pool's blocks after each change.
fn take_unlocked<B: Clone>(
    pool: &'static Mutex<Pool<B>>,
    grown: &Condvar,
    blocks: &AtomicUsize,
    (len, align, ripe): (u64, u64, Ripe),
    mut make: impl FnMut() -> Option<B>,
) -> Option<(Piece, B, bool)> {
    let mut guard = lock(pool);
    loop {
        let taken = guard.take_or_need(len, align, now(), ripe);
        blocks.store(guard.blocks(), Ordering::Relaxed);
        match taken {
            Taken::Piece(piece, memory, again, ahead) => {
                if ahead {
                    guard.growing += 1;
                    drop(guard);
                    drop(grow_outside(pool, grown, blocks, &mut make));
                }
                return Some((piece, memory, again));
            }
            Taken::NeedBlock if guard.growing > 0 => {
                #[cfg(feature = "diagnostics")]
                let started = std::time::Instant::now();
                guard = grown.wait(guard).unwrap_or_else(|e| e.into_inner());
                #[cfg(feature = "diagnostics")]
                LOCK_WAITS.add(started.elapsed());
            }
            Taken::NeedBlock => {
                guard.growing += 1;
                drop(guard);
                let (back, made) = grow_outside(pool, grown, blocks, &mut make);
                if !made {
                    return None;
                }
                // Still held since the block went in: its maker takes the
                // first piece of it.
                guard = back;
            }
            Taken::Refused => return None,
        }
    }
}

/// Makes a block of `pool` with its lock not held, the maker counted in
/// [`Pool::growing`] by the caller, and adds it. Gives back the lock, held
/// since then, and whether a block was made.
fn grow_outside<B: Clone>(
    pool: &'static Mutex<Pool<B>>,
    grown: &Condvar,
    blocks: &AtomicUsize,
    make: &mut impl FnMut() -> Option<B>,
) -> (std::sync::MutexGuard<'static, Pool<B>>, bool) {
    /// If making panics: takes the maker off [`Pool::growing`] and wakes
    /// those waiting for a block.
    struct Unwound<'a, B: Clone + 'static>(&'static Mutex<Pool<B>>, &'a Condvar);
    impl<B: Clone + 'static> Drop for Unwound<'_, B> {
        fn drop(&mut self) {
            lock(self.0).growing -= 1;
            self.1.notify_all();
        }
    }
    let unwound = Unwound(pool, grown);
    let memory = make();
    // Submissions begun while it was made count as begun before it ([`Ripe`]).
    let begun = crate::host::submissions().0;
    let mut guard = lock(pool);
    std::mem::forget(unwound);
    guard.growing -= 1;
    let made = match memory {
        Some(memory) => {
            guard.add(memory, begun);
            true
        }
        None => {
            guard.growth_failed(now());
            false
        }
    };
    blocks.store(guard.blocks(), Ordering::Relaxed);
    // (They take the lock once the caller lets it go.)
    grown.notify_all();
    (guard, made)
}

/// A piece of a block of textures ([`take_unlocked`]; under the lock with
/// `LEONIDA_POOL_GROW_UNLOCKED=0`), `make` making a block.
fn take_texture(len: u64, align: u64, make: impl FnMut() -> Option<ID3D12Heap>) -> Option<(Piece, ID3D12Heap, bool)> {
    let make = timed(make);
    if grow_unlocked() {
        return take_unlocked(&TEXTURES, &TEXTURES_GROWN, &TEXTURE_BLOCKS, (len, align, Ripe::now()), make);
    }
    // (The submissions begun asked for with the lock held, as before: a
    // block made here counts those begun while another thread made one.)
    let mut pool = lock(&TEXTURES);
    let taken = pool.take_ripe(len, align, now(), Ripe::now(), make);
    TEXTURE_BLOCKS.store(pool.blocks(), Ordering::Relaxed);
    taken
}

/// The same of staging buffers, at multiples of 512 bytes.
fn take_staging(len: u64, make: impl FnMut() -> Option<Upload>) -> Option<(Piece, Upload, bool)> {
    let make = timed(make);
    if grow_unlocked() {
        return take_unlocked(&STAGING, &STAGING_GROWN, &STAGING_BLOCKS, (len, 512, Ripe::ALL), make);
    }
    let mut pool = lock(&STAGING);
    let taken = pool.take(len, 512, now(), make);
    STAGING_BLOCKS.store(pool.blocks(), Ordering::Relaxed);
    taken
}

/// Bytes of the pieces textures hold now.
static HELD: AtomicU64 = AtomicU64::new(0);
/// Blocks of textures now, kept beside the pool so that [`texture_room`]
/// takes no lock.
static TEXTURE_BLOCKS: AtomicUsize = AtomicUsize::new(0);

/// Bytes of the texture blocks no texture holds: the card's memory in use
/// by us that new textures take first.
pub(crate) fn texture_room() -> u64 {
    (TEXTURE_BLOCKS.load(Ordering::Relaxed) as u64 * BLOCK).saturating_sub(HELD.load(Ordering::Relaxed))
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 2] {
    [&TEXTURE_BLOCKS, &STAGING_BLOCKS].map(|blocks| blocks.load(Ordering::Relaxed) as u64 * (BLOCK >> 20))
}

/// For the memory line: blocks made (times, ms in all, longest ms) and the
/// waits for the pools' locks (the same).
#[cfg(feature = "diagnostics")]
pub(crate) fn growth() -> [(u64, f64, f64); 2] {
    [BLOCKS_MADE.read(), LOCK_WAITS.read()]
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl Drop for StagingPiece {
    fn drop(&mut self) {
        lock(&STAGING).give(self.0, now());
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.next_multiple_of(512);
    let (piece, memory, again) = take_staging(bytes, || {
        // Only gate speculative bindless prefetch on staging-pool growth
        // headroom; table-bound textures and decoration bakes are sampled
        // immediately and would otherwise read uninitialized/reused VRAM.
        let speculative = crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
        if speculative && !crate::residency::allow_staging_growth(false) {
            return None;
        }
        let (buffer, data) = host.upload_buffer(BLOCK)?;
        crate::host::name(&buffer, || "staging of textures (a block)".into());
        Some(Upload(buffer, data))
    })?;
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    raw: usize,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Reclaim>());
            forget_released(gone.raw);
            HELD.fetch_sub(gone.piece.len, Ordering::Relaxed);
            lock(&TEXTURES).give(gone.piece, now());
        }
        left
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Removes a released pooled texture pointer from `RECENT` and `UNSEEN`
/// so a new resource allocated at the same address is not mistaken for it.
fn forget_released(raw: usize) {
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).retain(|r| r.0 != raw);
    UNSEEN.lock().unwrap_or_else(|e| e.into_inner()).remove(&raw);
}

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    note_unseen(&mut unseen, raw, begun, crate::host::submissions().1);
}

/// Texture `raw` was made with `begun` submissions begun, of which all up to
/// `finished` have run.
fn note_unseen(unseen: &mut std::collections::HashMap<usize, u64>, raw: usize, begun: u64, finished: u64) {
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// The submissions begun when texture `raw` was made, if one of them may
/// still run now that all up to `finished` have.
fn unseen_begun(unseen: &std::collections::HashMap<usize, u64>, raw: usize, finished: u64) -> Option<u64> {
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
pub(crate) fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index ([`crate::descriptor::host::show_new_later`]).
/// Every device loss with the pool in the report (runs n08, n11, n15,
/// steps-ab2, start-3 and the user's play-1125-2107) was a page fault at the
/// first byte of a texture made that very millisecond, its title slot
/// changed "at once" while lists sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen_begun(&unseen, raw, finished)
}

/// Makes `texture` give `piece` back when the last reference to it goes.
fn give_back_with(texture: &ID3D12Resource, piece: Piece) {
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    let made = Box::into_raw(Box::new(Reclaim {
        methods: &RECLAIM.0,
        references: AtomicU32::new(1),
        piece,
        raw: texture.as_raw() as usize,
    }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the texture takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if texture.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the piece stays taken, nothing is reused
            // under a texture that may be alive.
            std::mem::forget(object);
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Forces [`on`] for a test on this thread even if `LEONIDA_TEXTURE_POOL=0`.
    pub(crate) static TEST_POOL_FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
#[cfg(test)]
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    // SAFETY: forwarded from caller.
    unsafe { texture_with_cast(device, desc, state).map(|(t, _)| t) }
}

/// [`texture`], also returning whether `CreatePlacedResource2` made the texture
/// castable to `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` (in `D3D12_BARRIER_LAYOUT_COMMON`).
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture_with_cast(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, bool)> {
    #[cfg(test)]
    let forced = TEST_POOL_FORCE.get();
    #[cfg(not(test))]
    let forced = false;
    if !forced && !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most): 64 KiB each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    let try_cast = crate::texture::want_r9g9b9e5_cast(&d) && crate::texture::castable_r9g9b9e5(device);
    let info = if try_cast {
        crate::texture::r9g9b9e5_placed_allocation_info(device, &mut d)
    } else {
        d.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
        // SAFETY: plain queries.
        let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
        if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
            d.Alignment = 0;
            info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
        }
        info
    };
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (piece, heap, again) = take_texture(info.SizeInBytes, info.Alignment.max(1), || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, "no block of texture memory");
        }
        if let Some(h) = &heap
            && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
        {
            tracing::warn!(error = %e, "a block of texture memory is not resident");
            return None;
        }
        #[cfg(feature = "diagnostics")]
        if let Some(h) = &heap {
            crate::census::block(h, "blocks of textures");
        }
        heap
    })?;
    let allow_fallback = if try_cast {
        // SAFETY: plain query on `d` so fallback `CreatePlacedResource` only runs if `piece` fits it too.
        let plain = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
        plain.SizeInBytes != u64::MAX
            && piece.start.is_multiple_of(plain.Alignment.max(1))
            && plain.SizeInBytes <= piece.len
    } else {
        true
    };
    // SAFETY: the piece is no one else's; the heap lives while a piece of it is taken.
    let result = unsafe {
        crate::texture::create_placed_r9g9b9e5_or_legacy(
            device,
            &heap,
            piece.start,
            &d,
            state,
            None,
            allow_fallback,
        )
    };
    match result {
        Ok((made, castable)) => {
            HELD.fetch_add(piece.len, Ordering::Relaxed);
            give_back_with(&made, piece);
            made_now(&made);
            #[cfg(feature = "diagnostics")]
            {
                crate::census::placed(&made, "textures in blocks");
                crate::book::made(&made, || "a texture in a block".into());
                crate::book::block(&heap, &made, piece.start, BLOCK);
                crate::book::note(made.as_raw() as usize, || {
                    let block = lock(&TEXTURES).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
                    let (submission, since) = block.unwrap_or_default();
                    format!(
                        "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                        piece.start,
                        piece.len,
                        piece.block,
                        heap.as_raw() as usize,
                        now().saturating_sub(since) as f64 / 1e3,
                        crate::host::submissions()
                    )
                });
            }
            Some((made, castable))
        }
        Err(_) => {
            lock(&TEXTURES).give(piece, now());
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || { calls.set(calls.get() + 1); None };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn new_pieces_pack_into_fullest_live_block_and_let_sparse_blocks_drain() {
        let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
        let next = std::cell::Cell::new(0u32);
        let make = || {
            next.set(next.get() + 1);
            Some(next.get())
        };
        let q = BLOCK / 4;
        // Fill 3 blocks (4 quarters each): blocks 0, 1, 2.
        let mut b = [[Piece { block: 0, start: 0, len: 0 }; 4]; 3];
        for block in &mut b {
            for slot in block {
                *slot = pool.take(q, 65536, 0, make).unwrap().0;
            }
        }
        assert_eq!(pool.blocks(), 3);
        // Empty block 0 completely, leave block 1 sparse (1/4 live), leave block 2 fuller (3/4 live).
        for p in b[0] {
            pool.give(p, 0);
        }
        for p in &b[1][1..] {
            pool.give(*p, 0);
        }
        pool.give(b[2][3], 0);
        // Let the freed pieces finish resting while keeping spares so block 0 stays empty at index 0.
        pool.reclaim(REST, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), 3);

        // New piece must pack into fullest live block (block 2), NOT empty block 0 or sparse block 1.
        let (packed, _, _) = pool.take(q, 65536, REST, make).unwrap();
        assert_eq!(packed.block, b[2][0].block, "should pack into fullest live block instead of poisoning empty/sparse lower-index blocks");

        // Now block 1's last remaining live texture leaves; both block 0 and block 1 drain and reclaim.
        pool.give(b[1][0], REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 1, "empty block 0 and drained sparse block 1 must both be reclaimed");
    }

    #[test]
    fn draining_block_with_only_resting_pieces_is_not_repinned_while_live_block_fits() {
        let mut pool: Pool<u32> = Pool::new(SPARE_KEPT);
        let next = std::cell::Cell::new(0u32);
        let make = || {
            next.set(next.get() + 1);
            Some(next.get())
        };
        let q = BLOCK / 4;
        // Fill block 0 (4 quarters) and block 1 (2 quarters).
        let b0: Vec<_> = (0..4).map(|_| pool.take(q, 65536, 0, make).unwrap().0).collect();
        let b1: Vec<_> = (0..2).map(|_| pool.take(q, 65536, 0, make).unwrap().0).collect();
        assert_eq!(pool.blocks(), 2);

        // Free 1 quarter of block 0 at t=0 and let it rest so block 0 has free space,
        // then free the remaining 3 quarters at t=REST so block 0 has 0 live bytes (draining).
        pool.give(b0[0], 0);
        pool.reclaim(REST, SPARE_KEPT, true);
        for &p in &b0[1..] {
            pool.give(p, REST);
        }

        // Before block 0 finishes draining, a new allocation must go into live block 1, not re-pin block 0.
        let (placed, _, _) = pool.take(q, 65536, REST + 1, make).unwrap();
        assert_eq!(placed.block, b1[0].block, "draining block with 0 live bytes must not be re-pinned");

        // Once the resting pieces expire, block 0 is completely empty and reclaimed.
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 1, "draining block 0 must be reclaimed once its resting pieces expire");
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// A texture made while submissions begun before it may still run is
    /// told with how many were begun then, until they have all run; one made
    /// with none in flight is not, and a pointer that comes again is the new
    /// texture's.
    #[test]
    fn a_texture_made_under_running_submissions_is_told_until_they_ran() {
        let mut unseen = std::collections::HashMap::new();
        // Made with 7 begun and 4 finished: 5, 6 and 7 may still run.
        note_unseen(&mut unseen, 0x1000, 7, 4);
        assert_eq!(unseen_begun(&unseen, 0x1000, 4), Some(7));
        assert_eq!(unseen_begun(&unseen, 0x1000, 6), Some(7));
        assert_eq!(unseen_begun(&unseen, 0x1000, 7), None);
        assert_eq!(unseen_begun(&unseen, 0x2000, 4), None);
        // Made with nothing in flight: at once.
        note_unseen(&mut unseen, 0x2000, 7, 7);
        assert_eq!(unseen_begun(&unseen, 0x2000, 7), None);
        // The first is forgotten once its submissions ran (the next texture
        // made says so), and its pointer may be another texture's.
        assert!(!unseen.contains_key(&0x1000));
        note_unseen(&mut unseen, 0x1000, 9, 8);
        assert_eq!(unseen_begun(&unseen, 0x1000, 8), Some(9));
        assert_eq!(unseen.len(), 1);
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    /// The sweep asks for the room in texture blocks once a second on the
    /// submitting thread: not behind a block being made.
    #[test]
    fn the_room_in_texture_blocks_is_read_without_their_lock() {
        let held = lock(&TEXTURES);
        let (sent, got) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || sent.send(texture_room()).unwrap());
        let read = got.recv_timeout(std::time::Duration::from_secs(2));
        drop(held);
        reader.join().unwrap();
        assert!(read.is_ok(), "the room waited for the lock of the texture blocks");
    }

    /// Without a block with room: one is needed (and none made); with one, a
    /// piece, and whether to make one ahead counts those being made.
    #[test]
    fn a_piece_or_a_block_to_make_first() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let ripe = Ripe { started: 0, finished: 0, ahead: 2 };
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 0, ripe), Taken::NeedBlock));
        assert!(matches!(pool.take_or_need(0, 65536, 0, ripe), Taken::Refused));
        assert!(matches!(pool.take_or_need(BLOCK + 1, 65536, 0, ripe), Taken::Refused));
        pool.add(1, 0);
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 0, ripe), Taken::Piece(_, 1, false, true)));
        pool.growing = 1;
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 0, ripe), Taken::Piece(_, 1, false, true)));
        pool.growing = 2;
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 0, ripe), Taken::Piece(_, 1, false, false)));
        // A failed block: none needed for half a second, the room left used.
        pool.growing = 0;
        pool.growth_failed(10);
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 10, ripe), Taken::Piece(_, 1, false, false)));
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 509, ripe), Taken::Refused));
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 510, ripe), Taken::NeedBlock));
        // In the half second, with a block being made: wait for that one.
        pool.growing = 1;
        assert!(matches!(pool.take_or_need(BLOCK / 4, 65536, 509, ripe), Taken::NeedBlock));
        // A later failure never shortens the half second.
        pool.growth_failed(5);
        assert_eq!(pool.retry_growth_at, 510);
    }

    /// While a block is made (`MakeResident`, up to 270 ms in the world),
    /// the pool's lock is free for pieces given back and other textures.
    #[test]
    fn a_block_is_made_with_its_pools_lock_free() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE));
        static GROWN: Condvar = Condvar::new();
        static BLOCKS: AtomicUsize = AtomicUsize::new(0);
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let (making, started) = std::sync::mpsc::channel::<()>();
        let taker = std::thread::spawn(move || {
            take_unlocked(&POOL, &GROWN, &BLOCKS, (65536, 65536, Ripe::ALL), || {
                making.send(()).unwrap();
                wait.recv().unwrap();
                Some(7)
            })
        });
        started.recv().unwrap();
        let (sent, got) = std::sync::mpsc::channel();
        let other = std::thread::spawn(move || {
            let pool = lock(&POOL);
            sent.send((pool.blocks(), pool.growing)).unwrap();
        });
        let seen = got.recv_timeout(std::time::Duration::from_secs(2));
        go.send(()).unwrap();
        other.join().unwrap();
        let (piece, memory, again) = taker.join().unwrap().unwrap();
        assert_eq!(seen, Ok((0, 1)), "the lock was held while the block was made");
        assert_eq!((piece, memory, again), (Piece { block: 0, start: 0, len: 65536 }, 7, false));
        assert_eq!(BLOCKS.load(Ordering::Relaxed), 1);
        assert_eq!(lock(&POOL).growing, 0);
    }

    /// Threads that find no room while a block is made wait for that one
    /// rather than each make one more.
    #[test]
    fn threads_wanting_room_wait_for_the_block_being_made() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE));
        static GROWN: Condvar = Condvar::new();
        static BLOCKS: AtomicUsize = AtomicUsize::new(0);
        static MADE: AtomicUsize = AtomicUsize::new(0);
        let takers: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    take_unlocked(&POOL, &GROWN, &BLOCKS, (BLOCK / 8, 65536, Ripe::ALL), || {
                        std::thread::sleep(std::time::Duration::from_millis(100));
                        Some(MADE.fetch_add(1, Ordering::Relaxed) as u64)
                    })
                    .unwrap()
                    .0
                })
            })
            .collect();
        let mut pieces: Vec<Piece> = takers.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(MADE.load(Ordering::Relaxed), 1, "one block for four eighths of one");
        pieces.sort_by_key(|p| p.start);
        assert!(pieces.iter().all(|p| p.block == 0));
        assert!(pieces.windows(2).all(|w| w[0].start + w[0].len <= w[1].start));
    }

    /// A block that could not be made: none is asked for again for half a
    /// second, and no maker is left counted.
    #[test]
    fn a_block_that_failed_is_not_made_again_at_once() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE));
        static GROWN: Condvar = Condvar::new();
        static BLOCKS: AtomicUsize = AtomicUsize::new(0);
        let calls = std::cell::Cell::new(0);
        let refuse = || {
            calls.set(calls.get() + 1);
            None
        };
        let began = now();
        assert!(take_unlocked(&POOL, &GROWN, &BLOCKS, (65536, 65536, Ripe::ALL), refuse).is_none());
        assert!(take_unlocked(&POOL, &GROWN, &BLOCKS, (65536, 65536, Ripe::ALL), refuse).is_none());
        if now() < began + 500 {
            assert_eq!(calls.get(), 1);
        }
        assert!(lock(&POOL).retry_growth_at >= began + 500);
        assert_eq!(lock(&POOL).growing, 0);
    }

    /// A maker that panics is not left counted: the next thread that needs
    /// room makes a block rather than wait for it forever.
    #[test]
    fn a_maker_that_panics_leaves_no_one_waiting() {
        static POOL: Mutex<Pool<u64>> = Mutex::new(Pool::new(SPARE));
        static GROWN: Condvar = Condvar::new();
        static BLOCKS: AtomicUsize = AtomicUsize::new(0);
        let panicked = std::panic::catch_unwind(|| {
            take_unlocked(&POOL, &GROWN, &BLOCKS, (65536, 65536, Ripe::ALL), || -> Option<u64> { panic!("making a block") })
        });
        assert!(panicked.is_err());
        assert_eq!(lock(&POOL).growing, 0);
        let (piece, memory, _) = take_unlocked(&POOL, &GROWN, &BLOCKS, (65536, 65536, Ripe::ALL), || Some(3)).unwrap();
        assert_eq!((piece.block, memory), (0, 3));
    }

    /// `forget_released` removes a raw texture pointer from both `RECENT` and
    /// `UNSEEN` (the COM last-reference release path is covered by
    /// `dropping_last_pooled_texture_reference_forgets_recent_and_unseen`).
    #[test]
    fn released_texture_pointer_is_not_kept_in_recent_or_unseen() {
        let raw = 0xDEAD_BEEF_0000usize;
        RECENT.lock().unwrap_or_else(|e| e.into_inner()).push_back((raw, now()));
        // Insert directly instead of calling `note_unseen(..., finished)` so we do
        // not evict other parallel tests' entries from process-global `UNSEEN`.
        UNSEEN.lock().unwrap_or_else(|e| e.into_inner()).insert(raw, u64::MAX);
        forget_released(raw);
        assert!(!RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|r| r.0 == raw));
        assert!(!UNSEEN.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&raw));
    }

    /// Dropping the last COM reference to a pooled texture runs `Reclaim::release`
    /// and removes its raw pointer from `RECENT` and `UNSEEN`.
    #[test]
    fn dropping_last_pooled_texture_reference_forgets_recent_and_unseen() {
        struct ForcePool(bool);
        impl Drop for ForcePool {
            fn drop(&mut self) {
                TEST_POOL_FORCE.set(self.0);
            }
        }

        let Some(host) = crate::host::host() else { return };
        let _force = ForcePool(TEST_POOL_FORCE.replace(true));
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 32,
            Height: 32,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28),
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid 32x32 RGBA8_UNORM texture description.
        let tex = unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }
            .expect("pooled texture allocation");
        let raw = tex.as_raw() as usize;
        // Keep our UNSEEN entry pinned above any finished submission count so
        // concurrent `made_now` calls cannot evict it before `Reclaim::release`.
        UNSEEN.lock().unwrap_or_else(|e| e.into_inner()).insert(raw, u64::MAX);
        let second_ref = tex.clone();

        assert!(fresh(&tex));
        assert!(UNSEEN.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&raw));

        // Dropping the first of two COM references must not trigger `Reclaim::release`.
        drop(tex);
        assert!(fresh(&second_ref));
        assert!(UNSEEN.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&raw));

        // Dropping the final COM reference destroys the resource and calls
        // `Reclaim::release` -> `forget_released(gone.raw)`.
        drop(second_ref);
        assert!(!RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|r| r.0 == raw));
        assert!(!UNSEEN.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&raw));
    }
}

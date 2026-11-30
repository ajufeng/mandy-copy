//! Async-signal-safe thread-local lock-order tracker and [`VehContextGuard`] state.
//!
//! Uses `const`-initialized fixed-size atomic TLS slots (`[AtomicU32; MAX_HELD_LOCKS]`)
//! with zero `RefCell` borrows and zero heap allocations so a POSIX `SIGSEGV` / Windows
//! VEH handler interrupting `enter()` or `exit()` at any instruction can safely enter
//! [`VehContextGuard`] and acquire Level 6 [`ProtectStripeLock`](super::ProtectStripeLock)
//! stripes without reentrancy panics or state corruption.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering, compiler_fence};

/// Controls whether a lock hierarchy violation inside a [`VehContextGuard`] aborts the
/// process immediately (`std::process::abort()`, avoiding undefined Rust unwinding inside a
/// Windows VEH / POSIX signal handler) or panics (e.g. for `#[should_panic]` unit tests).
///
/// Defaults to `true` (abort without unwinding on VEH lock violations).
static ABORT_ON_VEH_LOCK_VIOLATION: AtomicBool = AtomicBool::new(true);

const OVERRIDE_NONE: u8 = 0;
const OVERRIDE_FALSE: u8 = 1;
const OVERRIDE_TRUE: u8 = 2;

thread_local! {
    /// Zero-allocation atomic nesting counter marking the current thread as executing inside
    /// a Vectored Exception Handler / signal handler critical path (Level 6 leaf ONLY).
    static IN_VEH_CONTEXT: AtomicU32 = const { AtomicU32::new(0) };
    /// Optional thread-local override for abort-vs-panic on VEH lock violations (`0` = None,
    /// `1` = Some(false), `2` = Some(true)).
    static VEH_ABORT_OVERRIDE: AtomicU8 = const { AtomicU8::new(OVERRIDE_NONE) };
}

/// Configures whether lock violations detected inside [`VehContextGuard`] abort without
/// unwinding (`true`, default) or panic (`false`, for unit tests).
#[inline]
pub fn set_abort_on_veh_lock_violation(abort: bool) {
    ABORT_ON_VEH_LOCK_VIOLATION.store(abort, Ordering::Release);
}

/// Returns `true` if lock violations inside [`VehContextGuard`] will call `std::process::abort()`.
#[inline]
pub fn abort_on_veh_lock_violation() -> bool {
    match VEH_ABORT_OVERRIDE.with(|ov| ov.load(Ordering::Relaxed)) {
        OVERRIDE_FALSE => false,
        OVERRIDE_TRUE => true,
        _ => ABORT_ON_VEH_LOCK_VIOLATION.load(Ordering::Acquire),
    }
}

/// Returns `true` if the calling thread is currently inside a [`VehContextGuard`].
#[inline]
pub fn is_in_veh_context() -> bool {
    IN_VEH_CONTEXT.with(|c| c.load(Ordering::Relaxed) > 0)
}

/// Zero-allocation, async-signal-safe RAII scope marking the current thread as executing inside
/// a VEH / fault handler where only Level 6 [`ProtectStripeLock`](super::ProtectStripeLock)
/// acquisitions are legal and unwinding is UB.
pub struct VehContextGuard {
    prev_override: u8,
    has_override: bool,
}

impl VehContextGuard {
    /// Enters a VEH context scope on the calling thread using the global
    /// [`abort_on_veh_lock_violation`] policy (defaults to `true` = abort without unwinding).
    #[inline]
    pub fn enter() -> Self {
        IN_VEH_CONTEXT.with(|c| {
            c.fetch_add(1, Ordering::Relaxed);
        });
        compiler_fence(Ordering::SeqCst);
        Self {
            prev_override: OVERRIDE_NONE,
            has_override: false,
        }
    }

    /// Enters a VEH context scope with an explicit thread-local abort-vs-panic policy.
    #[inline]
    pub fn enter_with_abort(abort: bool) -> Self {
        IN_VEH_CONTEXT.with(|c| {
            c.fetch_add(1, Ordering::Relaxed);
        });
        let encoded = if abort { OVERRIDE_TRUE } else { OVERRIDE_FALSE };
        let prev_override = VEH_ABORT_OVERRIDE.with(|ov| ov.swap(encoded, Ordering::Relaxed));
        compiler_fence(Ordering::SeqCst);
        Self {
            prev_override,
            has_override: true,
        }
    }
}

impl Drop for VehContextGuard {
    #[inline]
    fn drop(&mut self) {
        compiler_fence(Ordering::SeqCst);
        if self.has_override {
            VEH_ABORT_OVERRIDE.with(|ov| ov.store(self.prev_override, Ordering::Relaxed));
        }
        IN_VEH_CONTEXT.with(|c| {
            let mut cur = c.load(Ordering::Relaxed);
            while cur > 0 {
                match c.compare_exchange_weak(
                    cur,
                    cur - 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(next) => cur = next,
                }
            }
        });
    }
}

#[cfg(any(debug_assertions, test))]
mod inner {
    use std::sync::atomic::{AtomicU32, Ordering, compiler_fence};

    use super::{abort_on_veh_lock_violation, is_in_veh_context};
    use crate::lock::LEVEL_PROTECT_STRIPE;

    /// Capacity of the fixed-size per-thread lock slot table (zero heap allocations).
    pub const MAX_HELD_LOCKS: usize = 32;

    const OCCUPIED_BIT: u32 = 0x8000_0000;

    #[inline]
    const fn encode(level: u8, rank: i16) -> u32 {
        OCCUPIED_BIT | ((level as u32) << 16) | ((rank as u16) as u32)
    }

    #[inline]
    const fn decode(raw: u32) -> Option<(u8, i16)> {
        if (raw & OCCUPIED_BIT) == 0 {
            return None;
        }
        let level = ((raw >> 16) & 0xFF) as u8;
        let rank = (raw & 0xFFFF) as u16 as i16;
        Some((level, rank))
    }

    const fn empty_slots() -> [AtomicU32; MAX_HELD_LOCKS] {
        [const { AtomicU32::new(0) }; MAX_HELD_LOCKS]
    }

    thread_local! {
        /// Fixed-size atomic slot table (zero `RefCell`, zero heap allocation, async-signal-safe).
        /// Each slot stores either `0` (empty) or `OCCUPIED_BIT | (level << 16) | (rank as u16)`.
        static HELD_SLOTS: [AtomicU32; MAX_HELD_LOCKS] = const { empty_slots() };
    }

    /// Formats currently occupied slots into a fixed stack buffer for panic diagnostics.
    fn snapshot_held(slots: &[AtomicU32; MAX_HELD_LOCKS]) -> ([(u8, i16); MAX_HELD_LOCKS], usize) {
        let mut out = [(0u8, -1i16); MAX_HELD_LOCKS];
        let mut len = 0usize;
        for slot in slots {
            if let Some(entry) = decode(slot.load(Ordering::Relaxed)) {
                out[len] = entry;
                len += 1;
            }
        }
        (out, len)
    }

    /// Asserts that no leveled locks are currently held on this thread.
    pub fn assert_no_locks_held(context: &str) {
        HELD_SLOTS.with(|slots| {
            let (snap, len) = snapshot_held(slots);
            if len != 0 {
                if is_in_veh_context() && abort_on_veh_lock_violation() {
                    std::process::abort();
                }
                panic!(
                    "lock hierarchy violation in {context}: must hold NO locks, but holding {:?}",
                    &snap[..len]
                );
            }
        });
    }

    /// Validates acquisition order and atomically claims a TLS slot for `(level, rank)`.
    ///
    /// Safe to interrupt with a POSIX signal / VEH handler at any instruction:
    /// - No `RefCell` borrow flag is ever mutated.
    /// - Each acquisition claims its own distinct slot via atomic CAS `0 -> encoded`.
    /// - Each release clears only its own claimed slot via atomic `store(0)`.
    pub fn enter(level: u8, rank: i16) -> u8 {
        let in_veh = is_in_veh_context();
        if in_veh && level < LEVEL_PROTECT_STRIPE {
            if abort_on_veh_lock_violation() {
                std::process::abort();
            }
            panic!(
                "lock hierarchy violation in VEH: attempted to acquire non-leaf L{level} lock"
            );
        }

        let encoded = encode(level, rank);
        HELD_SLOTS.with(|slots| {
            compiler_fence(Ordering::SeqCst);
            let mut max_level: i16 = -1;
            let mut max_same_level_rank: i16 = -1;
            for slot in slots {
                if let Some((held_level, held_rank)) = decode(slot.load(Ordering::Relaxed)) {
                    if i16::from(held_level) > max_level {
                        max_level = i16::from(held_level);
                    }
                    if held_level == level && held_rank > max_same_level_rank {
                        max_same_level_rank = held_rank;
                    }
                }
            }

            let ok = if i16::from(level) > max_level {
                true
            } else {
                i16::from(level) == max_level && rank >= 0 && rank > max_same_level_rank
            };

            if !ok {
                if in_veh && abort_on_veh_lock_violation() {
                    std::process::abort();
                }
                let (snap, len) = snapshot_held(slots);
                panic!(
                    "lock hierarchy violation: attempted to acquire (L{level}, rank={rank}) \
                     while holding max_level=L{max_level}, max_rank={max_same_level_rank}, stack={:?}",
                    &snap[..len]
                );
            }

            // Claim the first empty slot atomically (signal-reentrant safe).
            for (idx, slot) in slots.iter().enumerate() {
                if slot
                    .compare_exchange(0, encoded, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
                {
                    compiler_fence(Ordering::SeqCst);
                    return idx as u8;
                }
            }

            if in_veh && abort_on_veh_lock_violation() {
                std::process::abort();
            }
            panic!("lock hierarchy stack overflow (>{MAX_HELD_LOCKS} simultaneous locks)");
        })
    }

    /// Releases the exact TLS slot returned by [`enter`].
    #[inline]
    pub fn exit(slot_idx: u8) {
        if usize::from(slot_idx) >= MAX_HELD_LOCKS {
            return;
        }
        HELD_SLOTS.with(|slots| {
            compiler_fence(Ordering::SeqCst);
            slots[usize::from(slot_idx)].store(0, Ordering::Relaxed);
            compiler_fence(Ordering::SeqCst);
        });
    }

    /// Returns the number of leveled locks currently held by this thread.
    pub fn held_count() -> usize {
        HELD_SLOTS.with(|slots| {
            slots
                .iter()
                .filter(|s| (s.load(Ordering::Relaxed) & OCCUPIED_BIT) != 0)
                .count()
        })
    }

    /// Returns the number of Level 6 protect-stripe locks currently held by this thread.
    pub fn held_l6_count() -> usize {
        HELD_SLOTS.with(|slots| {
            slots
                .iter()
                .filter(|s| {
                    decode(s.load(Ordering::Relaxed))
                        .is_some_and(|(lvl, _)| lvl == LEVEL_PROTECT_STRIPE)
                })
                .count()
        })
    }
}

#[cfg(not(any(debug_assertions, test)))]
mod inner {
    pub const INVALID_SLOT: u8 = u8::MAX;

    #[inline(always)]
    pub fn assert_no_locks_held(_context: &str) {}
    #[inline(always)]
    pub fn enter(_level: u8, _rank: i16) -> u8 {
        INVALID_SLOT
    }
    #[inline(always)]
    pub fn exit(_slot_idx: u8) {}
    #[inline(always)]
    pub fn held_count() -> usize {
        0
    }
    #[inline(always)]
    pub fn held_l6_count() -> usize {
        0
    }
}

pub(crate) use inner::{assert_no_locks_held, enter, exit, held_count, held_l6_count};

/// RAII token tracking a single lock acquisition on the thread-local atomic slot table.
pub(crate) struct LockOrderToken {
    slot_idx: u8,
}

impl LockOrderToken {
    #[inline]
    pub(crate) fn enter(level: u8, stripe: i16) -> Self {
        let slot_idx = enter(level, stripe);
        Self { slot_idx }
    }
}

impl Drop for LockOrderToken {
    #[inline]
    fn drop(&mut self) {
        exit(self.slot_idx);
    }
}

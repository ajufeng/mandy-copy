//! Lock-free, async-signal-safe metadata mirrors backing [`crate::trap_bridge`].
//!
//! Writers update VEH handlers and loaded PE module / `.pdata` descriptors using bounded-retry
//! seqlocks (`odd = writing`, `even = stable`). Signal-handler readers copy plain `Copy` fields
//! and validate the even sequence number before trusting any value, guaranteeing wait-free
//! termination with zero heap allocations and zero mutexes.

use std::cell::UnsafeCell;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use vk_linux_loader::RuntimeFunction;

pub(crate) const MAX_SIGNAL_VEH: usize = 32;
pub(crate) const MAX_SIGNAL_MODULES: usize = 64;
pub(crate) const MAX_SIGNAL_DYN_TABLES: usize = 64;
pub(crate) const MAX_MOD_NAME_BYTES: usize = 48;
const SEQLOCK_MAX_RETRIES: usize = 16;

#[derive(Clone, Copy)]
struct SignalModuleEntry {
    base: u64,
    mapped_len: usize,
    name_len: usize,
    name: [u8; MAX_MOD_NAME_BYTES],
    pdata_ptr: *const RuntimeFunction,
    pdata_len: usize,
}

impl SignalModuleEntry {
    const fn empty() -> Self {
        Self {
            base: 0,
            mapped_len: 0,
            name_len: 0,
            name: [0; MAX_MOD_NAME_BYTES],
            pdata_ptr: ptr::null(),
            pdata_len: 0,
        }
    }

    fn contains(&self, addr: u64) -> bool {
        self.mapped_len != 0
            && addr >= self.base
            && addr.saturating_sub(self.base) < self.mapped_len as u64
    }
}

#[derive(Clone, Copy)]
struct SignalDynTableEntry {
    base: u64,
    pdata_ptr: *const RuntimeFunction,
    pdata_len: usize,
}

impl SignalDynTableEntry {
    const fn empty() -> Self {
        Self {
            base: 0,
            pdata_ptr: ptr::null(),
            pdata_len: 0,
        }
    }
}

struct VehMirror {
    count: AtomicUsize,
    addrs: [AtomicUsize; MAX_SIGNAL_VEH],
}

impl VehMirror {
    const fn empty() -> Self {
        Self {
            count: AtomicUsize::new(0),
            addrs: [const { AtomicUsize::new(0) }; MAX_SIGNAL_VEH],
        }
    }
}

struct ModulesMirror {
    mod_count: usize,
    modules: [SignalModuleEntry; MAX_SIGNAL_MODULES],
    dyn_count: usize,
    dyn_tables: [SignalDynTableEntry; MAX_SIGNAL_DYN_TABLES],
}

impl ModulesMirror {
    const fn empty() -> Self {
        Self {
            mod_count: 0,
            modules: [SignalModuleEntry::empty(); MAX_SIGNAL_MODULES],
            dyn_count: 0,
            dyn_tables: [SignalDynTableEntry::empty(); MAX_SIGNAL_DYN_TABLES],
        }
    }
}

/// Telemetry counters for the guest trap -> Win64 VEH/SEH bridge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrapBridgeStats {
    /// Total hardware traps received from `vk-os-pal`.
    pub received: u64,
    /// Traps resolved (`EXCEPTION_CONTINUE_EXECUTION`) by a registered VEH handler.
    pub handled_veh: u64,
    /// Traps resolved (continue or SEH unwind) by a `.pdata` SEH language handler.
    pub handled_seh: u64,
    /// Traps left unhandled (diagnostic emitted and chained to default OS handler).
    pub unhandled: u64,
}

/// Lock-free async-signal-safe metadata mirror owned by [`crate::host_state::HleHostState`].
pub(crate) struct TrapState {
    veh_seq: AtomicU64,
    veh_mirror: VehMirror,
    mod_seq: AtomicU64,
    mod_mirror: UnsafeCell<ModulesMirror>,
    pub(crate) received: AtomicU64,
    pub(crate) handled_veh: AtomicU64,
    pub(crate) handled_seh: AtomicU64,
    pub(crate) unhandled: AtomicU64,
}

// SAFETY: Writers serialize mutations via `HleHostState` mutexes or CAS on the odd bit and
// publish via release/acquire seqlock sequence numbers; readers copy plain `Copy` fields and
// verify the even sequence number before trusting any read.
unsafe impl Sync for TrapState {}
// SAFETY: Owned exclusively by `Arc<HleHostState>` and dereferenced only while `Arc` is alive.
unsafe impl Send for TrapState {}

impl TrapState {
    pub(crate) fn new() -> Self {
        Self {
            veh_seq: AtomicU64::new(0),
            veh_mirror: VehMirror::empty(),
            mod_seq: AtomicU64::new(0),
            mod_mirror: UnsafeCell::new(ModulesMirror::empty()),
            received: AtomicU64::new(0),
            handled_veh: AtomicU64::new(0),
            handled_seh: AtomicU64::new(0),
            unhandled: AtomicU64::new(0),
        }
    }

    pub(crate) fn stats(&self) -> TrapBridgeStats {
        TrapBridgeStats {
            received: self.received.load(Ordering::Relaxed),
            handled_veh: self.handled_veh.load(Ordering::Relaxed),
            handled_seh: self.handled_seh.load(Ordering::Relaxed),
            unhandled: self.unhandled.load(Ordering::Relaxed),
        }
    }

    /// Publishes an updated VEH handler list (caller MUST hold `host.veh` mutex).
    pub(crate) fn publish_veh_locked(&self, handlers: &[usize]) {
        let s = self.veh_seq.load(Ordering::Relaxed);
        self.veh_seq.store(s.wrapping_add(1), Ordering::Release);
        std::sync::atomic::fence(Ordering::Release);
        let count = handlers.len().min(MAX_SIGNAL_VEH);
        self.veh_mirror.count.store(count, Ordering::Relaxed);
        for (dst, &addr) in self.veh_mirror.addrs.iter().take(count).zip(handlers.iter()) {
            dst.store(addr, Ordering::Relaxed);
        }
        std::sync::atomic::fence(Ordering::Release);
        self.veh_seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Publishes updated static PE modules and dynamic `.pdata` tables backed by `unwind_arena`.
    pub(crate) fn publish_modules_snapshot(
        &self,
        mods: &[(u64, usize, &str, *const RuntimeFunction, usize)],
        dyns: &[(u64, *const RuntimeFunction, usize)],
    ) {
        let base_seq = loop {
            let cur = self.mod_seq.load(Ordering::Acquire);
            if (cur & 1) == 0
                && self
                    .mod_seq
                    .compare_exchange_weak(
                        cur,
                        cur.wrapping_add(1),
                        Ordering::Acquire,
                        Ordering::Relaxed,
                    )
                    .is_ok()
            {
                break cur;
            }
            std::hint::spin_loop();
        };
        std::sync::atomic::fence(Ordering::SeqCst);
        // SAFETY: Odd `mod_seq` guarantees exclusive writer access to `mod_mirror`.
        unsafe {
            let m = &mut *self.mod_mirror.get();
            let mc = mods.len().min(MAX_SIGNAL_MODULES);
            m.mod_count = mc;
            for (dst, &(base, mapped_len, name, pdata_ptr, pdata_len)) in
                m.modules.iter_mut().take(mc).zip(mods.iter())
            {
                let nb = name.as_bytes();
                let nlen = nb.len().min(MAX_MOD_NAME_BYTES);
                let mut name_buf = [0u8; MAX_MOD_NAME_BYTES];
                name_buf[..nlen].copy_from_slice(&nb[..nlen]);
                *dst = SignalModuleEntry {
                    base,
                    mapped_len,
                    name_len: nlen,
                    name: name_buf,
                    pdata_ptr,
                    pdata_len,
                };
            }
            let dc = dyns.len().min(MAX_SIGNAL_DYN_TABLES);
            m.dyn_count = dc;
            for (dst, &(base, pdata_ptr, pdata_len)) in
                m.dyn_tables.iter_mut().take(dc).zip(dyns.iter())
            {
                *dst = SignalDynTableEntry {
                    base,
                    pdata_ptr,
                    pdata_len,
                };
            }
        }
        std::sync::atomic::fence(Ordering::Release);
        self.mod_seq
            .store(base_seq.wrapping_add(2), Ordering::Release);
    }

    /// Reads VEH handler addresses into `out` without locks, allocations, or data races.
    pub(crate) fn snapshot_veh_signal_safe(&self, out: &mut [usize; MAX_SIGNAL_VEH]) -> usize {
        for _ in 0..SEQLOCK_MAX_RETRIES {
            let s1 = self.veh_seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let count = self.veh_mirror.count.load(Ordering::Relaxed).min(MAX_SIGNAL_VEH);
            for (dst, src) in out.iter_mut().take(count).zip(self.veh_mirror.addrs.iter()) {
                *dst = src.load(Ordering::Relaxed);
            }
            std::sync::atomic::fence(Ordering::Acquire);
            if self.veh_seq.load(Ordering::Relaxed) == s1 {
                return count;
            }
        }
        0
    }

    /// Resolves `addr` to a containing PE module name + RVA without locks or allocations.
    pub(crate) fn lookup_module_signal_safe(
        &self,
        addr: u64,
    ) -> Option<([u8; MAX_MOD_NAME_BYTES], usize, u64)> {
        for _ in 0..SEQLOCK_MAX_RETRIES {
            let s1 = self.mod_seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let mut found = None;
            // SAFETY: Plain `Copy` reads validated afterwards by `s1 == s2`.
            unsafe {
                let m = &*self.mod_mirror.get();
                let mc = ptr::read_volatile(&m.mod_count).min(MAX_SIGNAL_MODULES);
                for slot in m.modules.iter().take(mc) {
                    let entry = ptr::read_volatile(slot);
                    if entry.contains(addr) {
                        found = Some((
                            entry.name,
                            entry.name_len.min(MAX_MOD_NAME_BYTES),
                            addr.saturating_sub(entry.base),
                        ));
                        break;
                    }
                }
            }
            std::sync::atomic::fence(Ordering::Acquire);
            if self.mod_seq.load(Ordering::Acquire) == s1 {
                return found;
            }
        }
        None
    }

    /// Looks up `(image_base, mapped_len_opt, rf_ptr, RuntimeFunction)` for `control_pc` without
    /// acquiring any mutex or allocating heap memory.
    pub(crate) fn lookup_pdata_signal_safe(
        &self,
        control_pc: u64,
    ) -> Option<(u64, Option<usize>, *const RuntimeFunction, RuntimeFunction)> {
        for _ in 0..SEQLOCK_MAX_RETRIES {
            let s1 = self.mod_seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let mut static_match: Option<(u64, usize, *const RuntimeFunction, usize, u32)> = None;
            let mut dyn_snap = [SignalDynTableEntry::empty(); MAX_SIGNAL_DYN_TABLES];
            // SAFETY: Plain `Copy` descriptor reads validated by `s1 == s2` prior to reading
            // `pdata_ptr` (which is arena-pinned in `HleHostState::unwind_arena`).
            let dyn_count = unsafe {
                let m = &*self.mod_mirror.get();
                let mc = ptr::read_volatile(&m.mod_count).min(MAX_SIGNAL_MODULES);
                for slot in m.modules.iter().take(mc) {
                    let entry = ptr::read_volatile(slot);
                    if entry.contains(control_pc) && !entry.pdata_ptr.is_null() && entry.pdata_len > 0 {
                        let rel = control_pc.saturating_sub(entry.base);
                        if let Ok(rel_u32) = u32::try_from(rel) {
                            static_match = Some((
                                entry.base,
                                entry.mapped_len,
                                entry.pdata_ptr,
                                entry.pdata_len,
                                rel_u32,
                            ));
                            break;
                        }
                    }
                }
                let dc = ptr::read_volatile(&m.dyn_count).min(MAX_SIGNAL_DYN_TABLES);
                for (dst, src) in dyn_snap.iter_mut().take(dc).zip(m.dyn_tables.iter()) {
                    *dst = ptr::read_volatile(src);
                }
                dc
            };
            std::sync::atomic::fence(Ordering::Acquire);
            if self.mod_seq.load(Ordering::Acquire) != s1 {
                continue;
            }
            if let Some((base, mapped_len, pdata_ptr, pdata_len, rel_u32)) = static_match {
                // SAFETY: `pdata_ptr` points into an arena-pinned `Arc<[RuntimeFunction]>` of
                // length `pdata_len` that outlives `GuestTrapBridgeGuard`.
                let slice = unsafe { std::slice::from_raw_parts(pdata_ptr, pdata_len) };
                if let Some((idx, &rf)) = find_runtime_function_signal_safe(slice, rel_u32) {
                    // SAFETY: `idx < pdata_len`.
                    let rf_ptr = unsafe { pdata_ptr.add(idx) };
                    return Some((base, Some(mapped_len), rf_ptr, rf));
                }
            }
            // Scan ALL matching dynamic tables (most-recently registered first) so a lower-base
            // or same-base dynamic table never shadows an earlier table covering `control_pc`.
            for entry in dyn_snap.iter().take(dyn_count).rev() {
                if control_pc < entry.base || entry.pdata_ptr.is_null() || entry.pdata_len == 0 {
                    continue;
                }
                let Ok(rel_u32) = u32::try_from(control_pc.saturating_sub(entry.base)) else {
                    continue;
                };
                // SAFETY: `entry.pdata_ptr` points into arena-pinned `unwind_arena` storage.
                let slice = unsafe { std::slice::from_raw_parts(entry.pdata_ptr, entry.pdata_len) };
                if let Some((idx, &rf)) = find_runtime_function_signal_safe(slice, rel_u32) {
                    // SAFETY: `idx < entry.pdata_len`.
                    let rf_ptr = unsafe { entry.pdata_ptr.add(idx) };
                    return Some((entry.base, None, rf_ptr, rf));
                }
            }
            return None;
        }
        None
    }
}

fn find_runtime_function_signal_safe(
    slice: &[RuntimeFunction],
    rel_pc: u32,
) -> Option<(usize, &RuntimeFunction)> {
    let idx = slice.partition_point(|rf| rf.begin_rva <= rel_pc);
    if idx > 0 {
        let cand = &slice[idx - 1];
        if rel_pc >= cand.begin_rva && rel_pc < cand.end_rva {
            return Some((idx - 1, cand));
        }
    }
    slice
        .iter()
        .enumerate()
        .find(|(_, rf)| rel_pc >= rf.begin_rva && rel_pc < rf.end_rva)
}

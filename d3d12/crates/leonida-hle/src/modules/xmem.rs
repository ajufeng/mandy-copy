//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, ERROR_NO_SYSTEM_RESOURCES, ERROR_NOT_ENOUGH_MEMORY,
    ERROR_NOT_ENOUGH_QUOTA, ERROR_OUTOFMEMORY, HANDLE, INVALID_HANDLE_VALUE, SetLastError,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_DECOMMIT, MEM_EXTENDED_PARAMETER, MEM_FREE,
    MEM_IMAGE, MEM_MAPPED, MEM_PRESERVE_PLACEHOLDER, MEM_PRIVATE, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION,
    MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3, MemExtendedParameterAddressRequirements,
    PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT, SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc,
    VirtualAlloc2, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use leonida_gpu::title_range;

use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// The console's GPU access bits of a protection (`PAGE_GRAPHICS_NOACCESS` 0x800, `_READONLY`
/// 0x1000, `_READWRITE` 0x2000, `_EXECUTE` 0x4000, `_EXECUTE_READ` 0x8000, `_EXECUTE_READWRITE`
/// 0x10000), and of them those that let it write.
const GPU_ACCESS: u32 = 0x800 | 0x1000 | 0x2000 | 0x4000 | 0x8000 | 0x1_0000;
const GPU_WRITES: u32 = 0x2000 | 0x1_0000;

/// Whether the console's protection `protect` has the GPU reach the memory without writing it.
fn gpu_read_only(protect: u32) -> bool {
    protect & GPU_ACCESS != 0 && protect & GPU_WRITES == 0
}
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The held range a request is placed in: the 32-bit window ([`title_range::keep`], 2-4 GiB) for
/// a request at an address below 4 GiB, or with none and the 32-bit flag; else the title's range.
fn range_for(base: *mut c_void, flags: u64) -> &'static Mutex<Option<title_range::Range>> {
    if !base.is_null() {
        title_range::kept_at(base as usize)
    } else if flags & ADDRESS_32BIT != 0 {
        title_range::low_kept()
    } else {
        title_range::kept()
    }
}

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory (the window of 2-4 GiB first, [`range_for`]; the rest of the low 4 GiB is the
/// last resort); else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

/// [`XMemVirtualAlloc`]'s reservation (`kind` as the host takes it) in the title's range
/// ([`title_range`]), where shaders reach memory by address: one at an address of our choice
/// whose bounds take in the range, the lowest place first (or the highest, with
/// `MEM_TOP_DOWN`), or one at an address the range holds. `None`: not the range's, or not
/// placed in it (said in the log); the host is asked as before.
fn in_title_range(
    range: &Mutex<Option<title_range::Range>>,
    base: *mut c_void,
    size: usize,
    kind: u32,
    protect: u32,
    requirements: &MEM_ADDRESS_REQUIREMENTS,
) -> Option<*mut c_void> {
    const MEM_TOP_DOWN: u32 = 0x10_0000;
    if kind & MEM_RESERVE == 0 {
        return None;
    }
    let at = if base.is_null() {
        title_range::Where::Anywhere {
            lowest: requirements.LowestStartingAddress as usize,
            highest: requirements.HighestEndingAddress as usize,
            top_down: kind & MEM_TOP_DOWN != 0,
        }
    } else {
        title_range::Where::At(base as usize)
    };
    let placed = title_range::place(range, size, requirements.Alignment, at, |from, to| {
        let mut within = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: from as *mut c_void,
            HighestEndingAddress: (to - 1) as *mut c_void,
            Alignment: requirements.Alignment,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut within).cast();
        let constrained = base.is_null();
        // SAFETY: the title's own request, at its address or within [from, to); the parameter
        // points at `within`, which outlives the call.
        let at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                base,
                size,
                kind,
                protect,
                if constrained { &mut parameter } else { std::ptr::null_mut() },
                constrained.into(),
            )
        };
        at as usize
    });
    match placed {
        Ok(at) => Some(at as *mut c_void),
        Err(title_range::Miss::NotOurs) => None,
        // Refused at its own address for itself: the host would only meet the range there
        // again. Its own error is the last one, said as before.
        Err(title_range::Miss::Refused) if !base.is_null() => Some(std::ptr::null_mut()),
        Err(miss) => {
            static MISSED: AtomicU64 = AtomicU64::new(0);
            let n = MISSED.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                let low = requirements.HighestEndingAddress as usize <= u32::MAX as usize;
                tracing::warn!(
                    size,
                    times = n,
                    ?miss,
                    "XMemVirtualAlloc: not placed in {}; asked of the host, {}",
                    if low { "the 32-bit window (2-4 GiB)" } else { "the title's range" },
                    if low {
                        "anywhere below 4 GiB (the console never gives a 32-bit request less than 2 GiB)"
                    } else {
                        "perhaps above 2^37 where shaders do not reach it"
                    }
                );
            }
            None
        }
    }
}

/// `LEONIDA_HEAP_TWIN=1` with the known build's heap (`leonida_gpu::heap_twin_wanted`): the title's
/// graphics heap (one 32-bit reservation of 64 KiB pages, split later into five parts, each given physical
/// pages) is plain private memory below 4 GiB, committed at once and watched by the kernel for writes. The
/// title's splits and page mappings in it do nothing, and the physical pages it gives for it stay unused
/// (`leonida-gpu`'s `heap_twin` names the risks). After Darner's private heap (GPL-3.0-or-later). Without
/// the switch nothing here runs.
///
/// The heap's range, `[start, end)` (end 0: none).
static PRIVATE_HEAP: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

/// Whether `[at, at + len)` lies in the private heap ([`PRIVATE_HEAP`]).
fn in_private_heap(at: usize, len: usize) -> bool {
    let end = PRIVATE_HEAP[1].load(Ordering::Relaxed);
    end != 0 && at >= PRIVATE_HEAP[0].load(Ordering::Relaxed) && at.saturating_add(len) <= end
}

/// [`PRIVATE_HEAP`] made: `size` bytes below 4 GiB (`None`: refused, the heap is reserved as always).
fn private_heap(size: usize) -> Option<usize> {
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: 0x1_0000 as *mut c_void,
        HighestEndingAddress: u32::MAX as usize as *mut c_void,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a new allocation; the parameter points at `requirements`, which outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            size,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
            &mut parameter,
            1,
        )
    } as usize;
    if at == 0 {
        tracing::warn!(
            size,
            error = %std::io::Error::last_os_error(),
            "the title's graphics heap as private memory refused: reserved as always (LEONIDA_HEAP_TWIN)"
        );
        return None;
    }
    PRIVATE_HEAP[0].store(at, Ordering::Relaxed);
    PRIVATE_HEAP[1].store(at + size, Ordering::Relaxed);
    leonida_gpu::title_memory_allocated(at, size);
    leonida_gpu::title_heap_private(at, size);
    tracing::info!(
        at = format_args!("{at:#x}"),
        mb = size >> 20,
        "the title's graphics heap is private memory the kernel watches for writes (LEONIDA_HEAP_TWIN)"
    );
    Some(at)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    // The title's graphics heap as private memory ([`private_heap`]; only with `LEONIDA_HEAP_TWIN=1` and
    // the known build's heap).
    if base.is_null()
        && flags & ADDRESS_32BIT != 0
        && leonida_gpu::heap_twin_wanted(kind, size)
        && let Some(at) = private_heap(size)
    {
        note_protection(protect, kind, flags, at, size);
        return at as *mut c_void;
    }
    // One of its parts asked for at its place: the private memory is there already, whatever the kind
    // (what the title asks of the part is said as for a placeholder's part, nothing is made).
    if !base.is_null() && kind & MEM_REPLACE_PLACEHOLDER != 0 && in_private_heap(base as usize, size) {
        note_protection(protect, kind, flags, base as usize, size);
        if protect & 0x400 != 0 {
            leonida_gpu::title_memory_write_combined(base as usize, size);
        }
        if gpu_read_only(protect) {
            leonida_gpu::title_memory_gpu_read_only(base as usize, size);
        }
        return base;
    }
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let asked = protect;
    let two_mib_commit = kind & MEM_COMMIT != 0 && kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M;
    let mut host_error = 0;
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one. (What the title asks of
            // the part is said all the same: the five parts of its 32-bit graphics heap,
            // which carry most of the bytes sent up and fetched a frame, come this way.)
            note_protection(asked, kind, flags, base as usize, size);
            if !base.is_null() && asked & 0x400 != 0 {
                leonida_gpu::title_memory_write_combined(base as usize, size);
            }
            if !base.is_null() && gpu_read_only(asked) {
                leonida_gpu::title_memory_gpu_read_only(base as usize, size);
            }
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`leonida_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // Leonida: in the title's range where it is held (`LEONIDA_TITLE_RANGE`), the lowest place
    // first as the host placed it when nothing else took those addresses (the highest with
    // `MEM_TOP_DOWN`, which the title does not ask for).
    let held = in_title_range(range_for(base, flags), base, size, kind, protect, &requirements);
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let at = held.unwrap_or_else(|| unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                &mut parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    });
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        host_error = error.raw_os_error().unwrap_or(0) as u32;
        if kind & MEM_COMMIT != 0 {
            commit_refused(size, "virtual memory", error);
        } else {
            // An address range that is refused (ERROR_NOT_ENOUGH_MEMORY) holds no aligned free run
            // of `size`: say how large the largest one is, to tell a fragmented range from a full one.
            let largest = constrained.then(|| largest_free_in(lowest, highest));
            tracing::warn!(
                size,
                alignment = requirements.Alignment,
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                lowest = format_args!("{lowest:#x}"),
                highest = format_args!("{highest:#x}"),
                largest_free = format_args!("{largest:x?}"),
                %error,
                "XMemVirtualAlloc refused"
            );
            // In the low 4 GiB, past what the 32-bit window held (#3337): what fills it, once.
            if constrained && flags & ADDRESS_32BIT != 0 {
                log_low_window_once(lowest, highest);
            }
        }
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    if !at.is_null() && !placeholder {
        leonida_gpu::title_memory_allocated(at as usize, size);
    }
    // Write-combined (the console's 0x400): memory the title's CPU writes and
    // does not read (`LEONIDA_WC_NO_BACK`; trustno1-coder/VIctory-NVIDIA
    // 50c15a1, GPL-3.0).
    if !at.is_null() && asked & 0x400 != 0 {
        leonida_gpu::title_memory_write_combined(at as usize, size);
    }
    // Leonida: memory the console has the GPU read only, where no shader writes
    // (`LEONIDA_GPU_READ_ONLY_NO_BACK`).
    if !at.is_null() && gpu_read_only(asked) {
        leonida_gpu::title_memory_gpu_read_only(at as usize, size);
    }
    // (Grand Theft Auto VI asks for its 32-bit heap with kind 0x42000,
    // without the 64 KiB page bits: not `placeholder` above, though the host
    // makes a placeholder of it all the same.)
    if !at.is_null() && constrained && kind & MEM_COMMIT == 0 && flags & ADDRESS_32BIT != 0 {
        LOW_RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).push((at as usize, size));
    }
    note_protection(asked, kind, flags, at as usize, size);
    if at.is_null() && fallback_error_on() {
        // The host's error, kept (the logging above asked the host for more and can change it),
        // and for a refused commit of 2 MiB pages the one that makes the title retry.
        let code = if two_mib_commit { two_mib_commit_error(host_error) } else { host_error };
        if code != host_error {
            tracing::debug!(host_error, code, size, "XMemVirtualAlloc: a 2 MiB commit refused, the title is told the error that makes it retry with 64 KiB pages");
        }
        // SAFETY: plain thread state, set last so nothing above changes it.
        unsafe { SetLastError(code) };
    }
    if !at.is_null() && kind & MEM_COMMIT != 0 {
        if let Some(memory) = counting() {
            memory.commit(at as usize, size);
        }
    }
    at
}

/// The error a refused commit of 2 MiB pages is told with. The console's allocator falls back
/// from 2 MiB to 64 KiB pages and tries again on "not enough system resources" or "commitment
/// limit"; any other code (the host's "not enough memory", 8, say) is a failed allocation to it,
/// which ends as the title's 0x8007000E. Codes of memory that ran out become the first; the
/// others (a bad parameter, access denied) are not that and stay.
fn two_mib_commit_error(host: u32) -> u32 {
    match host {
        ERROR_NOT_ENOUGH_MEMORY | ERROR_OUTOFMEMORY | ERROR_NOT_ENOUGH_QUOTA => ERROR_NO_SYSTEM_RESOURCES,
        other => other,
    }
}

/// Whether a refused commit of 2 MiB pages is told with the error that makes the title retry with
/// 64 KiB pages (`LEONIDA_XMEM_FALLBACK_ERROR=0`: the host's own error, as before).
fn fallback_error_on() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("LEONIDA_XMEM_FALLBACK_ERROR").is_none_or(|v| v != "0"));
    *ON
}

/// The largest run of free address space inside `lowest..=highest` among `regions` (base, size,
/// free), in address order, as `(base, size)`; `None` with no free run. Regions are clamped to the
/// bounds and free neighbours join.
fn largest_free_run(
    regions: impl Iterator<Item = (usize, usize, bool)>,
    lowest: usize,
    highest: usize,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    let mut run: Option<(usize, usize)> = None; // (start, end exclusive)
    for (base, size, free) in regions {
        let start = base.max(lowest);
        let end = base.saturating_add(size).min(highest.saturating_add(1));
        if !free || start >= end {
            run = None;
            continue;
        }
        let from = match run {
            Some((from, last)) if last == start => from,
            _ => start,
        };
        run = Some((from, end));
        if best.is_none_or(|(_, len)| end - from > len) {
            best = Some((from, end - from));
        }
    }
    best
}

/// [`largest_free_run`] over the host's regions in `lowest..=highest` ([`host_regions`]).
fn largest_free_in(lowest: usize, highest: usize) -> Option<(usize, usize)> {
    let regions = host_regions(lowest, highest).map(|r| (r.base, r.size, r.state == MEM_FREE));
    largest_free_run(regions, lowest, highest)
}

/// One region of the host's address space as `VirtualQuery` gives it: base, size, the base of
/// the allocation it is part of, state (`MEM_FREE`, `MEM_RESERVE`, `MEM_COMMIT`) and type
/// (`MEM_IMAGE`, `MEM_MAPPED`, `MEM_PRIVATE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Region {
    base: usize,
    size: usize,
    allocation: usize,
    state: u32,
    kind: u32,
}

/// The host's regions from `lowest` to past `highest` (`VirtualQueryEx`, at most `MAX_REGIONS` of
/// them: the walk is for a refusal's log, not a hot path).
fn host_regions(lowest: usize, highest: usize) -> impl Iterator<Item = Region> {
    const MAX_REGIONS: usize = 1 << 16;
    let mut next = Some(lowest);
    std::iter::from_fn(move || {
        let at = next.filter(|&at| at <= highest)?;
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: the buffer and size describe a writable MEMORY_BASIC_INFORMATION.
        let got = unsafe {
            VirtualQueryEx(
                GetCurrentProcess(),
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 {
            next = None;
            return None;
        }
        let base = info.BaseAddress as usize;
        next = base.checked_add(info.RegionSize);
        Some(Region {
            base,
            size: info.RegionSize,
            allocation: info.AllocationBase as usize,
            state: info.State,
            kind: info.Type,
        })
    })
    .take(MAX_REGIONS)
}

/// An allocation that takes room in a window: the base of the allocation, its part inside the
/// window, how much of that is committed, and its type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Taken {
    allocation: usize,
    base: usize,
    size: usize,
    committed: usize,
    kind: u32,
}

/// What fills `lowest..=highest`: its free runs (neighbours joined) and its allocations (the
/// neighbouring regions of one allocation joined), each clamped to the bounds, in address order.
fn window_map(
    regions: impl Iterator<Item = Region>,
    lowest: usize,
    highest: usize,
) -> (Vec<(usize, usize)>, Vec<Taken>) {
    let mut free: Vec<(usize, usize)> = Vec::new();
    let mut taken: Vec<Taken> = Vec::new();
    // Whether the last region kept was free (its run may grow) or taken (its allocation may).
    let mut last_free = None;
    for r in regions {
        let start = r.base.max(lowest);
        let end = r.base.saturating_add(r.size).min(highest.saturating_add(1));
        if start >= end {
            continue;
        }
        let len = end - start;
        if r.state == MEM_FREE {
            match free.last_mut() {
                Some((base, size)) if last_free == Some(true) && *base + *size == start => {
                    *size += len;
                }
                _ => free.push((start, len)),
            }
            last_free = Some(true);
        } else {
            let committed = if r.state == MEM_COMMIT { len } else { 0 };
            match taken.last_mut() {
                Some(t)
                    if last_free == Some(false)
                        && t.allocation == r.allocation
                        && t.base + t.size == start =>
                {
                    t.size += len;
                    t.committed += committed;
                }
                _ => taken.push(Taken {
                    allocation: r.allocation,
                    base: start,
                    size: len,
                    committed,
                    kind: r.kind,
                }),
            }
            last_free = Some(false);
        }
    }
    (free, taken)
}

/// The `n` largest of `items` by `size`, largest first (the lower address first among equals,
/// as `items` are in address order).
fn largest<T: Copy>(items: &[T], n: usize, size: impl Fn(&T) -> usize) -> Vec<T> {
    let mut v = items.to_vec();
    v.sort_by_key(|t| std::cmp::Reverse(size(t)));
    v.truncate(n);
    v
}

/// The name of a type of memory, as the log says it.
fn kind_name(kind: u32) -> &'static str {
    match kind {
        MEM_IMAGE => "image",
        MEM_MAPPED => "mapped",
        MEM_PRIVATE => "private",
        _ => "?",
    }
}

/// The log's lines for a window's map: the `n` largest free runs, then the `n` largest
/// allocations with who holds them (`owner`: a module's file name, the title's own, or none).
fn window_report(
    free: &[(usize, usize)],
    taken: &[Taken],
    n: usize,
    owner: impl Fn(&Taken) -> Option<String>,
) -> Vec<String> {
    let mib = |bytes: usize| bytes as f64 / MIB as f64;
    let mut lines = Vec::new();
    for (base, size) in largest(free, n, |r| r.1) {
        lines.push(format!("free  {base:#011x} {:>9.1} MiB", mib(size)));
    }
    for t in largest(taken, n, |t| t.size) {
        lines.push(format!(
            "taken {:#011x} {:>9.1} MiB, {:.1} MiB committed, {} {}",
            t.base,
            mib(t.size),
            mib(t.committed),
            kind_name(t.kind),
            owner(&t).as_deref().unwrap_or("-"),
        ));
    }
    lines
}

/// The file name of the module or file mapped at `at` (`GetMappedFileNameW`; the name only, not
/// its folders).
fn mapped_file_name(at: usize) -> Option<String> {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    let mut name = [0u16; 512];
    // SAFETY: the buffer and its length in characters describe `name`.
    let len = unsafe {
        K32GetMappedFileNameW(
            GetCurrentProcess(),
            at as *const c_void,
            name.as_mut_ptr(),
            name.len() as u32,
        )
    } as usize;
    let path = String::from_utf16_lossy(&name[..len.min(name.len())]);
    let file = path.rsplit('\\').next()?;
    (!file.is_empty()).then(|| file.to_owned())
}

/// Says once in the log what fills the low window `lowest..=highest` when the title's 32-bit
/// reservation there is refused (#3337: 185 MB refused with a 27.8 MiB free run left, on an
/// RX 7800 XT, then the title stopped): its largest free runs and allocations, with committed
/// bytes, type and owner (a module's file name, or the title's own 32-bit reservations). Only addresses,
/// sizes and module names of this process. (After VIctory-SandBar's log of what lies around a
/// heap that did not land, SandBar-developer/VIctory-SandBar c05de7d, GPL-3.0.)
fn log_low_window_once(lowest: usize, highest: usize) {
    const SHOWN: usize = 32;
    static DONE: std::sync::Once = std::sync::Once::new();
    DONE.call_once(|| {
        let (free, taken) = window_map(host_regions(lowest, highest), lowest, highest);
        let title = LOW_RESERVATIONS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        // An image is named by its file first: a 32-bit reservation the title gave back may since
        // hold a library (nothing leaves `LOW_RESERVATIONS`).
        let owner = |t: &Taken| {
            if t.kind == MEM_IMAGE || t.kind == MEM_MAPPED {
                mapped_file_name(t.base)
            } else if title
                .iter()
                .any(|&(at, size)| t.base.wrapping_sub(at) < size)
            {
                Some("title's 32-bit reservation".to_owned())
            } else {
                None
            }
        };
        tracing::warn!(
            lowest = format_args!("{lowest:#x}"),
            highest = format_args!("{highest:#x}"),
            free_mb = free.iter().map(|r| r.1).sum::<usize>() >> 20,
            free_runs = free.len(),
            taken_mb = taken.iter().map(|t| t.size).sum::<usize>() >> 20,
            allocations = taken.len(),
            "the title's low window when its 32-bit reservation was refused (its largest {SHOWN} \
             free runs and allocations follow; said once)"
        );
        for line in window_report(&free, &taken, SHOWN, owner) {
            tracing::warn!("low window: {line}");
        }
    });
}

/// What the title asks its memory to be (the console's protection, with the
/// bits that say how each processor reaches it: 0x200 uncached, 0x400
/// write-combined, 0x800 and on the GPU's): said for the 1st, 2nd, 4th.. time of
/// each, with how much so far. (For placing it: memory the CPU reaches
/// uncached or write-combined is memory it does not read.)
fn note_protection(protect: u32, kind: u32, flags: u64, at: usize, size: usize) {
    type Seen = std::collections::HashMap<(u32, u32, u64), (u64, usize)>;
    static SEEN: std::sync::Mutex<Option<Seen>> = std::sync::Mutex::new(None);
    let (n, bytes) = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let e = seen.get_or_insert_with(Default::default).entry((protect, kind, flags)).or_default();
        *e = (e.0 + 1, e.1 + size);
        *e
    };
    if n.is_power_of_two() {
        tracing::info!(
            "title memory asked for as protection {protect:#x}, kind {kind:#x}, flags {flags:#x}: {n} times, {} MB, last {at:#x}+{size:#x}",
            bytes >> 20
        );
    }
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        tracing::warn!(size, "XMemAllocDefault: the host heap is out of memory");
        return block.cast();
    }
    if let Some(memory) = counting() {
        memory.heap_taken(layout.size());
    }
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            // A whole reservation: what the GPU side noted of it (guards, clean and absent
            // blocks, views) goes first, as for the title's own `VirtualFree`, or it would be
            // taken for true of the next memory at the address. (After ZigZagBoi1/ScarlettPort
            // 745d6f3, as voidopcode/vilocity ed024d5 has it; GPL-3.0.)
            leonida_gpu::title_memory_freed(address as usize, 0);
            if let Some(memory) = counting() {
                memory.remove(address as usize, allocation_extent(address as usize));
            }
            if VirtualFree(address, 0, MEM_RELEASE) != 0 {
                title_range::freed(title_range::kept_at(address as usize), address as usize);
            }
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        if let Some(memory) = counting() {
            memory.heap_freed(size);
        }
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

struct Section {
    handle: HANDLE,
    pages: usize,
    /// A view of the whole section, kept ([`Section::window`]); 0 if the
    /// host gave none.
    window: std::sync::OnceLock<usize>,
    /// A bit per page: committed, as far as [`Section::window`] asked.
    committed: Box<[std::sync::atomic::AtomicU64]>,
}

impl Section {
    /// Where bytes of `n` pages from page `index` on can be written,
    /// whether or not the pages are mapped anywhere, committed.
    ///
    /// Every DirectStorage write mapped a view of its pages, committed it,
    /// faulted each of its 4 KiB pages in and unmapped it again, all of it
    /// under the process's one address-space lock, with 24 workers, the
    /// title's own mapping calls (about 100,000 views of one page) and our
    /// guards asking for the same lock. One view of the section, kept,
    /// costs that once per page.
    /// `LEONIDA_SECTION_WINDOW=0`: a view for each write, as before.
    fn window(&self, index: usize, n: usize) -> Option<usize> {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        static ON: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("LEONIDA_SECTION_WINDOW").is_none_or(|v| v != "0"));
        if !*ON || index + n > self.pages {
            return None;
        }
        let base = *self.window.get_or_init(|| {
            // SAFETY: the whole of a section we own.
            unsafe { MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, self.pages * PAGE) }.Value as usize
        });
        if base == 0 {
            return None;
        }
        let missing = |page: usize| self.committed[page / 64].load(Ordering::Acquire) >> (page % 64) & 1 == 0;
        let mut page = index;
        while page < index + n {
            if !missing(page) {
                page += 1;
                continue;
            }
            let run = (page..index + n).take_while(|&p| missing(p)).count();
            if run == 0 {
                continue; // another worker committed it meanwhile
            }
            if !commit(base + page * PAGE, run * PAGE) {
                return None;
            }
            for p in page..page + run {
                self.committed[p / 64].fetch_or(1 << (p % 64), Ordering::AcqRel);
            }
            page += run;
        }
        Some(base + index * PAGE)
    }
}

impl Section {
    /// Commits the pages from `index` on that a view at `base` shows, unless
    /// all of them are ([`lean`]): committed for one view is for all.
    fn commit_shown(&self, index: usize, base: usize, len: usize) -> bool {
        use std::sync::atomic::Ordering;
        let pages = index..(index + len / PAGE).min(self.pages);
        let bit = |p: usize| (&self.committed[p / 64], 1 << (p % 64));
        let done = || {
            pages.clone().all(|p| {
                let (word, bit) = bit(p);
                word.load(Ordering::Acquire) & bit != 0
            })
        };
        if lean() && done() {
            return true;
        }
        if !counted(Call::Commit, || commit(base, len)) {
            return false;
        }
        for p in pages {
            let (word, bit) = bit(p);
            word.fetch_or(bit, Ordering::AcqRel);
        }
        true
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if let Some(&base) = self.window.get()
            && base != 0
        {
            // SAFETY: our view; whoever writes through it holds the section.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: base as *mut c_void,
                })
            };
        }
        leonida_gpu::title_memory_section_gone(self.handle as usize);
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.handle) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Placeholders that are some view's own, left by its unmapping: address
    /// and length. The title may have joined one with others since.
    holes: HashMap<usize, usize>,
}

impl Physical {
    /// What the page at `at` shows.
    fn slice_at(&self, at: usize) -> Option<Slice> {
        self.views
            .range(..=at)
            .next_back()
            .filter(|(base, (size, _))| at < *base + size)
            .map(|(base, (_, s))| Slice {
                index: s.index + (at - base) / PAGE,
                section: s.section.clone(),
            })
    }
}

/// The title's pages by number.
struct Pages {
    next_page: usize,
    pages: HashMap<usize, Slice>,
}

/// Where the title sees its pages: [`Physical::views`] the other way.
/// Locked apart from them, and only for a moment ([`PAGES`]).
#[derive(Default)]
struct Shown {
    /// The addresses that show a page, by the page's section and index.
    /// Views of more than [`SHORT`] pages are in `long`.
    pages: HashMap<(usize, usize), Vec<usize>>,
    /// Address, bytes, section, first page.
    long: Vec<(usize, usize, usize, usize)>,
}

/// Pages of a view noted page by page in [`Shown::pages`].
const SHORT: usize = 64;

/// Taken after [`PHYSICAL`] where both are.
static SHOWN: LazyLock<RwLock<Shown>> = LazyLock::new(Default::default);

fn shown_mut() -> RwLockWriteGuard<'static, Shown> {
    SHOWN.write().unwrap_or_else(|e| e.into_inner())
}

impl Shown {
    fn note(&mut self, base: usize, len: usize, slice: &Slice) {
        let section = Arc::as_ptr(&slice.section) as usize;
        if len / PAGE > SHORT {
            self.long.push((base, len, section, slice.index));
            return;
        }
        for k in 0..len / PAGE {
            self.pages.entry((section, slice.index + k)).or_default().push(base + k * PAGE);
        }
    }

    fn forget(&mut self, base: usize, len: usize, slice: &Slice) {
        if len / PAGE > SHORT {
            self.long.retain(|view| view.0 != base);
            return;
        }
        let section = Arc::as_ptr(&slice.section) as usize;
        for k in 0..len / PAGE {
            let key = (section, slice.index + k);
            if let Some(at) = self.pages.get_mut(&key) {
                at.retain(|&at| at != base + k * PAGE);
                if at.is_empty() {
                    self.pages.remove(&key);
                }
            }
        }
    }

    /// Where the title sees the page at `slice`: addresses and bytes.
    fn at(&self, slice: &Slice) -> Vec<(usize, usize)> {
        let section = Arc::as_ptr(&slice.section) as usize;
        let mut out: Vec<(usize, usize)> =
            self.pages.get(&(section, slice.index)).into_iter().flatten().map(|&at| (at, PAGE)).collect();
        for &(base, len, of, index) in &self.long {
            if of == section && (index..index + len / PAGE).contains(&slice.index) {
                out.push((base + (slice.index - index) * PAGE, PAGE));
            }
        }
        out
    }
}

/// See [`pages_written`].
pub(crate) fn stream_notice() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("LEONIDA_STREAM_NOTICE").is_none_or(|v| v != "0"));
    *ON
}

/// The views, changed by the title's mapping calls; held for as long as
/// those take (the host maps, commits and unmaps under it).
static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(Default::default);

fn physical() -> MutexGuard<'static, Physical> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's pages. Apart from the views: DirectStorage looks pages up at
/// every request, from 24 workers, and used to wait there for the title's
/// mapping calls (12,000 waits of 1 to 170 ms in a load of 90 s). Written
/// only where the title allocates or frees pages. Taken after [`PHYSICAL`]
/// where both are.
static PAGES: LazyLock<RwLock<Pages>> = LazyLock::new(|| {
    RwLock::new(Pages {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        pages: HashMap::new(),
    })
});

fn page_table() -> RwLockReadGuard<'static, Pages> {
    PAGES.read().unwrap_or_else(|e| e.into_inner())
}

fn page_table_mut() -> RwLockWriteGuard<'static, Pages> {
    PAGES.write().unwrap_or_else(|e| e.into_inner())
}

/// The most pages of one section: `LEONIDA_SECTION_MB=<MiB>` makes an
/// allocation of sections of that many MiB at most (unset, 0 or not a
/// number: all its pages in one section, as before).
///
/// The title asks for its 6.1 GiB of pages in one call and maps them a
/// 64 KiB page at a time: one section with views by the hundred thousand.
/// As the projects that found it tell it, the host keeps with each section
/// the list of its views, and what moves a section's 4 KiB pages (the
/// worker that gathers large pages, trimming) walks that list for each
/// page, holding the section's lock, which every map and unmap of the
/// title's needs to add or take away a view. Their numbers, not ours:
/// vilocity, moving through the world, maps of 114 us and unmaps of 182 us
/// each, 848 ms of mapping calls a second, and in sections of 2 MiB 11 and
/// 3 us, 117 ms (as El1xr's notes give them); CGBJ, a kernel trace, 380 ms
/// of every second, per call map 53 -> 3 us and unmap 99 -> 11 us in
/// sections of 16 MiB (as OP-lite's notes give them). Here a page mapped
/// while the title streams costs 0.4 to 3 ms; whether this is why has not
/// been measured, so the switch is off until a run says.
///
/// What goes by sections sees more of them, and nothing else changes: the
/// bytes and every address are as before. A run of pages for a mapping or
/// a write ends at a section's end as it did at an allocation's
/// ([`runs`]), so a mapping of the title's over a bound is a view a
/// section, and a DirectStorage destination over one gets no window in
/// place ([`page_window`]) and is written run by run ([`write_physical`]).
/// Each section has its own whole views ([`Section::window`], and the GPU
/// side's `inplace::beside`, which looks its sections through one by
/// one), and a range over a bound is in none.
///
/// Not with renderer port 1 (`LEONIDA_PORT_CONSTANTS=1`), whose 32-bit
/// heap must be one stretch of one section ([`arrange`]), nor under Wine,
/// where a section is a sparse file with no such list.
///
/// Ported from Op-lite/OP-lite e5e7120 (`VICTORY_SECTION_PAGES`, there
/// after CGBJ's main), as Trex/Dolores' op-lite branch carries it; the
/// switch's name and unit are those of `VICTORY_SECTION_MB`
/// (trustno1-coder/VIctory-NVIDIA PR #44, a port of vilocity 0f44a1706),
/// read in kylepelham/El1xr.
fn section_pages() -> usize {
    #[cfg(test)]
    if let Some(pages) = TEST_SECTION_PAGES.get() {
        return pages;
    }
    static PAGES: LazyLock<usize> = LazyLock::new(|| {
        let pages = pages_per_section(std::env::var("LEONIDA_SECTION_MB").ok().as_deref());
        if pages == usize::MAX || on_wine() {
            return usize::MAX;
        }
        if port_on() {
            tracing::warn!(
                "LEONIDA_SECTION_MB is left out with LEONIDA_PORT_CONSTANTS=1: renderer port 1 needs its 32-bit heap in one section"
            );
            return usize::MAX;
        }
        tracing::info!(
            mb = pages * PAGE / MIB,
            "physical pages: an allocation is made of sections of at most this many MiB (LEONIDA_SECTION_MB)"
        );
        pages
    });
    *PAGES
}

/// [`section_pages`] for a value of `LEONIDA_SECTION_MB`: whole MiB.
fn pages_per_section(mb: Option<&str>) -> usize {
    match mb.and_then(|mb| mb.trim().parse::<usize>().ok()).map_or(0, |mb| mb.saturating_mul(MIB / PAGE)) {
        0 => usize::MAX,
        pages => pages,
    }
}

#[cfg(test)]
thread_local! {
    /// A test's [`section_pages`], for its thread only.
    static TEST_SECTION_PAGES: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    if n.checked_mul(PAGE).is_none_or(|size| size == 0) {
        return 0;
    }
    // Pagefile-backed sections of `n` pages in all ([`section_pages`] each
    // at most), their pages committed when first mapped or written
    // (`commit`): the title asks for 6.1 GiB at once, which a busy host
    // often cannot commit (error 1450).
    let per = section_pages().clamp(1, n);
    let mut sections: Vec<Arc<Section>> = Vec::with_capacity(n.div_ceil(per));
    for first in (0..n).step_by(per) {
        let here = per.min(n - first);
        let size = here * PAGE;
        // SAFETY: plain section creation.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                // Under Wine a committed section is a sparse file, free until
                // touched, and committing a reserved one page by page costs a
                // wineserver request each that scans every range committed so
                // far: commit it whole there.
                PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
                (size as u64 >> 32) as u32,
                size as u32,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            // (Read before the sections made so far close, with `sections`.)
            let error = std::io::Error::last_os_error();
            tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
            // SAFETY: checked non-null.
            unsafe { count.write(0) };
            return 0;
        }
        sections.push(Arc::new(Section {
            handle,
            pages: here,
            window: std::sync::OnceLock::new(),
            committed: (0..here.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        }));
    }
    tracing::debug!(
        n,
        sections = sections.len(),
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    // For the GPU side's in-place census: only a committed section can be
    // opened as a host heap.
    for section in &sections {
        leonida_gpu::title_memory_section(section.handle as usize, (section.pages * PAGE) as u64, on_wine());
    }
    let mut table = page_table_mut();
    let first = table.next_page;
    table.next_page += n * FRAMES;
    for index in 0..n {
        let slice = Slice {
            section: sections[index / per].clone(),
            index: index % per,
        };
        table.pages.insert(first + index * FRAMES, slice);
    }
    // Title memory is touched without our locks: a fault there may wait for
    // a mapping call, which takes them.
    drop(table);
    for index in 0..n {
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(first + index * FRAMES) };
    }
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    // SAFETY: the title passes `n` page numbers.
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) }.to_vec();
    let mut table = page_table_mut();
    // Dropped without the lock: the last page of a section unmaps its window.
    let gone: Vec<Slice> = numbers.iter().filter_map(|number| table.pages.remove(number)).collect();
    drop(table);
    note_freed_while_mapped(&gone);
    drop(gone);
    1
}

/// Says once in the log that the title freed physical pages that views still show (the console
/// leaves the order to the title: unmap, then free; what it does otherwise is not documented, and
/// here the views stay readable until unmapped). Not changed by saying it.
fn note_freed_while_mapped(gone: &[Slice]) {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if gone.is_empty() || SAID.load(Ordering::Relaxed) {
        return;
    }
    let mapped = pages_still_mapped(&SHOWN.read().unwrap_or_else(|e| e.into_inner()), gone);
    if mapped > 0 && !SAID.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            pages = gone.len(),
            still_mapped = mapped,
            "XMemFreePhysicalPages: pages freed while views still show them (said once; the views \
             stay readable until the title unmaps them)"
        );
    }
}

/// How many of `pages` some view still shows.
fn pages_still_mapped(shown: &Shown, pages: &[Slice]) -> usize {
    pages.iter().filter(|slice| !shown.at(slice).is_empty()).count()
}

/// A view of our own on consecutive slices of one section, committed and
/// writable, unmapped when dropped.
struct View {
    at: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

impl View {
    /// Maps `n` slices from `slice` on.
    fn map(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = unsafe {
            MapViewOfFile(
                slice.section.handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if at.Value.is_null() {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not mapped for a write");
            return None;
        }
        let view = View { at, len };
        if !commit(at.Value as usize, len) {
            tracing::warn!(error = %std::io::Error::last_os_error(), n, "physical pages not committed for a write");
            return None;
        }
        Some(view)
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the view holds `len` committed read-write bytes, ours
        // alone while `self` lives (other views of the slices only alias
        // them, as the console's do).
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(self.at) };
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let table = page_table();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let Some(slice) = table.pages.get(page) else {
            tracing::warn!(page, offset, len, "a physical page the title does not own (any more)");
            return None;
        };
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Whether the title owns every page under bytes `[offset, offset + len)`.
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    let table = page_table();
    pages
        .get(offset / PAGE..(offset + len).div_ceil(PAGE))
        .is_some_and(|pages| pages.iter().all(|page| table.pages.contains_key(page)))
}

/// Where the title sees the pages under bytes `[offset, offset + len)` now,
/// in order (for the streaming trace: whether that changed while a request
/// wrote them).
pub(crate) fn pages_shown(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let numbers = pages.get(offset / PAGE..(offset + len).div_ceil(PAGE)).unwrap_or_default();
    let slices: Vec<Slice> = {
        let table = page_table();
        numbers.iter().filter_map(|n| table.pages.get(n)).cloned().collect()
    };
    let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
    let mut at: Vec<(usize, usize)> = slices.iter().flat_map(|slice| shown.at(slice)).collect();
    at.sort_unstable();
    at
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page: each view
/// costs a map, a commit and an unmap (which flushes every core's TLB).
/// False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let k = (n * PAGE - within).min(data.len() - done);
        if let Some(at) = slice.section.window(slice.index, *n) {
            // SAFETY: committed bytes of the section's view, which `runs`
            // holds; the title's other uses of them race as on the console.
            unsafe { std::ptr::copy_nonoverlapping(data[done..].as_ptr(), (at + within) as *mut u8, k) };
        } else {
            let Some(mut view) = View::map(slice, *n) else {
                return false;
            };
            view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        }
        (within, done) = (0, done + k);
    }
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: Window,
    within: usize,
    len: usize,
}

enum Window {
    /// In the section's own view, which the section holds.
    Kept(usize, #[expect(dead_code, reason = "held for the view")] Arc<Section>),
    Own(View),
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        match &mut self.view {
            // SAFETY: committed bytes of the section's view, ours alone as
            // far as the runtime goes (other views alias them, as the
            // console's do).
            Window::Kept(at, _) => unsafe { std::slice::from_raw_parts_mut((*at + within) as *mut u8, len) },
            Window::Own(view) => &mut view.bytes()[within..within + len],
        }
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    let runs = runs(pages, offset, len)?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    let view = match slice.section.window(slice.index, *n) {
        Some(at) => Window::Kept(at, slice.section.clone()),
        None => Window::Own(View::map(slice, *n)?),
    };
    Some(PageWindow {
        view,
        within: offset % PAGE,
        len,
    })
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it. Empty if no view shows them. Byte for byte, not by
/// whole pages: the title packs several small textures into one page and
/// fills each with a request of its own.
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let slices: Vec<Option<Slice>> = {
        let table = page_table();
        touched.iter().map(|page| table.pages.get(page).cloned()).collect()
    };
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let shown = SHOWN.read().unwrap_or_else(|e| e.into_inner());
        for (i, slice) in slices.iter().enumerate() {
            let Some(slice) = slice else { continue };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            pieces.extend(shown.at(slice).into_iter().map(|(at, _)| (at + lo, hi - lo)));
        }
    }
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

/// DirectStorage has put bytes `[offset, offset + len)` of `pages` into
/// memory, through a view of our own: the GPU side is told where the title
/// sees them, so that what it copied there before they arrived (a texture
/// uploaded when its view was written holds whatever the pages held then)
/// is copied again. Call when the bytes are there.
/// `LEONIDA_STREAM_NOTICE=0`: not told; what is then done is
/// `LEONIDA_PAGE_WRITES`' to say (`leonida_gpu::title_memory_written`).
pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    if len == 0 {
        return;
    }
    for (at, bytes) in shown_at(pages, offset, len) {
        if stream_notice() {
            leonida_gpu::kernel_will_write(at, bytes);
        } else {
            leonida_gpu::title_memory_written(at, bytes, true);
        }
    }
}

/// What the title's mapping calls cost since the last asking, for the
/// streaming log, counted only while that log is on: calls, pages,
/// milliseconds in all, the longest one's and waiting for the lock; the same
/// of the GPU's page-mapping copies ([`map_alias`]; calls and milliseconds);
/// and by system call (unmap, split, map, commit) how many and their
/// milliseconds.
static MAPPING: [std::sync::atomic::AtomicU64; 15] = [const { std::sync::atomic::AtomicU64::new(0) }; 15];

pub(crate) fn map_costs() -> Option<String> {
    let n: [u64; 15] = std::array::from_fn(|i| MAPPING[i].swap(0, Ordering::Relaxed));
    let time = |i: usize| matches!(i, 2 | 3 | 4 | 6 | 8 | 10 | 12 | 14);
    (n[0] + n[5] > 0).then(|| {
        let all: Vec<String> = n
            .iter()
            .enumerate()
            .map(|(i, &n)| if time(i) { n / 1_000_000 } else { n })
            .map(|n| n.to_string())
            .collect();
        all.join("\t")
    })
}

/// The system calls that change a mapping, as [`MAPPING`] counts them.
#[derive(Clone, Copy)]
enum Call {
    Unmap = 7,
    Split = 9,
    Map = 11,
    Commit = 13,
}

/// Runs `f`, a system call, and counts it while the streaming log is on.
fn counted<T>(call: Call, f: impl FnOnce() -> T) -> T {
    if !super::dstorage::stream_log::on() {
        return f();
    }
    let started = std::time::Instant::now();
    let done = f();
    MAPPING[call as usize].fetch_add(1, Ordering::Relaxed);
    MAPPING[call as usize + 1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    done
}

/// Counts a mapping call when dropped.
struct Costed {
    started: std::time::Instant,
    /// `None`: a copy of mappings.
    pages: Option<usize>,
    waited: u64,
}

impl Costed {
    fn begin(pages: Option<usize>) -> Option<Costed> {
        super::dstorage::stream_log::on().then(|| Costed { started: std::time::Instant::now(), pages, waited: 0 })
    }
}

impl Drop for Costed {
    fn drop(&mut self) {
        let ns = self.started.elapsed().as_nanos() as u64;
        let Some(pages) = self.pages else {
            MAPPING[5].fetch_add(1, Ordering::Relaxed);
            MAPPING[6].fetch_add(ns, Ordering::Relaxed);
            return;
        };
        for (i, n) in [1, pages as u64, ns].into_iter().enumerate() {
            MAPPING[i].fetch_add(n, Ordering::Relaxed);
        }
        MAPPING[3].fetch_max(ns, Ordering::Relaxed);
        MAPPING[4].fetch_add(self.waited, Ordering::Relaxed);
    }
}

/// Whether a mapping change asks the host only for what it needs: no split
/// of a placeholder that is already the view's own, no commit of section
/// pages that are committed (`LEONIDA_MAP_LEAN=0`: both every time, as
/// before).
///
/// All of the title's streaming goes through one thread, which maps the
/// pages of a batch and then submits it. Each call waits for the process's
/// one address-space lock, behind the guards' and the driver's: 200 to 400
/// us a page in the world against 10 in a menu, 2 to 4 s of every 5 s of
/// that thread (runs stream-1 and -2; all six stacks taken of it in the
/// opening were in these calls), so that models came as fast as their pages
/// could be mapped. A page took up to four calls (unmap, split, map,
/// commit), twice: the title maps a page into its pool and then has the GPU
/// map it into its tiled heap.
fn lean() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("LEONIDA_MAP_LEAN").is_none_or(|v| v != "0"));
    *ON
}

/// The title's streaming thread runs below normal priority, as do sixteen
/// workers of ours when pipelines are made; on the console nothing else
/// wants its core. Called where that thread maps and submits: lifts a
/// thread that is below normal to above it (`LEONIDA_STREAM_PRIORITY=0`:
/// left as the title set it).
pub(crate) fn lift_thread() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("LEONIDA_STREAM_PRIORITY").is_none_or(|v| v != "0"));
    if !*ON {
        return;
    }
    // SAFETY: plain calls on this thread.
    unsafe {
        let thread = GetCurrentThread();
        if matches!(GetThreadPriority(thread), -2..0) {
            SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
}

/// Renderer port 1 (`LEONIDA_PORT_CONSTANTS=1`; the GPU side's half is
/// `leonida_gpu`'s `port`): read here for xmem's part, [`arrange`].
fn port_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("LEONIDA_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1"));
    *ON
}

/// The title's reservations of 32-bit graphics memory made without a commit: base and bytes (one,
/// of 185 MB, in Grand Theft Auto VI). At the reservation they are one placeholder of no page
/// size (kind 0x42000); the title splits them and replaces the parts with 64 KiB pages later.
static LOW_RESERVATIONS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Pages given another place in their section so far by [`arrange`], and
/// the times it found a page that was not fresh.
static ARRANGED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Before `pages` are mapped at `base`: if `base` lies in a 32-bit graphics
/// reservation ([`LOW_RESERVATIONS`]) whose pages are all one section of
/// the same size, the page numbers are given the slices of that section in
/// the reservation's address order (each page at its offset in the
/// reservation), so that the reservation becomes one stretch of the section
/// and the GPU side can open it as one heap.
///
/// Grand Theft Auto VI takes all the pages of its 185 MB heap in one call
/// and maps its five pieces in another order than their addresses (run
/// port1-1: "Scattered"). Only fresh slices are exchanged: never mapped,
/// never written (no commit bit), so every page still reads as zeros and
/// which slice a number names is not observable by the title.
fn arrange(base: usize, pages: &[usize]) {
    let Some((first, bytes)) = LOW_RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .find(|&(at, len)| at <= base && base + pages.len() * PAGE <= at + len)
    else {
        return;
    };
    let mut table = page_table_mut();
    let Some(section) = pages.first().and_then(|p| table.pages.get(p)).map(|s| s.section.clone()) else {
        return;
    };
    if section.pages * PAGE < bytes
        || !pages.iter().all(|p| table.pages.get(p).is_some_and(|s| Arc::ptr_eq(&s.section, &section)))
    {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::warn!(
                at = format_args!("{base:#x}"),
                pages = pages.len(),
                section_pages = section.pages,
                reservation = bytes / PAGE,
                "renderer port 1: pages mapped into the 32-bit heap are not of one section as big as it: left where they are"
            );
        }
        return;
    }
    let fresh = |index: usize| section.committed[index / 64].load(Ordering::Acquire) >> (index % 64) & 1 == 0;
    // Which number has which slice of the section.
    let mut owner: HashMap<usize, usize> = table
        .pages
        .iter()
        .filter(|(_, s)| Arc::ptr_eq(&s.section, &section))
        .map(|(&number, s)| (s.index, number))
        .collect();
    let mut moved = 0u64;
    for (i, number) in pages.iter().enumerate() {
        let want = (base - first) / PAGE + i;
        let Some(have) = table.pages.get(number).map(|s| s.index) else {
            continue;
        };
        if have == want {
            continue;
        }
        if !fresh(have) || !fresh(want) {
            ARRANGED[1].fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if let Some(other) = owner.get(&want).copied()
            && let Some(slice) = table.pages.get_mut(&other)
        {
            slice.index = have;
            owner.insert(have, other);
        } else {
            // No page had `want`: none has `have` once this one leaves it.
            owner.remove(&have);
        }
        if let Some(slice) = table.pages.get_mut(number) {
            slice.index = want;
        }
        owner.insert(want, *number);
        moved += 1;
    }
    if moved > 0 {
        let all = ARRANGED[0].fetch_add(moved, Ordering::Relaxed) + moved;
        tracing::info!(
            at = format_args!("{base:#x}"),
            pages = pages.len(),
            moved,
            all,
            not_fresh = ARRANGED[1].load(Ordering::Relaxed),
            "renderer port 1: the title's 32-bit graphics pages given their section's slices in address order"
        );
    }
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    // In the private graphics heap ([`private_heap`]): its memory stays, the
    // physical pages the title gives for it stay unused.
    if in_private_heap(base, n * PAGE) {
        return address;
    }
    // Read before any lock is taken: a fault in title memory may wait for
    // the mapping call that holds them.
    // SAFETY: the title passes `n` page numbers, or null.
    let pages = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, n) }.to_vec());
    if port_on()
        && let Some(pages) = &pages
    {
        arrange(base, pages);
    }
    let mut costed = Costed::begin(Some(n));
    let _called = leonida_gpu::timeline::span("the title's XMemMapPhysicalPages");
    let _busy = Busy::begin();
    let mut physical = physical();
    if let Some(costed) = &mut costed {
        costed.waited = costed.started.elapsed().as_nanos() as u64;
    }
    // Until the pages are mapped again: `unmap` takes whole views away and
    // maps what stays of them again, and a mapped view is a reservation
    // until it is committed. A read of title memory in place must not fall
    // into that gap (`leonida_gpu::title_memory_remapping`). The gap is
    // said: reads in place of other memory go on beside it.
    let touched = views_of(&physical, (0..n).map(|k| base + k * PAGE));
    let _changing = leonida_gpu::title_memory_remapping_of(&touched);
    unmap(&mut physical, base, n * PAGE);
    let Some(pages) = pages else {
        return address;
    };
    let slices: Vec<Option<Slice>> = {
        let table = page_table();
        pages.iter().map(|page| table.pages.get(page).cloned()).collect()
    };
    let mut i = 0;
    while i < n {
        let Some(first) = slices[i].clone() else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        // One view per run of consecutive slices of one section.
        let run = 1 + slices[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(slice, k)| {
                slice.as_ref().is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if !map(&mut physical, base + i * PAGE, run * PAGE, first) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    // All in the private graphics heap ([`private_heap`]): nothing to map.
    // SAFETY: the title passes `n` addresses.
    if PRIVATE_HEAP[1].load(Ordering::Relaxed) != 0
        && (0..n).all(|i| in_private_heap(unsafe { *addresses.add(i) } as usize, PAGE))
    {
        return 1;
    }
    lift_thread();
    if side_by_side() > 1 && n > 1 {
        // Read before any lock is taken, as in `XMemMapPhysicalPages`.
        let wanted: Vec<(usize, usize)> = (0..n)
            // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
            .map(|i| unsafe { (*addresses.add(i) as usize, if pages.is_null() { 0 } else { *pages.add(i) }) })
            .collect();
        if wanted.iter().all(|w| w.0 % PAGE == 0) {
            return scatter(&wanted).into();
        }
    }
    for i in 0..n {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (address, page) = unsafe {
            (
                *addresses.add(i),
                if pages.is_null() || *pages.add(i) == 0 {
                    std::ptr::null()
                } else {
                    pages.add(i)
                },
            )
        };
        if XMemMapPhysicalPages(address, 1, page).is_null() {
            return 0;
        }
    }
    1
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`leonida_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    let (to, from, len) = (to as usize, from as usize, len as usize);
    let _costed = Costed::begin(None);
    let _busy = Busy::begin();
    let mut physical = physical();
    let step = match alias_chunk() {
        0 => len.max(PAGE),
        pages => pages * PAGE,
    };
    let mut done = 0;
    loop {
        let n = step.min(len - done);
        // As in `XMemMapPhysicalPages`: no read in place meets the gap. Taken
        // for a chunk at a time ([`alias_chunk`]).
        let _changing = leonida_gpu::title_memory_remapping();
        // Pages that show what they are to show already are left mapped ([`alias_same`]); the
        // others go run by run, each run unmapped at once as the whole chunk was.
        let same: Vec<bool> = (done..done + n)
            .step_by(PAGE)
            .map(|k| from != 0 && alias_same() && physical.slice_at(from + k).is_some_and(|w| shows(&physical, to + k, &w)))
            .collect();
        ALIAS_PAGES[0].fetch_add(same.len() as u64, Ordering::Relaxed);
        ALIAS_PAGES[1].fetch_add(same.iter().filter(|s| **s).count() as u64, Ordering::Relaxed);
        let mut i = 0;
        while i < same.len() {
            let k = done + i * PAGE;
            if same[i] {
                // The same page at the same place: what it holds may be new all the same (bytes
                // put there through another view), which is what a mapping tells the GPU side.
                leonida_gpu::title_memory_remapped(to + k, PAGE);
                i += 1;
                continue;
            }
            let run = same[i..].iter().take_while(|s| !**s).count();
            let bytes = (run * PAGE).min(done + n - k);
            unmap(&mut physical, to + k, bytes);
            for k in (k..k + bytes).step_by(PAGE) {
                if from == 0 {
                    break;
                }
                let Some(slice) = physical.slice_at(from + k) else {
                    return false;
                };
                if !map(&mut physical, to + k, PAGE, slice) {
                    return false;
                }
            }
            i += run;
        }
        done += n;
        if done >= len {
            alias_said();
            return true;
        }
    }
}

/// Whether the view at `at` is one page that shows `slice`.
fn shows(physical: &Physical, at: usize, slice: &Slice) -> bool {
    physical
        .views
        .get(&at)
        .is_some_and(|(size, shown)| *size == PAGE && shown.index == slice.index && Arc::ptr_eq(&shown.section, &slice.section))
}

/// Whether [`map_alias`] leaves a page mapped that shows the page it is to show already
/// (`LEONIDA_ALIAS_SAME=0`: unmapped and mapped again, as before).
///
/// Why it is asked: while the world streams in, the title's page-mapping copies were 69 ms a
/// frame of its thread in 2.2 calls (the longest 188 ms) and were in the chain a present waits
/// for, with the card idle 79-122 ms a frame (timelines at 200 and 240 s of a run on the Series X
/// profile, 2026-11-27). Each page is an unmapping and a mapping, two system calls that wait for
/// the process's address-space lock. A page that shows the same physical page afterwards needs
/// neither: the GPU side is told as for a mapping (what the page holds may be new), nothing
/// else changes. How many pages that is, is counted and said ([`alias_said`]): none of the first
/// 112,452 pages of a session of driving (65,536 calls), so this saves nothing with this title;
/// what did is the mapping done behind the call (`leonida_gpu`'s `alias_behind`).
fn alias_same() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = leonida_gpu::switched("LEONIDA_ALIAS_SAME") {
        return on;
    }
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("LEONIDA_ALIAS_SAME").is_none_or(|v| v != "0"));
    *ON
}

/// Pages [`map_alias`] was asked to map, and those of them left mapped as they showed the same.
static ALIAS_PAGES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Says [`ALIAS_PAGES`] at the 1st, 2nd, 4th ... call that ends.
fn alias_said() {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(
            calls = n,
            pages = ALIAS_PAGES[0].load(Ordering::Relaxed),
            same = ALIAS_PAGES[1].load(Ordering::Relaxed),
            "page-mapping copies so far: pages asked for, and those that showed the same page already (LEONIDA_ALIAS_SAME)"
        );
    }
}

/// Pages [`map_alias`] changes under one taking of the change of mapping
/// (`leonida_gpu::title_memory_remapping`): `LEONIDA_ALIAS_CHUNK=<pages>`, 16
/// unless set; 0: the whole range at once, as before.
///
/// Each texture refresh and texture read-back waits while a change holds
/// title memory still, and the submitting thread waits for the refreshes.
/// With `LEONIDA_MAP_THREADS=1` (the NVIDIA launcher's) the GPU's page
/// mappings came here range by range, a page after the other at 0.2-4 ms
/// each in the world: single holds of 23-69 ms from this function, and 110
/// ms a frame held in all on a frame of 182 ms while the player turned (run
/// x33 and the A/B run after it; refreshes waited 116 ms of it). Between two
/// chunks a page is either what it showed or what it shows now, both mapped:
/// a read in place never meets an unmapped gap, which is what the lock is
/// for. (A read between two chunks sees the range half changed; whether the
/// title reads it before its GPU copy is done is not measured.)
fn alias_chunk() -> usize {
    #[cfg(all(windows, feature = "diagnostics"))]
    if leonida_gpu::switched("LEONIDA_ALIAS_CHUNK") == Some(false) {
        return 0;
    }
    static ASKED: LazyLock<usize> =
        LazyLock::new(|| std::env::var("LEONIDA_ALIAS_CHUNK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16));
    *ASKED
}

/// [`map_aliases`] in two steps (`leonida_gpu::resource::LaterPageMapper`): the pages the ranges
/// are to show are looked up now, while their sources show them (the title maps other pages into
/// its pool next); what comes back maps them, once, on whichever thread calls it.
pub fn map_aliases_later(ranges: &[(u64, u64, u64)]) -> Box<dyn FnOnce() -> bool + Send> {
    if ranges
        .iter()
        .any(|&(to, from, _)| !(to as usize).is_multiple_of(PAGE) || (from != 0 && !(from as usize).is_multiple_of(PAGE)))
    {
        // Not on pages: as before, in the call.
        let done = map_aliases(ranges);
        return Box::new(move || done);
    }
    let mut ok = true;
    let mut pages: Vec<(usize, Option<Slice>)> = Vec::new();
    {
        let physical = physical();
        'ranges: for &(to, from, len) in ranges {
            let (to, from, len) = (to as usize, from as usize, len as usize);
            for k in (0..len).step_by(PAGE) {
                let slice = match from {
                    0 => None,
                    _ => match physical.slice_at(from + k) {
                        Some(slice) => Some(slice),
                        // As `map_alias`: what follows a source page that is not mapped is left.
                        None => {
                            ok = false;
                            break 'ranges;
                        }
                    },
                };
                pages.push((to + k, slice));
            }
        }
    }
    Box::new(move || alias_pages(&pages) && ok)
}

/// What changing the mapping of the pages at `pages` may take away for its moment (first byte,
/// past the last): each page, and the whole of the view it lies in ([`unmap`] unmaps a view to
/// take a page out of it and maps the rest again).
fn views_of(physical: &Physical, pages: impl Iterator<Item = usize>) -> Vec<(usize, usize)> {
    pages
        .map(|at| {
            let view = physical.views.range(..=at).next_back().filter(|(base, (size, _))| at < **base + *size);
            match view {
                Some((base, (size, _))) => (*base, (*base + *size).max(at + PAGE)),
                None => (at, at + PAGE),
            }
        })
        .collect()
}

/// Maps each address of `pages` to what stands beside it (`None`: unmaps it), in order, a chunk
/// ([`alias_chunk`]) under one taking of the locks: the second step of [`map_aliases_later`].
fn alias_pages(pages: &[(usize, Option<Slice>)]) -> bool {
    let _costed = Costed::begin(None);
    // What is unmapped leaves the ray tracing's tables once, at the end.
    leonida_gpu::title_memory_freed_gathered(|| alias_pages_gathered(pages))
}

/// [`alias_pages`], within `leonida_gpu::title_memory_freed_gathered`.
fn alias_pages_gathered(pages: &[(usize, Option<Slice>)]) -> bool {
    let chunk = match alias_chunk() {
        0 => pages.len().max(1),
        n => n,
    };
    for part in pages.chunks(chunk) {
        let _busy = Busy::begin();
        let mut physical = physical();
        // As in `XMemMapPhysicalPages`: no read in place meets the gap. The
        // gap is said: reads in place of other memory go on beside it.
        let touched = views_of(&physical, part.iter().map(|(to, _)| *to));
        let _changing = leonida_gpu::title_memory_remapping_of(&touched);
        let same = |physical: &Physical, (to, slice): &(usize, Option<Slice>)| {
            alias_same() && slice.as_ref().is_some_and(|slice| shows(physical, *to, slice))
        };
        ALIAS_PAGES[0].fetch_add(part.len() as u64, Ordering::Relaxed);
        let mut i = 0;
        while i < part.len() {
            let to = part[i].0;
            if same(&physical, &part[i]) {
                ALIAS_PAGES[1].fetch_add(1, Ordering::Relaxed);
                leonida_gpu::title_memory_remapped(to, PAGE);
                i += 1;
                continue;
            }
            // The addresses that follow one another and are to change: unmapped at once.
            let mut run = 1;
            while i + run < part.len() && part[i + run].0 == to + run * PAGE && !same(&physical, &part[i + run]) {
                run += 1;
            }
            unmap(&mut physical, to, run * PAGE);
            for (to, slice) in &part[i..i + run] {
                if let Some(slice) = slice
                    && !map(&mut physical, *to, PAGE, slice.clone())
                {
                    return false;
                }
            }
            i += run;
        }
    }
    alias_said();
    true
}

/// [`map_alias`] of many ranges, in order.
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    let _costed = Costed::begin(None);
    lift_thread();
    // What is unmapped leaves the ray tracing's tables once, at the end.
    leonida_gpu::title_memory_freed_gathered(|| map_aliases_gathered(ranges))
}

/// [`map_aliases`], within `leonida_gpu::title_memory_freed_gathered`.
fn map_aliases_gathered(ranges: &[(u64, u64, u64)]) -> bool {
    if side_by_side() <= 1 {
        return ranges.iter().all(|&(to, from, len)| map_alias(to, from, len));
    }
    // By the page: the address, and the one whose page it is to show.
    let pages: Vec<(usize, Option<usize>)> = ranges
        .iter()
        .flat_map(|&(to, from, len)| {
            (0..len as usize).step_by(PAGE).map(move |k| (to as usize + k, (from != 0).then_some(from as usize + k)))
        })
        .collect();
    if pages.iter().any(|p| p.0 % PAGE != 0 || p.1.is_some_and(|from| from % PAGE != 0)) {
        return ranges.iter().all(|&(to, from, len)| map_alias(to, from, len));
    }
    let mut ok = true;
    let mut at = 0;
    while at < pages.len() {
        let _busy = Busy::begin();
        let mut physical = physical();
        let mut ops: Vec<Op> = Vec::new();
        let mut touched = std::collections::HashSet::new();
        for &(to, from) in &pages[at..] {
            // A page the group changes already, or one it would be mapped
            // from: after it.
            if ops.len() == GROUP || touched.contains(&to) || from.is_some_and(|from| touched.contains(&from)) {
                break;
            }
            let slice = from.map(|from| physical.slice_at(from));
            ok &= !matches!(slice, Some(None));
            touched.insert(to);
            ops.push(Op::new(to, slice.flatten()));
            at += 1;
        }
        let _changing = leonida_gpu::title_memory_remapping();
        ok &= change(&mut physical, ops);
    }
    ok
}

/// Maps (page number not 0) or unmaps each address; false if a page is not
/// the title's or the host refuses one.
fn scatter(wanted: &[(usize, usize)]) -> bool {
    let mut ok = true;
    let mut at = 0;
    while at < wanted.len() {
        let _busy = Busy::begin();
        let mut costed = Costed::begin(None);
        let mut ops: Vec<Op> = Vec::new();
        let mut physical = physical();
        if let Some(costed) = &mut costed {
            costed.waited = costed.started.elapsed().as_nanos() as u64;
        }
        {
            let table = page_table();
            let mut touched = std::collections::HashSet::new();
            for &(to, page) in &wanted[at..] {
                if ops.len() == GROUP || !touched.insert(to) {
                    break;
                }
                let slice = table.pages.get(&page).cloned();
                if page != 0 && slice.is_none() {
                    tracing::warn!(page, "XMemMapPhysicalPagesScatter: unknown page");
                    ok = false;
                }
                ops.push(Op::new(to, slice));
                at += 1;
            }
        }
        if let Some(costed) = &mut costed {
            costed.pages = Some(ops.len());
        }
        let _changing = leonida_gpu::title_memory_remapping();
        ok &= change(&mut physical, ops);
    }
    ok
}

/// Pages changed under the locks at once.
const GROUP: usize = 64;

/// How many threads map a group of pages side by side (`LEONIDA_MAP_THREADS`;
/// 8 unless set; 1: the caller alone, a page after the other; `auto`: 1 while
/// mapping takes little of the time, [`WIDE`] while the title streams as fast
/// as its pages are mapped, [`Busy`]).
///
/// shortcut: `auto` is not the default. The intro's diner was there in time
/// with it (one run, textures-d3), but in the dorm, where each call takes 0.3
/// ms of something that only one at a time gets (until a step of the mission,
/// after which it takes 0.01), 16 threads map no more pages than one, and the
/// groups hold the mapping lock: 260 ms a frame against 125 (textures-d4, -d2).
///
/// Mapping and unmapping a view wait for a lock that every protection change
/// of a view takes too, and our guards make 100,000 of those a second, from
/// many threads, in the world: 0.2 to 4 ms a page. One thread stands in that
/// queue once at a time. In a bench (60,000 views, five threads changing
/// protections) one thread mapped 1,500 pages a second, eight 30,000.
fn side_by_side() -> usize {
    // Diagnostics: 1 and 8 by turns.
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = leonida_gpu::switched("LEONIDA_MAP_THREADS") {
        return if on { 8 } else { 1 };
    }
    match asked_threads() {
        Some(n) => n,
        None if BUSY.2.load(Ordering::Relaxed) => WIDE,
        None => 1,
    }
}

/// Threads while the title streams fast: they stand in the host's queue side
/// by side, each for a millisecond or two a page in the world's first seconds.
const WIDE: usize = 16;

/// `LEONIDA_MAP_THREADS` as a number; `None`: by how much there is to map.
fn asked_threads() -> Option<usize> {
    static ASKED: LazyLock<Option<usize>> = LazyLock::new(|| {
        match std::env::var("LEONIDA_MAP_THREADS") {
            Ok(v) if v.trim() == "auto" => None,
            v => Some(v.ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8).clamp(1, 32)),
        }
    });
    *ASKED
}

/// Of the window under way: when it began, the nanoseconds spent mapping in
/// it; and whether the last one was busy.
static BUSY: (Mutex<Option<std::time::Instant>>, AtomicU64, std::sync::atomic::AtomicBool) =
    (Mutex::new(None), AtomicU64::new(0), std::sync::atomic::AtomicBool::new(false));

/// Counts the time a mapping call of the title's takes, as long as it lives.
/// More than a quarter of a window, and the calls are what loading waits for
/// (one thread of the title's makes them); less than a twentieth, they are
/// not any more.
struct Busy(std::time::Instant);

impl Busy {
    fn begin() -> Busy {
        Busy(std::time::Instant::now())
    }
}

/// Whether mapping is busy after a window of `window` with `spent` in it.
fn busy_after(was: bool, spent: std::time::Duration, window: std::time::Duration) -> bool {
    spent * if was { 20 } else { 4 } > window
}

impl Drop for Busy {
    fn drop(&mut self) {
        const WINDOW: std::time::Duration = std::time::Duration::from_millis(250);
        let now = std::time::Instant::now();
        let all = BUSY.1.fetch_add((now - self.0).as_nanos() as u64, Ordering::Relaxed) + (now - self.0).as_nanos() as u64;
        let mut began = BUSY.0.lock().unwrap_or_else(|e| e.into_inner());
        let window = now - *began.get_or_insert(self.0);
        if window < WINDOW {
            return;
        }
        *began = Some(now);
        BUSY.1.store(0, Ordering::Relaxed);
        let was = BUSY.2.load(Ordering::Relaxed);
        let is = busy_after(was, std::time::Duration::from_nanos(all), window);
        if was != is {
            BUSY.2.store(is, Ordering::Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if asked_threads().is_none() && SAID.fetch_add(1, Ordering::Relaxed) < 200 {
                tracing::info!(
                    "title pages are mapped by {} (LEONIDA_MAP_THREADS): {:.0} ms of the last {:.0} ms went into mapping calls",
                    if is { "several threads" } else { "the caller alone" },
                    all as f64 / 1e6,
                    window.as_secs_f64() * 1e3
                );
            }
        }
    }
}

/// A page of address space to unmap and, with a slice, map anew.
struct Op {
    at: usize,
    slice: Option<Slice>,
    /// A view of this page alone is there, to be unmapped.
    had: bool,
    /// The placeholder is the page's own (or will be, after the unmapping).
    own: bool,
}

impl Op {
    fn new(at: usize, slice: Option<Slice>) -> Op {
        Op { at, slice, had: false, own: false }
    }

    /// The system calls; whether the host did as asked.
    fn run(&self) -> bool {
        if self.had {
            // SAFETY: a view we mapped; it becomes a placeholder again.
            let gone = counted(Call::Unmap, || unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: self.at as *mut c_void },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            });
            if gone == 0 {
                return false;
            }
        }
        let Some(slice) = &self.slice else {
            return true;
        };
        show(self.at, PAGE, slice, self.own, true)
    }
}

/// Does `ops`, each of another page, side by side: first what is noted of
/// the pages goes, then the system calls, then what is there now is noted.
/// With [`PHYSICAL`] and the change of mapping (`title_memory_remapping`)
/// held.
fn change(physical: &mut Physical, mut ops: Vec<Op>) -> bool {
    for op in &mut ops {
        let there = physical
            .views
            .range(..=op.at)
            .next_back()
            .filter(|(base, view)| op.at < **base + view.0)
            .map(|(base, view)| (*base, view.0));
        match there {
            Some((base, PAGE)) if base == op.at => {
                if let Some((size, slice)) = physical.views.remove(&op.at) {
                    shown_mut().forget(op.at, size, &slice);
                }
                leonida_gpu::title_memory_unmapping(op.at, PAGE);
                physical.holes.remove(&op.at);
                (op.had, op.own) = (true, lean());
            }
            // Part of a larger view.
            Some(_) => {
                unmap(physical, op.at, PAGE);
            }
            None => {}
        }
        if op.had {
            continue;
        }
        op.own = physical.holes.remove(&op.at) == Some(PAGE) && lean();
        if op.slice.is_some() && !op.own {
            // Cut out of a larger placeholder here, not side by side: a
            // thread that maps a piece while others cut the same one can
            // fail.
            split(op.at, PAGE);
            op.own = true;
        }
    }
    let done = pool::all(ops);
    let mut ok = true;
    for (op, done) in done {
        match op.slice {
            Some(slice) if done => {
                // As in `map`.
                shown_mut().note(op.at, PAGE, &slice);
                leonida_gpu::title_memory_remapped(op.at, PAGE);
                leonida_gpu::title_memory_view(op.at, PAGE, slice.section.handle as usize, (slice.index * PAGE) as u64);
                physical.views.insert(op.at, (PAGE, slice));
            }
            None if op.had && done => {
                physical.holes.insert(op.at, PAGE);
            }
            _ => ok &= done,
        }
    }
    ok
}

/// The threads that do the system calls of [`change`].
mod pool {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use super::{Op, side_by_side};

    struct Batch {
        ops: Vec<(Op, AtomicBool)>,
        next: AtomicUsize,
        /// Ops not done yet.
        left: AtomicUsize,
        over: (Mutex<bool>, Condvar),
    }

    impl Batch {
        /// Does ops until none is left to begin.
        fn work(&self) {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                let Some((op, done)) = self.ops.get(i) else {
                    return;
                };
                done.store(op.run(), Ordering::Release);
                if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    *self.over.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    self.over.1.notify_all();
                }
            }
        }
    }

    struct Pool {
        batches: Mutex<VecDeque<Arc<Batch>>>,
        more: Condvar,
    }

    fn pool() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        static STARTED: std::sync::Once = std::sync::Once::new();
        let pool = POOL.get_or_init(|| Pool { batches: Mutex::default(), more: Condvar::new() });
        STARTED.call_once(|| {
            let started = (1..super::asked_threads().unwrap_or(super::WIDE).max(side_by_side()))
                .filter(|i| std::thread::Builder::new().name(format!("mapping {i}")).spawn(|| serve(pool)).is_ok())
                .count();
            tracing::info!(started, "threads that map pages side by side (LEONIDA_MAP_THREADS=1: none)");
        });
        pool
    }

    fn serve(pool: &Pool) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST,
        };
        // They work only while a change holds title memory still, which every
        // texture refresh waits for (`leonida_gpu::remap_boost`).
        let priority = if leonida_gpu::remap_boost() { THREAD_PRIORITY_HIGHEST } else { THREAD_PRIORITY_ABOVE_NORMAL };
        // SAFETY: a plain call on our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        let mut batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let Some(batch) = batches.front().cloned() else {
                batches = pool.more.wait(batches).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            if batch.next.load(Ordering::Relaxed) >= batch.ops.len() {
                // All begun: nobody needs to see it any more.
                if batches.front().is_some_and(|b| Arc::ptr_eq(b, &batch)) {
                    batches.pop_front();
                }
                continue;
            }
            drop(batches);
            batch.work();
            batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Runs `ops`; each with whether the host did it.
    pub(super) fn all(ops: Vec<Op>) -> Vec<(Op, bool)> {
        // Waking the others takes longer than a few quick calls.
        if ops.len() < 3 {
            return ops
                .into_iter()
                .map(|op| {
                    let done = op.run();
                    (op, done)
                })
                .collect();
        }
        let n = ops.len();
        let batch = Arc::new(Batch {
            ops: ops.into_iter().map(|op| (op, AtomicBool::new(false))).collect(),
            next: AtomicUsize::new(0),
            left: AtomicUsize::new(n),
            over: Default::default(),
        });
        let pool = pool();
        pool.batches.lock().unwrap_or_else(|e| e.into_inner()).push_back(batch.clone());
        if n > side_by_side() {
            pool.more.notify_all();
        } else {
            (1..n).for_each(|_| pool.more.notify_one());
        }
        batch.work();
        let mut over = batch.over.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*over {
            over = batch.over.1.wait(over).unwrap_or_else(|e| e.into_inner());
        }
        drop(over);
        // No worker changes it any more (one may still hold it for a moment).
        batch
            .ops
            .iter()
            .map(|(op, done)| {
                let op = Op { at: op.at, slice: op.slice.clone(), had: op.had, own: op.own };
                (op, done.load(Ordering::Acquire))
            })
            .collect()
    }
}

/// Maps `slice` and the slices after it over `[base, base + len)`: one
/// placeholder, or several that follow on. A view takes the place of
/// exactly one placeholder, and pages mapped one by one before left one
/// each: the host refused the run over them and the title got null. Those
/// are joined first (`MEM_COALESCE_PLACEHOLDERS`); where the host will not
/// join them (several reservations), the run goes in a page at a time.
///
/// Ported from Op-lite/OP-lite e5e7120 (there after CGBJ's main and fork
/// codec_d 9af81bc2), as Trex/Dolores' op-lite branch carries it.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    let own = physical.holes.remove(&base) == Some(len) && lean();
    if show(base, len, &slice, own, len <= PAGE) {
        note_view(physical, base, len, slice);
        return true;
    }
    if len <= PAGE {
        return false;
    }
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    static JOINED: AtomicU64 = AtomicU64::new(0);
    if JOINED.fetch_add(1, Ordering::Relaxed) < 4 {
        tracing::info!(
            address = format_args!("{base:#x}"),
            pages = len / PAGE,
            "a run of physical pages did not fit one placeholder: those under it are joined first"
        );
    }
    // The run's ends cut out of what holds them, then all between joined.
    split(base, PAGE);
    split(base + len - PAGE, PAGE);
    // SAFETY: acts only on placeholders (it fails where a view is mapped).
    unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) };
    // Whichever of them were views' own are one placeholder now.
    for at in (base..base + len).step_by(PAGE) {
        physical.holes.remove(&at);
    }
    if show(base, len, &slice, false, false) {
        note_view(physical, base, len, slice);
        return true;
    }
    for k in (0..len).step_by(PAGE) {
        let page = Slice { index: slice.index + k / PAGE, section: slice.section.clone() };
        if !show(base + k, PAGE, &page, false, true) {
            unmap(physical, base, k);
            return false;
        }
        note_view(physical, base + k, PAGE, page);
    }
    true
}

/// What follows a view's mapping ([`map`]): it is noted, and told.
fn note_view(physical: &mut Physical, base: usize, len: usize, slice: Slice) {
    // Noted before the GPU side is told: bytes DirectStorage put in earlier,
    // without notice at these addresses ([`pages_written`]), are there by
    // the time the copies of them go.
    shown_mut().note(base, len, &slice);
    // New contents, read-write: the GPU side's copies no longer guard it.
    leonida_gpu::title_memory_remapped(base, len);
    // What the range shows now, for the GPU side's in-place census.
    leonida_gpu::title_memory_view(base, len, slice.section.handle as usize, (slice.index * PAGE) as u64);
    physical.views.insert(base, (len, slice));
}

/// Cuts `[base, base + len)` out of the placeholder it is in (which fails
/// harmlessly when the range is the whole placeholder).
fn split(base: usize, len: usize) {
    // SAFETY: acts only on a placeholder.
    counted(Call::Split, || unsafe {
        VirtualFree(
            base as *mut c_void,
            len,
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
        )
    });
}

/// The system calls of [`map`]; `own`: the placeholder at `base` is `len`
/// long already; `loud`: a refusal is said (not where the caller tries
/// another way).
fn show(base: usize, len: usize, slice: &Slice, own: bool, loud: bool) -> bool {
    let map_view = || {
        // SAFETY: maps the section over a placeholder; acts only on one.
        counted(Call::Map, || unsafe {
            MapViewOfFile3(
                slice.section.handle,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        })
    };
    let mut view = if own { map_view() } else { MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() } };
    if view.Value as usize != base {
        split(base, len);
        view = map_view();
    }
    if view.Value as usize != base {
        if loud {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                error = %std::io::Error::last_os_error(),
                "mapping physical pages failed (not a placeholder?)"
            );
        }
        return false;
    }
    if !slice.section.commit_shown(slice.index, base, len) {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    true
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return true;
    }
    commit_refused(len, "physical pages", std::io::Error::last_os_error());
    false
}

/// Reports memory the host would not give: at the Windows commit limit to
/// `crashes.log`, since the title usually faults soon after on the null it
/// gets; otherwise as a warning.
fn commit_refused(len: usize, what: &str, error: std::io::Error) {
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        leonida_loader::log_crash(&commit_limit_message(
            len,
            what,
            &error,
            queried.then_some(&info),
        ));
    } else {
        tracing::warn!(len, %error, "committing {what} failed");
    }
}

fn commit_limit_message(
    len: usize,
    what: &str,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "Leonida: Windows commit limit reached while committing {len} bytes of {what}: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        shown_mut().forget(at, size, &slice);
        if at < base || at + size > end {
            // Parts of it stay, and are mapped again below.
            leonida_gpu::title_memory_splitting(at, size);
        }
        leonida_gpu::title_memory_unmapping(at, size);
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let gone = counted(Call::Unmap, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        });
        if gone != 0 && at >= base && at + size <= end {
            physical.holes.insert(at, size);
        }
        if at < base {
            map(physical, at, base - at, slice.clone());
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice });
        }
    }
}

/// What the console gives `XMemGetWorkingSetStatistics`: 0x78 bytes (the first 0x50 are the layout
/// older titles knew). Newer titles pass other first arguments (Minecraft 0x20000001) and read the
/// same leading fields. Offsets in the comments.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    /// 0x00: the title partition's bytes.
    pub title_limit: usize,
    /// 0x08: what the title holds of them.
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    /// 0x20
    pub stack_used: u32,
    /// 0x24: 64 KiB pages `XMemAllocatePhysicalPages` has given, in pages.
    pub physical_pages: u32,
    /// 0x28: the part of the title's memory of the best bandwidth class (advanced mode only).
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    /// 0x48
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
    /// 0x50
    pub direct_storage_used: u32,
    pub frame_preserve_buffer: u32,
    /// 0x58: the most `title_used` has been.
    pub title_used_peak: usize,
    /// 0x60
    pub gpu_page_table: u32,
    pub cpu_page_table: u32,
    /// 0x68
    pub reserved: [usize; 2],
}

/// The bytes older titles knew of [`WorkingSet`] (`LEONIDA_XMEM_STATS_V2=0` writes only these).
const WORKING_SET_V1_BYTES: usize = 0x50;

/// The partitions the first argument asks for (it is a mask, with 0x2000_0000 as a mark).
const PARTITION_MARK: u32 = 0x2000_0000;
const PARTITION_TITLE: u32 = 1;
const PARTITION_TOOLS: u32 = 2;
const PARTITION_STACKS: u32 = 4;
const PARTITION_KERNEL: u32 = 8;
const PARTITION_PAGE_TABLES: u32 = 0x10;

/// What the kernel pool shows the title: a few MiB used, with the console's margin of 16 MiB above
/// (a title that tests limit minus use for room finds some).
const KERNEL_POOL_USED: u32 = 4 << 20;
const KERNEL_POOL_MARGIN: u32 = 16 << 20;

/// What [`working_set`] is made of.
struct Figures {
    /// The title's memory: bandwidth-optimal and standard, less what it handed to the system.
    limit: usize,
    /// The part of it of the best bandwidth class (0 in standard mode).
    optimal: usize,
    /// What the title holds ([`TitleMemory::used`]) and the most it has held.
    used: usize,
    peak: usize,
    physical_pages: usize,
}

/// The statistics of the partitions `mask` names (no partition bit: the title's): the title's group
/// limit, use (never more than the limit), its peak and its pages; the kernel pool; the rest zero.
/// The bandwidth-optimal part is the whole of the optimal pool as far as use goes (use is not told
/// apart by class here): its use is the title's, up to its limit; both are zero in standard mode.
fn working_set(mask: u32, f: &Figures) -> WorkingSet {
    let partitions = match mask & 0x1f {
        0 => PARTITION_TITLE,
        bits => bits,
    };
    let mut stats = WorkingSet::default();
    if partitions & PARTITION_TITLE != 0 {
        stats.title_limit = f.limit;
        stats.title_used = f.used.min(f.limit);
        stats.title_used_peak = f.peak.max(stats.title_used).min(f.limit);
        stats.physical_pages = f.physical_pages as u32;
        stats.gpu_optimal_limit = f.optimal;
        stats.gpu_optimal_used = stats.title_used.min(f.optimal);
    }
    if partitions & PARTITION_KERNEL != 0 {
        stats.kernel_pool_used = KERNEL_POOL_USED;
        stats.kernel_pool_limit = KERNEL_POOL_USED + KERNEL_POOL_MARGIN;
    }
    let _ = (PARTITION_TOOLS, PARTITION_STACKS, PARTITION_PAGE_TABLES); // nothing to tell: zero
    stats
}

/// The title's budget and what it holds of it. No tools memory: a retail console.
/// `LEONIDA_XMEM_STATS_V2=0`: the first 0x50 bytes only, the first argument ignored, and the
/// process's whole commit (the graphics layer's and the card's too) as the use.
pub extern "system" fn XMemGetWorkingSetStatistics(which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = leonida_gpu::console::current().title_memory();
    let limit = (gpu_optimal + standard).saturating_sub(TRANSFERRED.load(Ordering::Relaxed));
    let (stats, bytes) = if stats_v2() {
        let pages = page_table().pages.len();
        let memory = title_memory();
        let used = memory.used() + pages * PAGE;
        let figures = Figures { limit, optimal: gpu_optimal, used, peak: memory.peak(used), physical_pages: pages };
        // The 0x78 bytes of the console's layout go to a caller that passes its partition mask
        // (0x2000_0000 is the mark); one that does not gets the 0x50 older titles knew.
        let bytes = if which & PARTITION_MARK != 0 { size_of::<WorkingSet>() } else { WORKING_SET_V1_BYTES };
        (working_set(which, &figures), bytes)
    } else {
        let old = WorkingSet {
            title_limit: limit,
            title_used: counters.PagefileUsage,
            gpu_optimal_limit: gpu_optimal,
            ..Default::default()
        };
        (old, WORKING_SET_V1_BYTES)
    };
    // What the title is told, logged at the first asking and at every 1,024th, with what the
    // process holds beside it (the layer's own memory and the card's: 27 GB in run 60's gameplay
    // against a limit of 13.5 GB, which a title budgeting its streaming from limit minus use took
    // for an overrun).
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            mask = format_args!("{which:#x}"),
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            peak_mb = stats.title_used_peak >> 20,
            physical_pages = stats.physical_pages,
            process_commit_mb = counters.PagefileUsage >> 20,
            bytes,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure (the console's 0x78-byte
    // layout when it passes a partition mask, else the 0x50 older titles knew).
    unsafe { std::ptr::copy_nonoverlapping((&raw const stats).cast::<u8>(), out.cast::<u8>(), bytes) };
    1
}

/// Whether the working-set statistics are the console's 0x78 bytes with the title's own use
/// (`LEONIDA_XMEM_STATS_V2=0`: the older 0x50 bytes and the process's commit, nothing counted).
fn stats_v2() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("LEONIDA_XMEM_STATS_V2").is_none_or(|v| v != "0"));
    *ON
}

/// What the title holds of virtual memory and of the host heap behind `XMemAlloc`, as it commits
/// and frees (an estimate: the commits are kept as address ranges, so a commit of bytes already
/// committed adds nothing and a decommit or release takes exactly what lay in its range).
/// Physical pages are counted from their table, views of them not at all.
#[derive(Default)]
struct TitleMemory {
    /// The committed ranges, start to end, apart and not touching.
    commits: Mutex<BTreeMap<usize, usize>>,
    committed: AtomicUsize,
    heap: AtomicUsize,
    peak: AtomicUsize,
}

impl TitleMemory {
    /// `[at, at + size)` is committed (what was committed there already counts once).
    fn commit(&self, at: usize, size: usize) {
        let Some(end) = at.checked_add(size).filter(|_| size != 0) else {
            return;
        };
        let (mut start, mut end) = (at, end);
        let mut commits = self.commits.lock().unwrap_or_else(|e| e.into_inner());
        // The ranges that overlap or touch it join it.
        let joined: Vec<(usize, usize)> = commits
            .range(..=end)
            .rev()
            .take_while(|&(_, &e)| e >= start)
            .map(|(&s, &e)| (s, e))
            .collect();
        let mut had = 0;
        for (s, e) in joined {
            commits.remove(&s);
            had += e - s;
            start = start.min(s);
            end = end.max(e);
        }
        commits.insert(start, end);
        self.committed.fetch_add(end - start - had, Ordering::Relaxed);
    }

    /// `[at, at + len)` is decommitted or released: what was committed in it is gone, and a
    /// range that reaches past its edges keeps the parts outside.
    fn remove(&self, at: usize, len: usize) {
        let end = at.saturating_add(len.max(1));
        let mut commits = self.commits.lock().unwrap_or_else(|e| e.into_inner());
        let hit: Vec<(usize, usize)> = commits
            .range(..end)
            .rev()
            .take_while(|&(_, &e)| e > at)
            .map(|(&s, &e)| (s, e))
            .collect();
        let mut gone = 0;
        for (s, e) in hit {
            commits.remove(&s);
            gone += e.min(end) - s.max(at);
            if s < at {
                commits.insert(s, at);
            }
            if e > end {
                commits.insert(end, e);
            }
        }
        self.committed.fetch_sub(gone, Ordering::Relaxed);
    }

    fn heap_taken(&self, size: usize) {
        self.heap.fetch_add(size, Ordering::Relaxed);
    }

    fn heap_freed(&self, size: usize) {
        self.heap.fetch_sub(size, Ordering::Relaxed);
    }

    /// Bytes held by commits and the heap.
    fn used(&self) -> usize {
        self.committed.load(Ordering::Relaxed) + self.heap.load(Ordering::Relaxed)
    }

    /// The most `used` (the title's bytes with its physical pages) has been.
    fn peak(&self, used: usize) -> usize {
        self.peak.fetch_max(used, Ordering::Relaxed).max(used)
    }
}

fn title_memory() -> &'static TitleMemory {
    static MEMORY: LazyLock<TitleMemory> = LazyLock::new(Default::default);
    &MEMORY
}

/// What counts the title's memory: nothing with `LEONIDA_XMEM_STATS_V2=0`.
fn counting() -> Option<&'static TitleMemory> {
    stats_v2().then(title_memory)
}

/// The bytes of the allocation that starts at `at`, from the host (its regions with that base).
fn allocation_extent(at: usize) -> usize {
    host_regions(at, usize::MAX)
        .take_while(|r| r.allocation == at)
        .map(|r| r.size)
        .sum()
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = leonida_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

/// The title's own `VirtualFree`. What the GPU side noted of the memory goes
/// first: the address may be other memory's the moment it is free.
extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    virtual_free_in(title_range::kept_at(address as usize), address, size, kind)
}

/// [`title_virtual_free`]; what is released in the title's range is held again.
fn virtual_free_in(
    range: &Mutex<Option<title_range::Range>>,
    address: *mut c_void,
    size: usize,
    kind: u32,
) -> BOOL {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    // Split or joined in the private graphics heap ([`private_heap`]): private
    // memory, nothing to split.
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) != 0
        && in_private_heap(address as usize, size)
    {
        return 1;
    }
    // Splitting and joining placeholders changes nothing they show.
    let freeing = kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0;
    if freeing {
        leonida_gpu::title_memory_freed(address as usize, size);
        if let Some(memory) = counting().filter(|_| kind & (MEM_RELEASE | MEM_DECOMMIT) != 0) {
            // A size of 0 is the whole allocation, for a release and for a decommit.
            let bytes = if kind & MEM_RELEASE != 0 || size == 0 {
                allocation_extent(address as usize)
            } else {
                size
            };
            memory.remove(address as usize, bytes);
        }
    }
    // SAFETY: the title's own arguments.
    let freed = unsafe { VirtualFree(address, size, kind) };
    if freed != 0 && freeing && kind & MEM_RELEASE != 0 {
        title_range::freed(range, address as usize);
    }
    freed
}

/// The title's own `VirtualAlloc`: the host's, but a reservation at an address the title's range
/// holds (what the title freed there, say) is made there.
extern "system" fn title_virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    protect: u32,
) -> *mut c_void {
    virtual_alloc_in(title_range::kept_at(base as usize), base, size, kind, protect)
}

/// [`title_virtual_alloc`].
fn virtual_alloc_in(
    range: &Mutex<Option<title_range::Range>>,
    base: *mut c_void,
    size: usize,
    kind: u32,
    protect: u32,
) -> *mut c_void {
    if !base.is_null() && kind & MEM_RESERVE != 0 {
        let at = title_range::Where::At(base as usize);
        // SAFETY: the title's own arguments.
        let host = |_, _| unsafe { VirtualAlloc(base, size, kind, protect) } as usize;
        match title_range::place(range, size, 0, at, host) {
            Ok(at) => {
                if let Some(memory) = counting().filter(|_| kind & MEM_COMMIT != 0) {
                    memory.commit(at, size);
                }
                return at as *mut c_void;
            }
            // Refused for itself, with its own error: the host would only meet the range there.
            Err(title_range::Miss::Refused) => return std::ptr::null_mut(),
            Err(_) => {}
        }
    }
    // SAFETY: the title's own arguments.
    let at = unsafe { VirtualAlloc(base, size, kind, protect) };
    if !at.is_null() && kind & MEM_COMMIT != 0 {
        if let Some(memory) = counting() {
            memory.commit(at as usize, size);
        }
    }
    at
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll", "kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: vec![
            crate::HleExport { name: "VirtualFree", address: title_virtual_free as *const () as usize },
            crate::HleExport { name: "VirtualAlloc", address: title_virtual_alloc as *const () as usize },
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 32-bit requests are placed in the window of 2-4 GiB, every other in the title's range;
    /// a request at an address goes where the address lies.
    #[test]
    fn a_32_bit_request_is_placed_in_the_32_bit_window() {
        let same = |a: &Mutex<Option<title_range::Range>>, b: &Mutex<Option<title_range::Range>>| {
            std::ptr::eq(a, b)
        };
        let null = std::ptr::null_mut();
        let at = |address: usize| address as *mut c_void;
        let low = title_range::low_kept();
        assert!(same(range_for(null, GRAPHICS | ADDRESS_32BIT), low));
        assert!(same(range_for(null, ADDRESS_32BIT), low));
        assert!(same(range_for(null, GRAPHICS), title_range::kept()));
        assert!(same(range_for(null, 0), title_range::kept()));
        assert!(same(range_for(at(3 << 30), 0), low));
        assert!(same(range_for(at(5 << 30), GRAPHICS | ADDRESS_32BIT), title_range::kept()));
    }

    #[test]
    fn largest_free_run_clamps_and_joins() {
        let r = [
            (0, 10, true),
            (10, 5, false),
            (15, 20, true),
            (35, 10, true),
            (45, 100, false),
        ];
        assert_eq!(largest_free_run(r.into_iter(), 0, 200), Some((15, 30)));
        // Bounds cut the regions; the run starting before them counts from the bound.
        assert_eq!(largest_free_run(r.into_iter(), 5, 19), Some((5, 5)));
        assert_eq!(largest_free_run([(0, 8, false)].into_iter(), 0, 7), None);
        assert_eq!(largest_free_run(std::iter::empty(), 0, 7), None);
    }

    fn region(base: usize, size: usize, allocation: usize, state: u32, kind: u32) -> Region {
        Region {
            base,
            size,
            allocation,
            state,
            kind,
        }
    }

    /// The low window's map: free neighbours join, the regions of one allocation join (reserved
    /// and committed parts alike), two allocations side by side stay two, and the bounds cut.
    #[test]
    fn window_map_joins_runs_and_allocations_and_clamps() {
        let regions = [
            region(0, 0x10_0000, 0, MEM_FREE, 0),
            region(0x10_0000, 0x1_0000, 0x10_0000, MEM_COMMIT, MEM_IMAGE),
            region(0x11_0000, 0x3_0000, 0x10_0000, MEM_RESERVE, MEM_IMAGE),
            region(0x14_0000, 0x2_0000, 0x14_0000, MEM_RESERVE, MEM_PRIVATE),
            region(0x16_0000, 0x1_0000, 0, MEM_FREE, 0),
            region(0x17_0000, 0x9_0000, 0, MEM_FREE, 0),
            region(0x20_0000, 0x100_0000, 0x20_0000, MEM_COMMIT, MEM_MAPPED),
        ];
        let (free, taken) = window_map(regions.into_iter(), 0x8_0000, 0x27_ffff);
        assert_eq!(free, vec![(0x8_0000, 0x8_0000), (0x16_0000, 0xa_0000)]);
        assert_eq!(
            taken,
            vec![
                Taken {
                    allocation: 0x10_0000,
                    base: 0x10_0000,
                    size: 0x4_0000,
                    committed: 0x1_0000,
                    kind: MEM_IMAGE,
                },
                Taken {
                    allocation: 0x14_0000,
                    base: 0x14_0000,
                    size: 0x2_0000,
                    committed: 0,
                    kind: MEM_PRIVATE,
                },
                Taken {
                    allocation: 0x20_0000,
                    base: 0x20_0000,
                    size: 0x8_0000,
                    committed: 0x8_0000,
                    kind: MEM_MAPPED,
                },
            ]
        );
        assert_eq!(window_map(std::iter::empty(), 0, 0xffff), (vec![], vec![]));
        // One allocation on both sides of a free run stays two entries.
        let split = [
            region(0, 0x1_0000, 0, MEM_RESERVE, MEM_PRIVATE),
            region(0x1_0000, 0x1_0000, 0, MEM_FREE, 0),
            region(0x2_0000, 0x1_0000, 0, MEM_RESERVE, MEM_PRIVATE),
        ];
        let (free, taken) = window_map(split.into_iter(), 0, 0x2_ffff);
        assert_eq!(free, vec![(0x1_0000, 0x1_0000)]);
        assert_eq!(
            taken.iter().map(|t| (t.base, t.size)).collect::<Vec<_>>(),
            vec![(0, 0x1_0000), (0x2_0000, 0x1_0000)]
        );
    }

    /// The report: the largest first, at most `n` of each, the lower address first among equals,
    /// and the owner said (or `-`).
    #[test]
    fn window_report_lists_the_largest_with_their_owner() {
        let free = [
            (0x1_0000, 0x10_0000),
            (0x40_0000, 0x1bc_cccc),
            (0x300_0000, 0x10_0000),
        ];
        let taken = [
            Taken {
                allocation: 0x100_0000,
                base: 0x100_0000,
                size: 0xb90_0000,
                committed: 0,
                kind: MEM_PRIVATE,
            },
            Taken {
                allocation: 0x7000_0000,
                base: 0x7000_0000,
                size: 0x20_0000,
                committed: 0x20_0000,
                kind: MEM_IMAGE,
            },
            Taken {
                allocation: 0x8000_0000,
                base: 0x8000_0000,
                size: 0x1_0000,
                committed: 0x1_0000,
                kind: MEM_MAPPED,
            },
        ];
        let owner = |t: &Taken| match t.kind {
            MEM_IMAGE => Some("driver.dll".to_owned()),
            MEM_PRIVATE => Some("title's 32-bit reservation".to_owned()),
            _ => None,
        };
        let lines = window_report(&free, &taken, 2, owner);
        assert_eq!(
            lines,
            vec![
                "free  0x000400000      27.8 MiB",
                "free  0x000010000       1.0 MiB",
                "taken 0x001000000     185.0 MiB, 0.0 MiB committed, private title's 32-bit reservation",
                "taken 0x070000000       2.0 MiB, 2.0 MiB committed, image driver.dll",
            ]
        );
        let lines = window_report(&free, &taken, 8, |_| None);
        assert_eq!(lines.len(), 6);
        assert_eq!(
            lines[5],
            "taken 0x080000000       0.1 MiB, 0.1 MiB committed, mapped -"
        );
        assert!(window_report(&[], &[], 32, |_| None).is_empty());
    }

    /// A walk of this process's low 4 GiB covers it whole: its free runs and allocations add up
    /// to the window, none overlap, and the report says at most 32 of each.
    #[test]
    fn the_hosts_low_window_is_mapped_whole() {
        let (lowest, highest) = address_range(ADDRESS_32BIT);
        let (free, taken) = window_map(host_regions(lowest, highest), lowest, highest);
        let mut parts: Vec<(usize, usize)> = free
            .iter()
            .copied()
            .chain(taken.iter().map(|t| (t.base, t.size)))
            .collect();
        parts.sort_unstable();
        let mut at = lowest;
        for (base, size) in parts {
            assert_eq!(base, at, "the parts follow one another");
            at = base + size;
        }
        assert_eq!(at, highest + 1);
        assert!(taken.iter().all(|t| t.committed <= t.size));
        assert!(window_report(&free, &taken, 32, |_| None).len() <= 64);
    }

    /// The process's own image is named by its file name only, with no folders.
    #[test]
    fn mapped_file_name_is_the_file_name_only() {
        let at = mapped_file_name as *const () as usize;
        let name = mapped_file_name(at).expect("our own image is mapped");
        assert!(!name.contains('\\') && !name.is_empty(), "{name}");
        assert!(name.to_ascii_lowercase().ends_with(".exe"), "{name}");
        // A free address has no file.
        assert_eq!(mapped_file_name(0x1_0000 - 0x1000), None);
    }

    const G: usize = 1 << 30;

    /// A title range of `size` bytes held at the first free place from `near`, far above the memory
    /// the other tests take from 4 GiB up, and its start.
    fn test_range(size: usize, near: usize) -> (title_range::Range, usize) {
        let mut requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: near as *mut c_void,
            HighestEndingAddress: (near + 16 * G - 1) as *mut c_void,
            Alignment: 0,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        // SAFETY: a fresh reservation, released at once; the parameter points at `requirements`.
        let at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                size,
                MEM_RESERVE,
                PAGE_NOACCESS,
                &mut parameter,
                1,
            )
        };
        assert!(!at.is_null(), "no free place for a test range");
        // SAFETY: just made.
        assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
        let range = title_range::Range::reserve(at as usize, at as usize + size);
        assert_eq!(range.held(), size, "another thread took part of the test range");
        (range, at as usize)
    }

    /// Whether a reservation of another library at `at` is made (released at once if it is).
    fn foreign_fits_at(at: usize, len: usize) -> bool {
        // SAFETY: a fresh reservation.
        let p = unsafe { VirtualAlloc(at as *const c_void, len, MEM_RESERVE, PAGE_NOACCESS) };
        // SAFETY: ours, if made.
        !p.is_null() && unsafe { VirtualFree(p, 0, MEM_RELEASE) } != 0
    }

    /// The title's requests in a held range: committed and watched, one on 2 MiB, one at an address
    /// it holds; a reservation of another library there (as CUDA's `cuInit` makes at
    /// 4 GiB-aligned places) is refused, and what the title frees is held again.
    #[test]
    fn title_requests_take_the_held_range_and_others_are_kept_out() {
        let (range, lo) = test_range(G, 100 * G);
        let hi = lo + G;
        let range = Mutex::new(Some(range));
        let foreign = foreign_fits_at(lo + G / 2, G / 4);
        assert!(!foreign, "another library's reservation was let into the range");
        let anywhere = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: (1usize << 32) as *mut c_void,
            HighestEndingAddress: ((1usize << 40) - 1) as *mut c_void,
            Alignment: 0,
        };
        let watched = MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH;
        let null = std::ptr::null_mut();
        let p = in_title_range(&range, null, 64 * MIB, watched, PAGE_READWRITE, &anywhere)
            .expect("the request was not placed in the range");
        assert!(!p.is_null() && (lo..hi).contains(&(p as usize)), "{p:p}");
        // SAFETY: committed read-write.
        unsafe { p.cast::<u8>().write(1) };
        let on_2m = MEM_ADDRESS_REQUIREMENTS { Alignment: 2 * MIB, ..anywhere };
        let q = in_title_range(&range, null, 16 * MIB, MEM_RESERVE, PAGE_NOACCESS, &on_2m)
            .expect("the request on 2 MiB was not placed in the range");
        let on = (q as usize).is_multiple_of(2 * MIB);
        assert!((lo..hi).contains(&(q as usize)) && on && q != p, "{q:p}");
        let fixed = (hi - 64 * MIB) as *mut c_void;
        let r = in_title_range(&range, fixed, MIB, MEM_RESERVE, PAGE_NOACCESS, &anywhere)
            .expect("the request at a held address was not made");
        assert_eq!(r, fixed);
        // 32-bit memory is not the range's.
        let low = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: std::ptr::null_mut(),
            HighestEndingAddress: u32::MAX as usize as *mut c_void,
            ..anywhere
        };
        assert!(in_title_range(&range, null, MIB, MEM_RESERVE, PAGE_NOACCESS, &low).is_none());
        for at in [p, q, r] {
            assert_ne!(virtual_free_in(&range, at, 0, MEM_RELEASE), 0);
        }
        assert!(!foreign_fits_at(p as usize, 64 << 10), "what the title freed was left to others");
    }

    /// The title's own `VirtualAlloc` of a reservation at an address the range holds (one it freed)
    /// is made, where the host's alone would be refused; others go to the host as they are.
    #[test]
    fn the_titles_virtual_alloc_reserves_at_held_addresses() {
        let (range, lo) = test_range(G, 104 * G);
        let range = Mutex::new(Some(range));
        let at = (lo + G / 2) as *mut c_void;
        assert!(!foreign_fits_at(at as usize, MIB), "the address is not held");
        let p = virtual_alloc_in(&range, at, MIB, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert_eq!(p, at, "a reservation at a held address was refused");
        // SAFETY: committed read-write.
        unsafe { p.cast::<u8>().write(1) };
        // Committing within it, and a request of the host's choice, as before.
        assert_eq!(virtual_alloc_in(&range, at, 4096, MEM_COMMIT, PAGE_READWRITE), at);
        let free = virtual_alloc_in(&range, std::ptr::null_mut(), MIB, MEM_RESERVE, PAGE_NOACCESS);
        assert!(!free.is_null() && !(lo..lo + G).contains(&(free as usize)));
        for p in [p, free] {
            assert_ne!(virtual_free_in(&range, p, 0, MEM_RELEASE), 0);
        }
        assert!(!foreign_fits_at(at as usize, MIB), "what the title freed was left to others");
    }

    /// Without the range (`LEONIDA_TITLE_RANGE=0`), requests go to the host as before.
    #[test]
    fn without_a_held_range_requests_go_as_before() {
        let anywhere = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: (1usize << 32) as *mut c_void,
            HighestEndingAddress: ((1usize << 40) - 1) as *mut c_void,
            Alignment: 0,
        };
        let none = Mutex::new(None);
        let null = std::ptr::null_mut();
        assert!(in_title_range(&none, null, MIB, MEM_RESERVE, PAGE_NOACCESS, &anywhere).is_none());
    }

    /// The console protections the title asks for, by whether the GPU only reads them.
    #[test]
    fn gpu_read_only_protections() {
        for (protect, read_only) in [
            (0x1004, true),  // CPU read-write, GPU read-only
            (0x1404, true),  // write-combined, GPU read-only
            (0x8404, true),  // write-combined, GPU execute-read
            (0x801, true),   // no access either side
            (0x2404, false), // garlic: GPU read-write
            (0x2004, false), // cached, GPU read-write
            (0x22004, false), // onion: GPU read-write, coherent
            (0x42404, false), // garlic, GPU uncached
            (0x4, false),    // the CPU alone
        ] {
            assert_eq!(gpu_read_only(protect), read_only, "{protect:#x}");
        }
    }

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(watched, 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used <= before.title_limit);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = leonida_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x78);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
        assert_eq!(std::mem::offset_of!(WorkingSet, kernel_pool_used), 0x48);
        assert_eq!(std::mem::offset_of!(WorkingSet, direct_storage_used), 0x50);
        assert_eq!(std::mem::offset_of!(WorkingSet, title_used_peak), 0x58);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_page_table), 0x60);
        assert_eq!(std::mem::offset_of!(WorkingSet, reserved), 0x68);
    }

    /// The statistics are written whole (0x78 bytes) and not a byte past.
    #[test]
    fn the_statistics_fill_the_whole_structure() {
        let mut room = [0xAAu8; 0x80];
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, room.as_mut_ptr().cast()), 1);
        assert_eq!(&room[0x78..], &[0xAA; 8], "written past the structure");
        // Every byte of it is told (the title's group, the kernel pool, the rest zero), none left.
        assert!(room[..0x78].iter().all(|&b| b != 0xAA), "{room:02x?}");
    }

    fn figures() -> Figures {
        Figures { limit: 8000 * MIB, optimal: 0, used: 3000 * MIB, peak: 5000 * MIB, physical_pages: 100 }
    }

    /// The first argument is a mask of partitions: the title's group for 0x20000001, the kernel
    /// pool for 0x20000008, both for both; nothing the mask leaves out is told.
    #[test]
    fn the_mask_picks_the_partitions_told() {
        let title = working_set(0x2000_0001, &figures());
        assert_eq!((title.title_limit, title.title_used), (8000 * MIB, 3000 * MIB));
        assert_eq!((title.title_used_peak, title.physical_pages), (5000 * MIB, 100));
        assert_eq!((title.kernel_pool_used, title.kernel_pool_limit), (0, 0));
        let kernel = working_set(0x2000_0008, &figures());
        assert_eq!((kernel.title_limit, kernel.title_used, kernel.physical_pages), (0, 0, 0));
        assert_eq!(kernel.kernel_pool_limit - kernel.kernel_pool_used, 16 << 20);
        assert!(kernel.kernel_pool_used > 0);
        let both = working_set(0x2000_0009, &figures());
        assert_eq!(both.title_limit, 8000 * MIB);
        assert_eq!(both.kernel_pool_used, kernel.kernel_pool_used);
        // A mask with no partition bit (an old caller): the title's.
        assert_eq!(working_set(0x2000_0000, &figures()).title_limit, 8000 * MIB);
        assert_eq!(working_set(0, &figures()).title_limit, 8000 * MIB);
    }

    /// Use is the title's own and never more than its limit; the optimal-bandwidth figures are told
    /// together or not at all.
    #[test]
    fn use_stays_within_the_limit_and_the_optimal_figures_agree() {
        let over = Figures { used: 9000 * MIB, ..figures() };
        let stats = working_set(0x2000_0001, &over);
        assert_eq!(stats.title_used, 8000 * MIB);
        assert!(stats.title_used_peak <= stats.title_limit);
        assert_eq!((stats.gpu_optimal_limit, stats.gpu_optimal_used), (0, 0), "standard mode");
        assert_eq!((stats.tools_limit, stats.tools_used), (0, 0));
    }

    #[test]
    fn the_title_s_own_memory_is_counted_as_it_commits_and_frees() {
        let memory = TitleMemory::default();
        memory.commit(0x1_0000_0000, 64 * MIB);
        memory.commit(0x1_0400_0000, 16 * MIB);
        memory.commit(0x2_0000_0000, 8 * MIB);
        memory.heap_taken(MIB);
        assert_eq!(memory.used(), 89 * MIB);
        // A release takes every commit inside the allocation, and no other.
        memory.remove(0x1_0000_0000, 128 * MIB);
        assert_eq!(memory.used(), 9 * MIB);
        memory.heap_freed(MIB);
        assert_eq!(memory.used(), 8 * MIB);
        assert_eq!(memory.peak(20 * MIB), 20 * MIB);
        assert_eq!(memory.peak(10 * MIB), 20 * MIB, "the peak does not fall");
    }

    /// A commit of bytes already committed adds nothing, one touching another joins it.
    #[test]
    fn a_recommit_is_not_counted_twice() {
        let memory = TitleMemory::default();
        let base = 0x1_0000_0000;
        memory.commit(base, 8 * MIB);
        memory.commit(base, 8 * MIB);
        assert_eq!(memory.used(), 8 * MIB);
        memory.commit(base + 4 * MIB, 8 * MIB);
        assert_eq!(memory.used(), 12 * MIB, "only the 4 MiB past the end are new");
        memory.commit(base + 12 * MIB, 4 * MIB);
        assert_eq!(memory.used(), 16 * MIB);
        // One range now: a decommit across the old joints takes it whole.
        memory.remove(base, 16 * MIB);
        assert_eq!(memory.used(), 0);
    }

    /// A decommit that covers several commits takes all of them and cuts the one at its edge.
    #[test]
    fn a_decommit_across_commits_takes_each_and_cuts_at_the_edges() {
        let memory = TitleMemory::default();
        let base = 0x1_0000_0000;
        memory.commit(base, 4 * MIB);
        memory.commit(base + 8 * MIB, 4 * MIB);
        memory.commit(base + 16 * MIB, 4 * MIB);
        // [2, 18) MiB: the tail of the first, all of the second, the head of the third.
        memory.remove(base + 2 * MIB, 16 * MIB);
        assert_eq!(memory.used(), 4 * MIB);
        // What is left is the first 2 MiB and the last 2 MiB.
        memory.commit(base + 2 * MIB, 2 * MIB);
        assert_eq!(memory.used(), 6 * MIB);
        memory.remove(base, 2 * MIB);
        assert_eq!(memory.used(), 4 * MIB);
    }

    /// A size of 0 is the whole allocation: the caller passes its extent.
    #[test]
    fn a_decommit_of_size_0_takes_the_whole_allocation() {
        let memory = TitleMemory::default();
        let base = 0x1_0000_0000;
        memory.commit(base, 4 * MIB);
        memory.commit(base + 8 * MIB, 4 * MIB);
        memory.commit(base + 64 * MIB, 4 * MIB); // another allocation
        memory.remove(base, 32 * MIB);
        assert_eq!(memory.used(), 4 * MIB);
    }

    /// The statistics' bytes: the console's 0x78 for a caller that passes a partition mask, the
    /// 0x50 older titles know for one that does not.
    #[test]
    fn a_caller_with_no_mask_gets_the_older_layout() {
        let mut room = [0xAAu8; 0x80];
        assert_eq!(XMemGetWorkingSetStatistics(1, room.as_mut_ptr().cast()), 1);
        assert!(room[..0x50].iter().any(|&b| b != 0xAA));
        assert_eq!(&room[0x50..], &[0xAA; 0x30], "written past the older layout");
    }

    /// The optimal-bandwidth part: told with its limit, its use the title's up to that limit.
    #[test]
    fn the_optimal_part_is_told_with_its_limit() {
        let f = Figures { optimal: 2000 * MIB, ..figures() };
        let stats = working_set(0x2000_0001, &f);
        assert_eq!((stats.gpu_optimal_limit, stats.gpu_optimal_used), (2000 * MIB, 2000 * MIB));
        let small = Figures { optimal: 2000 * MIB, used: 500 * MIB, ..figures() };
        assert_eq!(working_set(0x2000_0001, &small).gpu_optimal_used, 500 * MIB);
    }

    /// A 32-bit request is really placed in a held window: at its lowest place, with the bounds of
    /// `address_range`, and what is left stays held.
    #[test]
    fn a_32_bit_request_is_placed_inside_a_held_window() {
        // A window far from the low 4 GiB stands for [2 GiB, 4 GiB): the request's own bounds are
        // widened to it, as the range's bounds are all `take` looks at.
        let (range, lo) = test_range(256 * MIB, 118 * G);
        let range = Mutex::new(Some(range));
        let requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: lo as *mut c_void,
            HighestEndingAddress: (lo + 256 * MIB - 1) as *mut c_void,
            Alignment: 0,
        };
        let at = in_title_range(&range, std::ptr::null_mut(), 16 * MIB, MEM_RESERVE, PAGE_NOACCESS, &requirements)
            .expect("placed in the window");
        assert_eq!(at as usize, lo);
        let held = range.lock().unwrap().as_ref().unwrap().held();
        assert_eq!(held, 240 * MIB, "the rest of the window stays held");
        // SAFETY: the reservation the request made.
        assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
    }

    /// What the console's allocator waits for to fall back from 2 MiB to 64 KiB pages.
    #[test]
    fn a_refused_2_mib_commit_is_told_as_the_error_that_makes_the_title_retry() {
        for host in [ERROR_NOT_ENOUGH_MEMORY, ERROR_OUTOFMEMORY, ERROR_NOT_ENOUGH_QUOTA] {
            assert_eq!(two_mib_commit_error(host), ERROR_NO_SYSTEM_RESOURCES);
        }
        assert_eq!(two_mib_commit_error(ERROR_NO_SYSTEM_RESOURCES), 1450);
        assert_eq!(two_mib_commit_error(ERROR_COMMITMENT_LIMIT), 1455, "already a trigger");
        assert_eq!(two_mib_commit_error(87), 87, "a bad parameter is another answer");
    }

    /// A commit of 2 MiB pages the host refuses (more than the address space holds) ends with
    /// the error the title's fallback waits for, and a plain request keeps the host's.
    #[test]
    fn a_refused_2_mib_commit_sets_the_last_error() {
        use windows_sys::Win32::Foundation::GetLastError;
        let huge = 1usize << 39;
        let p = XMemVirtualAlloc(std::ptr::null_mut(), huge, MEM_RESERVE | MEM_COMMIT | PAGES_2M, GRAPHICS, PAGE_READWRITE);
        assert!(p.is_null());
        // SAFETY: plain thread state.
        let error = unsafe { GetLastError() };
        assert!(error == 1450 || error == 1455, "{error}");
    }

    #[test]
    fn pages_freed_while_mapped_are_told_from_the_ones_unmapped() {
        let pages = allocate(2);
        let reserved = XMemVirtualAlloc(std::ptr::null_mut(), 2 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!reserved.is_null());
        let slices: Vec<Slice> = pages.iter().map(|p| page_table().pages.get(p).cloned().unwrap()).collect();
        let mapped = |slices: &[Slice]| pages_still_mapped(&SHOWN.read().unwrap(), slices);
        assert_eq!(mapped(&slices), 0, "not mapped yet");
        assert_eq!(XMemMapPhysicalPages(reserved, 2, pages.as_ptr()), reserved);
        assert_eq!(mapped(&slices), 2);
        assert_eq!(XMemMapPhysicalPages(reserved, 2, std::ptr::null()), reserved);
        assert_eq!(mapped(&slices), 0, "unmapped");
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, "physical pages", &error, Some(&info));
        assert!(report.contains("4194304 bytes of physical pages"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, "virtual memory", &error, None);
        assert!(fallback.contains("4194304 bytes of virtual memory"));
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn the_32_bit_heap_gets_its_slices_in_address_order() {
        // As the title's heap: a 32-bit reservation of 64 KiB pages, all of
        // its pages from one call, mapped piece by piece in another order.
        // The title's own kind: reserve and 0x40000, no 64 KiB page bits.
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!base.is_null() && (base as usize) < 1 << 32);
        assert!(LOW_RESERVATIONS.lock().unwrap().iter().any(|r| r.0 == base as usize), "the reservation is known");
        let pages = allocate(4);
        let index = |number: usize| page_table().pages.get(&number).map(|s| s.index);
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        // The last two pages' place first, from the array's start.
        arrange(at(2) as usize, &pages[..2]);
        assert_eq!(XMemMapPhysicalPages(at(2), 2, pages.as_ptr()), at(2));
        arrange(base as usize, &pages[2..]);
        assert_eq!(XMemMapPhysicalPages(base, 2, pages[2..].as_ptr()), base);
        assert_eq!([index(pages[0]), index(pages[1]), index(pages[2]), index(pages[3])], [Some(2), Some(3), Some(0), Some(1)]);
        // Mapped already: nothing moves any more.
        arrange(base as usize, &pages[..2]);
        assert_eq!(index(pages[0]), Some(2));
        // SAFETY: mapped read-write.
        unsafe { at(3).cast::<u32>().write(7) };
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    #[test]
    fn arrange_forgets_the_slice_a_page_left_for_an_unowned_one() {
        // A page that moves to a slice no page has leaves its own slice
        // with no page either: a later page moved there in the same call
        // must not move the first one back.
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, GRAPHICS | ADDRESS_32BIT, PAGE_NOACCESS);
        assert!(!base.is_null() && (base as usize) < 1 << 32);
        let pages = allocate(4);
        let index = |number: usize| page_table().pages.get(&number).map(|s| s.index);
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        // Slice 1 has no page any more.
        assert_eq!(XMemFreePhysicalPages(1, &pages[1]), 1);
        // pages[2] goes from slice 2 to the free slice 1, then pages[3]
        // from slice 3 to slice 2, which pages[2] just left.
        arrange(at(1) as usize, &pages[2..]);
        assert_eq!([index(pages[2]), index(pages[3])], [Some(1), Some(2)]);
        assert_eq!(XMemFreePhysicalPages(1, &pages[0]), 1);
        assert_eq!(XMemFreePhysicalPages(2, pages[2..].as_ptr()), 1);
    }

    /// The two steps of a page-mapping copy: what the ranges are to show is looked up at the
    /// call; the pool mapped to other pages before the mapping is done changes nothing of it. A
    /// page that shows the same page already stays mapped, and a source of 0 unmaps.
    #[test]
    fn page_mappings_done_later_show_what_the_pool_showed_at_the_call() {
        let mut pages = [0usize; 4];
        let mut n = 4;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let reserve = |count: usize| XMemVirtualAlloc(std::ptr::null_mut(), count * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        let (pool, heap) = (reserve(2), reserve(3));
        assert!(!pool.is_null() && !heap.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(pool, 2, pages.as_ptr()), pool);
        // SAFETY: mapped read-write.
        unsafe {
            pool.cast::<u8>().write(11);
            at(pool, 1).cast::<u8>().write(22);
        }
        let later = map_aliases_later(&[(heap as u64, pool as u64, (2 * PAGE) as u64)]);
        // The title goes on: other pages in the pool, written with other bytes.
        assert_eq!(XMemMapPhysicalPages(pool, 2, pages[2..].as_ptr()), pool);
        // SAFETY: mapped read-write.
        unsafe {
            pool.cast::<u8>().write(33);
            at(pool, 1).cast::<u8>().write(44);
        }
        assert_eq!(query(heap).host.State, MEM_RESERVE);
        assert!(later());
        // SAFETY: mapped by the copy.
        unsafe {
            assert_eq!(heap.cast::<u8>().read(), 11);
            assert_eq!(at(heap, 1).cast::<u8>().read(), 22);
        }
        assert_eq!(query(at(heap, 2)).host.State, MEM_RESERVE);
        // The same again: both pages show what they are to show and stay as they are.
        assert_eq!(XMemMapPhysicalPages(pool, 2, pages.as_ptr()), pool);
        let before = ALIAS_PAGES[1].load(Ordering::Relaxed);
        assert!(map_aliases_later(&[(heap as u64, pool as u64, (2 * PAGE) as u64)])());
        if alias_same() {
            assert!(ALIAS_PAGES[1].load(Ordering::Relaxed) >= before + 2);
        }
        // SAFETY: still mapped.
        unsafe { assert_eq!(heap.cast::<u8>().read(), 11) };
        // A source of 0 unmaps; a source that shows nothing fails and maps nothing after it.
        assert!(map_aliases_later(&[(at(heap, 1) as u64, 0, PAGE as u64)])());
        assert_eq!(query(at(heap, 1)).host.State, MEM_RESERVE);
        // SAFETY: the first page stays.
        unsafe { assert_eq!(heap.cast::<u8>().read(), 11) };
        assert_eq!(XMemMapPhysicalPages(pool, 2, std::ptr::null()), pool);
        assert!(!map_aliases_later(&[(at(heap, 2) as u64, pool as u64, PAGE as u64)])());
        assert_eq!(query(at(heap, 2)).host.State, MEM_RESERVE);
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(1) };
        let first = a as usize;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                // (Once at least: the mapping thread may be done before this
                // one's first turn.)
                while reads == 0 || !stop.load(Ordering::Relaxed) {
                    let _reading = leonida_gpu::title_memory_reading();
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The same pages at the same address: the view goes and comes
            // back, with the same bytes.
            assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A title thread that reads and writes a page of a view while other
    /// pages of the view are unmapped and mapped again, as the console lets
    /// it: the page was never given up.
    #[test]
    fn a_title_thread_goes_on_using_the_rest_of_a_view() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let pages = allocate(4);
        for _ in 0..200 {
            // A new reservation each time: the pieces of a view cut up stay
            // cut up.
            let a = XMemVirtualAlloc(
                std::ptr::null_mut(),
                4 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!a.is_null());
            assert_eq!(XMemMapPhysicalPages(a, 4, pages.as_ptr()), a);
            let (first, stop) = (a as usize, AtomicBool::new(false));
            // SAFETY: mapped read-write.
            unsafe { (first as *mut u64).write_volatile(0) };
            std::thread::scope(|s| {
                let title = s.spawn(|| {
                    let mut n = 0u64;
                    // SAFETY (the block): the first page is the title's all
                    // the time; a fault would end the process.
                    unsafe {
                        while !stop.load(Ordering::Relaxed) {
                            assert_eq!((first as *const u64).read_volatile(), n);
                            n += 1;
                            (first as *mut u64).write_volatile(n);
                        }
                    }
                    n
                });
                // SAFETY: as above.
                while !title.is_finished() && unsafe { (first as *const u64).read_volatile() } < 100 {}
                for page in [3, 2, 1] {
                    let at = a.wrapping_byte_add(page * PAGE);
                    assert_eq!(XMemMapPhysicalPages(at, 1, std::ptr::null()), at);
                    assert_eq!(XMemMapPhysicalPages(at, 1, pages[page..].as_ptr()), at);
                }
                stop.store(true, Ordering::Relaxed);
                assert!(title.join().expect("the title's thread never faulted") > 0);
            });
            assert_eq!(XMemMapPhysicalPages(a, 4, std::ptr::null()), a);
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    /// Many pages in one call: mapped, moved over each other's addresses,
    /// given twice in one list, copied by the GPU's mappings and unmapped.
    #[test]
    fn a_scatter_of_many_pages_is_what_one_after_the_other_is() {
        const N: usize = 200;
        let pages = allocate(N);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 2 * N * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        let at = |k: usize| (a + k * PAGE) as *mut c_void;
        let first = |k: usize| at(k).cast::<u64>();
        for round in 0..4_usize {
            // Every address shows another page each round.
            let to: Vec<*mut c_void> = (0..N).map(|i| at((i + 7 * round) % N)).collect();
            assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), N, pages.as_ptr()), 1);
            for i in 0..N {
                // SAFETY: mapped read-write.
                unsafe {
                    if round > 0 {
                        assert_eq!(first((i + 7 * round) % N).read(), (1000 * (round - 1) + i) as u64);
                    }
                    first((i + 7 * round) % N).write((1000 * round + i) as u64);
                }
            }
        }
        // The GPU's copies of the mappings, in ranges and one by one; a page
        // mapped from one the same call has mapped shows the same.
        let half = (N / 2 * PAGE) as u64;
        let (from, to) = (a as u64, at(N) as u64);
        assert!(map_aliases(&[(to, from, half), (to + half, to, half)]));
        for k in 0..N / 2 {
            // SAFETY: mapped read-write.
            unsafe {
                assert_eq!(first(N + k).read(), first(k).read());
                assert_eq!(first(N + N / 2 + k).read(), first(k).read());
                first(N + k).write(5);
                assert_eq!(first(k).read(), 5);
            }
        }
        // An address twice: the last one counts; page 0 unmaps.
        let to = [at(0), at(1), at(0), at(2), at(3), at(0)];
        let what = [pages[5], pages[6], 0, 0, pages[7], pages[8]];
        assert_eq!(XMemMapPhysicalPagesScatter(to.as_ptr(), 6, what.as_ptr()), 1);
        assert_eq!(query(at(2)).host.State, MEM_RESERVE);
        // SAFETY: mapped read-write; the same page at both.
        unsafe {
            first(0).write(77);
            assert_eq!(XMemMapPhysicalPagesScatter([at(2), at(4), at(6)].as_ptr(), 3, [pages[8]; 3].as_ptr()), 1);
            assert_eq!((first(2).read(), first(4).read(), first(6).read()), (77, 77, 77));
        }
        // A page the title does not own.
        assert_eq!(XMemMapPhysicalPagesScatter([at(0), at(1)].as_ptr(), 2, [pages[0], 1].as_ptr()), 0);
        // All gone, also parts of a larger view.
        assert_eq!(XMemMapPhysicalPages(at(0), 4, std::ptr::null()), at(0));
        // SAFETY: placeholders of ours, nothing mapped in them.
        unsafe { VirtualFree(at(0), 4 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */) };
        assert_eq!(XMemMapPhysicalPages(at(0), 4, pages.as_ptr()), at(0));
        assert!(map_aliases(&[(a as u64, 0, (2 * N * PAGE) as u64)]));
        assert!((0..2 * N).all(|k| query(at(k)).host.State == MEM_RESERVE));
        assert!(physical().views.range(a..a + 2 * N * PAGE).next().is_none());
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    /// Pages keep what they hold however often they are mapped, moved and
    /// unmapped without a commit or a split of their own.
    #[test]
    fn pages_mapped_again_hold_what_they_held() {
        let pages = allocate(3);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 8 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!a.is_null());
        let at = |k: usize| a.wrapping_byte_add(k * PAGE);
        for round in 0..6_usize {
            for (k, page) in pages.iter().enumerate() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, page), to);
                let first = to.cast::<u64>();
                // SAFETY: mapped read-write; the far end of the page too.
                unsafe {
                    if round > 0 {
                        assert_eq!(first.read(), (round * 16 + k - 16) as u64);
                        assert_eq!(first.add(PAGE / 8 - 1).read(), k as u64);
                    }
                    first.write((round * 16 + k) as u64);
                    first.add(PAGE / 8 - 1).write(k as u64);
                }
            }
            for k in 0..pages.len() {
                let to = at((round + 2 * k) % 8);
                assert_eq!(XMemMapPhysicalPages(to, 1, std::ptr::null()), to);
                assert_eq!(query(to).host.State, MEM_RESERVE);
            }
            // The title joins what it unmapped: the next view splits it anew.
            if round == 3 {
                // SAFETY: placeholders of ours, nothing mapped in them.
                unsafe {
                    VirtualFree(a, 8 * PAGE, MEM_RELEASE | 1 /* MEM_COALESCE_PLACEHOLDERS */)
                };
            }
        }
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// What a title that maps and unmaps pages all the time costs the
    /// workers that write others: 24 threads look pages up, fill one and
    /// tell of it, as a request does, while one maps.
    /// `cargo test --release -p leonida-hle --lib map_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn map_bench() {
        use std::sync::atomic::AtomicU64;
        use std::time::{Duration, Instant};
        let pages = allocate(1024);
        let a = XMemVirtualAlloc(std::ptr::null_mut(), 1024 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        for mapping in [false, true] {
            let (done, waited, worst, maps) =
                (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
            let until = Instant::now() + Duration::from_secs(3);
            std::thread::scope(|s| {
                if mapping {
                    s.spawn(|| {
                        let at: Vec<*mut c_void> = (0..256).map(|i| (a + i * PAGE) as *mut c_void).collect();
                        while Instant::now() < until {
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, pages.as_ptr()), 1);
                            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 256, std::ptr::null()), 1);
                            maps.fetch_add(512, Ordering::Relaxed);
                        }
                    });
                }
                for t in 0..24 {
                    let (pages, done, waited, worst) = (&pages, &done, &waited, &worst);
                    s.spawn(move || {
                        let mut i = 256 + t * 16;
                        while Instant::now() < until {
                            let page = &pages[i..=i];
                            i = if i == 256 + t * 16 + 15 { 256 + t * 16 } else { i + 1 };
                            let began = Instant::now();
                            assert!(pages_known(page, 0, PAGE));
                            let mut window = page_window(page, 0, PAGE).unwrap();
                            let looked = began.elapsed();
                            window.bytes().fill(t as u8);
                            let began = Instant::now();
                            pages_written(page, 0, PAGE);
                            let took = (looked + began.elapsed()).as_nanos() as u64;
                            waited.fetch_add(took, Ordering::Relaxed);
                            worst.fetch_max(took, Ordering::Relaxed);
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
            let n = done.load(Ordering::Relaxed).max(1);
            println!(
                "mapping {mapping}: {:.0} requests/s, {:.1} us of each on lookups and notices (worst {:.1} ms); {:.0} maps/s",
                n as f64 / 3.0,
                waited.load(Ordering::Relaxed) as f64 / n as f64 / 1e3,
                worst.load(Ordering::Relaxed) as f64 / 1e6,
                maps.load(Ordering::Relaxed) as f64 / 3.0
            );
        }
        assert_eq!(XMemFreePhysicalPages(1024, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// The bytes of one page, through a view of our own.
    fn page_bytes(page: usize) -> Vec<u8> {
        let slice = page_table().pages.get(&page).cloned().expect("known page");
        View::map(&slice, 1).expect("mapped").bytes().to_vec()
    }

    /// Four pages mapped one by one, then at one stretch: one view in place
    /// of the four placeholders their views left (joined first).
    #[test]
    fn consecutive_pages_replace_separate_placeholders() {
        let pages = allocate(4);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);
        for (index, page) in pages.iter().enumerate() {
            assert_eq!(XMemMapPhysicalPages(at(index), 1, page), at(index));
            // SAFETY: a live, writable view of this page.
            unsafe { at(index).cast::<u8>().write(index as u8 + 1) };
        }
        assert_eq!(XMemMapPhysicalPages(base, 4, pages.as_ptr()), base, "one view over four placeholders");
        assert_eq!(physical().views.get(&(base as usize)).map(|v| v.0), Some(4 * PAGE), "one view");
        for index in 0..4 {
            // SAFETY: the run was mapped above.
            assert_eq!(unsafe { at(index).cast::<u8>().read() }, index as u8 + 1);
        }
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    #[test]
    fn section_sizes_come_from_the_switch() {
        assert_eq!(pages_per_section(None), usize::MAX);
        assert_eq!(pages_per_section(Some("0")), usize::MAX);
        assert_eq!(pages_per_section(Some("off")), usize::MAX);
        assert_eq!(pages_per_section(Some("2")), 32);
        assert_eq!(pages_per_section(Some(" 16 ")), 256);
    }

    /// (`LEONIDA_SECTION_MB`) An allocation of more pages than a section
    /// holds is several sections: mapped at one stretch it is a view a
    /// section, and the bytes are in the pages their numbers say, whichever
    /// side of a cut; a DirectStorage write over the cut shows through the
    /// views, with no window in place over it; the page behind the cut
    /// shows at a second address too; and a run inside one section maps
    /// over the two placeholders the cut's views left.
    #[test]
    fn a_large_allocation_is_several_sections() {
        let was = TEST_SECTION_PAGES.replace(Some(16));
        let per = section_pages();
        let n = per + 3;
        let pages = allocate(n);
        let lengths: Vec<usize> = runs(&pages, 0, n * PAGE).expect("known pages").iter().map(|&(_, n)| n).collect();
        assert_eq!(lengths, vec![per, 3]);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(!base.is_null());
        let at = |page: usize| base.wrapping_byte_add(page * PAGE).cast::<u8>();
        let cut = &pages[per - 2..per + 2];
        assert_eq!(XMemMapPhysicalPages(base, 4, cut.as_ptr()), base);
        let views = |n: usize| -> Vec<usize> {
            let physical = physical();
            physical.views.range(base as usize..base as usize + n * PAGE).map(|(_, v)| v.0 / PAGE).collect()
        };
        assert_eq!(views(4), vec![2, 2], "a view a section");
        for page in 0..4 {
            // SAFETY: mapped read-write.
            unsafe {
                at(page).write(10 + page as u8);
                at(page).add(PAGE - 1).write(20 + page as u8);
            }
            let bytes = page_bytes(cut[page]);
            assert_eq!((bytes[0], bytes[PAGE - 1]), (10 + page as u8, 20 + page as u8), "page {page}");
        }
        assert!(write_physical(&cut[1..], PAGE - 2, &[1, 2, 3, 4]));
        // SAFETY: mapped.
        let seen = unsafe { [at(1).add(PAGE - 2).read(), at(1).add(PAGE - 1).read(), at(2).read(), at(2).add(1).read()] };
        assert_eq!(seen, [1, 2, 3, 4]);
        assert!(page_window(&cut[1..3], 0, 2 * PAGE).is_none(), "no window in place over a cut");
        assert!(page_window(&cut[..2], 0, 2 * PAGE).is_some());
        let other = XMemVirtualAlloc(std::ptr::null_mut(), PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
        assert!(map_alias(other as u64, at(2) as u64, PAGE as u64));
        // SAFETY: mapped.
        assert_eq!(unsafe { other.cast::<u8>().read() }, 3);
        assert!(map_alias(other as u64, 0, PAGE as u64));
        // Four pages of the first section where the cut's two views were.
        assert_eq!(XMemMapPhysicalPages(base, 4, pages.as_ptr()), base);
        assert_eq!(views(4), vec![4], "one view over the two placeholders");
        assert_eq!(XMemMapPhysicalPages(base, 4, std::ptr::null()), base);
        assert_eq!(XMemFreePhysicalPages(n, pages.as_ptr()), 1);
        TEST_SECTION_PAGES.set(was);
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages say where the title has them mapped, byte for byte (after
    /// fork PR #571's test; its runs are whole pages).
    #[test]
    fn pages_say_where_they_are_mapped() {
        let pages = allocate(3);
        let reserve = |n: usize| {
            let at = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
            assert!(!at.is_null());
            at
        };
        // `b` keeps a page unmapped at either end, so that no run at `b`
        // ever touches one at `a`, wherever the host puts the two.
        let (a, b) = (reserve(3), reserve(4));
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
        // All three at `a`; the last two at `b`, from its second page on.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let second = b.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
        let (a, second) = (a as usize, second as usize);
        let sorted = |mut runs: Vec<(usize, usize)>| {
            runs.sort_unstable();
            runs
        };
        assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
        // A request for part of a page names those bytes alone.
        assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
        // Across two pages, shown at two addresses each: one run at each.
        assert_eq!(
            shown_at(&pages, PAGE + 1, PAGE),
            sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
        );
        // A page unmapped in the middle of a view: the rest still shows.
        let middle = (a + PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        assert_eq!(
            shown_at(&pages, 0, 3 * PAGE),
            sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
        );
        // Too few pages for the bytes: nothing (the write fails too).
        assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
        for (at, n) in [(a, 3), (second, 2)] {
            let at = at as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
        }
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_is_busy_from_a_quarter_of_the_time_to_a_twentieth() {
        let ms = std::time::Duration::from_millis;
        assert!(!busy_after(false, ms(60), ms(250)) && busy_after(false, ms(70), ms(250)));
        assert!(busy_after(true, ms(15), ms(250)) && !busy_after(true, ms(12), ms(250)));
        // A window without a call, then one short one.
        assert!(!busy_after(true, ms(5), ms(4000)));
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn placeholder_replace_registers_write_combined_and_gpu_read_only() {
        let base = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * PAGE,
            MEM_RESERVE | PAGES_64K,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_NOACCESS,
        );
        assert!(!base.is_null());
        let at = |page: usize| base.wrapping_byte_add(page * PAGE);

        // 0: CPU RW + GPU RO (0x1004)
        // 1: WC + GPU execute-read / RO (0x8404)
        // 2: WC + GPU RW (0x2404)
        // 3: CPU cached + GPU RW (0x2004)
        let protects = [0x1004u32, 0x8404, 0x2404, 0x2004];
        for (page, protect) in protects.iter().enumerate() {
            let p = XMemVirtualAlloc(
                at(page),
                PAGE,
                MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | PAGES_64K,
                GRAPHICS | ADDRESS_32BIT,
                *protect,
            );
            assert_eq!(p, at(page));
        }

        let wc: Vec<bool> = (0..4)
            .map(|page| leonida_gpu::title_memory_is_write_combined(at(page) as usize, PAGE))
            .collect();
        let ro: Vec<bool> = (0..4)
            .map(|page| leonida_gpu::title_memory_is_gpu_read_only(at(page) as usize, PAGE))
            .collect();
        assert_eq!(wc, vec![false, true, true, false]);
        assert_eq!(ro, vec![true, true, false, false]);

        assert_ne!(title_virtual_free(base, 0, MEM_RELEASE), 0);
        for page in 0..4 {
            assert!(
                !leonida_gpu::title_memory_is_write_combined(at(page) as usize, PAGE),
                "WC cleared on page {page}"
            );
            assert!(
                !leonida_gpu::title_memory_is_gpu_read_only(at(page) as usize, PAGE),
                "GPU RO cleared on page {page}"
            );
        }
    }
}

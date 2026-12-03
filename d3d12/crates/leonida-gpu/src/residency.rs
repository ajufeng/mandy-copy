//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        count(SAID_FAILED);
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    count(SAID_PASSES);
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        count(SAID_PASSES_REFUSED_FAILURE);
        return false;
    }
    let admitted = has_upload_reserve(sample_commit(now), bake);
    if !admitted {
        count(SAID_PASSES_REFUSED_RESERVE);
    }
    admitted
}

/// What this module said since the start, for the memory lines ([`line`]):
/// looks once a second ([`refresh`]), those under pressure, those of them
/// with commit above where pressure by commit begins (4 GiB: the pressure was
/// physical memory's), those with commit under [`critical_commit`]'s 1.5 GiB;
/// texture passes asked for and refused for a failed allocation and for the
/// reserve ([`admit_texture_pass`]); new staging buffers asked for and
/// refused likewise ([`allow_staging_growth`]); allocations that failed for
/// want of memory; questions whether commit is critical and how often it was.
static SAID: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
const SAID_LOOKS: usize = 0;
const SAID_PRESSURED: usize = 1;
const SAID_PRESSURED_PHYSICAL: usize = 2;
const SAID_LOOKS_CRITICAL: usize = 3;
const SAID_PASSES: usize = 4;
const SAID_PASSES_REFUSED_FAILURE: usize = 5;
const SAID_PASSES_REFUSED_RESERVE: usize = 6;
const SAID_GROWTH: usize = 7;
const SAID_GROWTH_REFUSED_FAILURE: usize = 8;
const SAID_GROWTH_REFUSED_RESERVE: usize = 9;
const SAID_FAILED: usize = 10;
const SAID_CRITICAL_ASKED: usize = 11;
const SAID_CRITICAL: usize = 12;
/// The least physical memory free and the least commit left that [`refresh`]
/// has seen.
static LEAST: [AtomicU64; 2] = [const { AtomicU64::new(u64::MAX) }; 2];

fn count(what: usize) {
    SAID[what].fetch_add(1, Ordering::Relaxed);
}

/// The memory lines' line of what this module said since the start
/// ([`SAID`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn line() {
    let n: Vec<u64> = SAID.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let least = |i: usize| match LEAST[i].load(Ordering::Relaxed) {
        u64::MAX => 0,
        bytes => bytes >> 20,
    };
    tracing::info!(
        "memory, the PC's (residency), since the start: {} looks a second apart, {} under pressure ({} of them with more than 4 GiB left to commit: \
         by physical memory alone), {} with less than 1.5 GiB left to commit; the least seen: {} MB of physical memory free, {} MB left to commit; \
         texture passes asked for {}, refused {} after a failed allocation and {} for the reserve; new staging buffers ahead asked for {}, refused {} \
         and {}; allocations failed for want of memory {}; commit critical in {} of {} questions; now {} (LEONIDA_COMMIT_FLOOR: {})",
        n[SAID_LOOKS],
        n[SAID_PRESSURED],
        n[SAID_PRESSURED_PHYSICAL],
        n[SAID_LOOKS_CRITICAL],
        least(0),
        least(1),
        n[SAID_PASSES],
        n[SAID_PASSES_REFUSED_FAILURE],
        n[SAID_PASSES_REFUSED_RESERVE],
        n[SAID_GROWTH],
        n[SAID_GROWTH_REFUSED_FAILURE],
        n[SAID_GROWTH_REFUSED_RESERVE],
        n[SAID_FAILED],
        n[SAID_CRITICAL],
        n[SAID_CRITICAL_ASKED],
        if pressured() { "under pressure" } else { "not under pressure" },
        crate::resource::commit_floor_note(),
    );
}

/// The commit the system has left, sampled at most 32 ms ago.
pub(crate) fn available_commit() -> u64 {
    sample_commit(crate::host::coarse_ms())
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    count(SAID_GROWTH);
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        count(SAID_GROWTH_REFUSED_FAILURE);
        return false;
    }
    let allowed = has_growth_reserve(sample_commit(now), bake);
    if !allowed {
        count(SAID_GROWTH_REFUSED_RESERVE);
    }
    allowed
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile);
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    let pressure = next_pressure(was, physical, commit);
    count(SAID_LOOKS);
    if pressure {
        count(SAID_PRESSURED);
        if commit > 4 * GIB {
            count(SAID_PRESSURED_PHYSICAL);
        }
    }
    if commit < 1536 * MIB {
        count(SAID_LOOKS_CRITICAL);
    }
    LEAST[0].fetch_min(physical, Ordering::Relaxed);
    LEAST[1].fetch_min(commit, Ordering::Relaxed);
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    let critical = now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB;
    count(SAID_CRITICAL_ASKED);
    if critical {
        count(SAID_CRITICAL);
    }
    critical
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

/// Leonida: a hard minimum working set for the process, `LEONIDA_MIN_WORKING_SET_MB` (unset or 0: none, as
/// before; opt-in), asked for once when the host device is made: Windows then keeps at least that much of the
/// game in the PC's memory, for the rest of the run. It only keeps pages that are in memory from being taken
/// out; nothing is read in or locked. At most half of the PC's physical memory is asked for; a refusal
/// (privilege, too little memory free) is a warning and changes nothing.
/// The limits Windows holds are read first, and only the minimum changes (a soft minimum, of any size, becomes the
/// hard one asked for): the maximum, and whether it is enforced, stay as they are. A soft maximum without
/// [`ROOM_ABOVE_MINIMUM`] above the minimum (Windows' own is 1.4 MB) is raised to that, as Windows refuses one at the
/// minimum; a minimum that does not fit under an enforced maximum is declined with a warning, and an enforced
/// minimum that is already as large is left. The limits are read back, and a minimum that is not in force is a
/// warning (a job object may hold a process's limits: `d3d12/docs/findings.md`).
/// What it costs: that memory is not other programs' while the game runs, and the PC's free memory is lower,
/// so [`pressured`] comes sooner (it limits texture prefetch).
///
/// On a 16 GB laptop (RTX 5060, 2 December 2026) Windows kept about 5 GB of the game's ~21 GB of private
/// memory in memory, the PC read pages in at ~110 MB/s, and page-ins were part of what the submitting thread
/// waited for (a WPR capture). With 6,144 MB kept, by turns of 15 s in one run: the submitting thread's work
/// 1.8 ms less a frame and the card's idle 3.2 ms less (90 % intervals 0.7-3.4 and 0.8-5.8); the frame's
/// median -1.1 ms did not clear 0. Across separate runs of the same walk: 55.0 and 55.4 ms a frame median
/// against 62.4 and 62.7 without (`d3d12/docs/findings.md`, "Memory on a 16 GB laptop"). Those runs set the
/// maximum to the PC's physical memory as well; with the maximum kept they have not been taken again.
pub(crate) fn keep_working_set_minimum() {
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Ok(text) = std::env::var("LEONIDA_MIN_WORKING_SET_MB") else {
        return;
    };
    let Ok(asked) = text.trim().parse::<u64>() else {
        tracing::warn!(value = %text, "LEONIDA_MIN_WORKING_SET_MB is not a number of MB: no minimum working set");
        return;
    };
    if asked == 0 {
        return;
    }
    let Some(total) = memory_status().map(|s| s.ullTotalPhys) else {
        tracing::warn!("the PC's memory could not be read: no minimum working set (LEONIDA_MIN_WORKING_SET_MB)");
        return;
    };
    let Some((bytes, cut)) = working_set_minimum(asked, total) else {
        return;
    };
    // SAFETY: the pseudo-handle of our own process.
    match hold_minimum(unsafe { GetCurrentProcess() }, bytes) {
        Ok(Asked { plan: MinimumPlan::Set(_), before, after }) if in_force(bytes, after) => tracing::info!(
            mb = bytes >> 20,
            cut_to_half_the_memory = cut,
            maximum_mb = after.max >> 20,
            maximum_before_mb = before.max >> 20,
            maximum_enforced = after.hard_max,
            "at least this much of the game is kept in the PC's memory (LEONIDA_MIN_WORKING_SET_MB)"
        ),
        Ok(Asked { plan: MinimumPlan::Set(_), after, .. }) => tracing::warn!(
            mb = bytes >> 20,
            minimum_mb = after.min >> 20,
            minimum_enforced = after.hard_min,
            "Windows took the minimum working set and does not hold it (LEONIDA_MIN_WORKING_SET_MB)"
        ),
        Ok(Asked { plan: MinimumPlan::Held, after, .. }) => tracing::info!(
            mb = bytes >> 20,
            held_mb = after.min >> 20,
            "a minimum working set at least this large is in force already: left as it is (LEONIDA_MIN_WORKING_SET_MB)"
        ),
        Ok(Asked { plan: MinimumPlan::AboveHardMaximum, after, .. }) => tracing::warn!(
            mb = bytes >> 20,
            maximum_mb = after.max >> 20,
            "the process's enforced maximum working set leaves no room for the minimum asked for \
             (LEONIDA_MIN_WORKING_SET_MB): left as before"
        ),
        Err((step, error)) => tracing::warn!(
            mb = bytes >> 20,
            step,
            %error,
            "the minimum working set is not in force, or could not be checked (LEONIDA_MIN_WORKING_SET_MB)"
        ),
    }
}

/// A process's working-set limits, in bytes, and which of them Windows enforces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkingSetLimits {
    min: u64,
    max: u64,
    hard_min: bool,
    hard_max: bool,
}

/// What asking for a hard minimum comes to, given the limits a process has.
#[derive(Debug, PartialEq, Eq)]
enum MinimumPlan {
    /// These limits are asked for.
    Set(WorkingSetLimits),
    /// A hard minimum at least as large is in force.
    Held,
    /// The maximum is enforced and leaves no room for it.
    AboveHardMaximum,
}

/// How far above the minimum the maximum is at least: Windows refuses 0 to 6 pages and takes 7 (seen on Windows 11
/// 26300).
const ROOM_ABOVE_MINIMUM: u64 = 64 << 10;

fn minimum_plan(bytes: u64, now: WorkingSetLimits) -> MinimumPlan {
    if in_force(bytes, now) {
        return MinimumPlan::Held;
    }
    let max = now.max.max(bytes.saturating_add(ROOM_ABOVE_MINIMUM));
    if now.hard_max && max > now.max {
        return MinimumPlan::AboveHardMaximum;
    }
    MinimumPlan::Set(WorkingSetLimits { min: bytes, max, hard_min: true, hard_max: now.hard_max })
}

/// The limits Windows holds for `process`.
fn working_set_limits(process: windows_sys::Win32::Foundation::HANDLE) -> std::io::Result<WorkingSetLimits> {
    use windows_sys::Win32::System::Memory::{
        GetProcessWorkingSetSizeEx, QUOTA_LIMITS_HARDWS_MAX_ENABLE, QUOTA_LIMITS_HARDWS_MIN_ENABLE,
    };
    let (mut min, mut max, mut flags) = (0usize, 0usize, 0u32);
    // SAFETY: a process handle of the caller's; out pointers to locals.
    if unsafe { GetProcessWorkingSetSizeEx(process, &mut min, &mut max, &mut flags) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(WorkingSetLimits {
        min: min as u64,
        max: max as u64,
        hard_min: flags & QUOTA_LIMITS_HARDWS_MIN_ENABLE != 0,
        hard_max: flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE != 0,
    })
}

/// Whether a hard minimum of `bytes` is in force.
fn in_force(bytes: u64, limits: WorkingSetLimits) -> bool {
    limits.hard_min && limits.min >= bytes
}

/// What came of asking for a minimum, and the limits before and after.
struct Asked {
    plan: MinimumPlan,
    before: WorkingSetLimits,
    after: WorkingSetLimits,
}

/// Asks for a hard minimum of `bytes` for `process`, its maximum kept ([`minimum_plan`]), and reads the limits back.
/// An error names the step it is of.
fn hold_minimum(
    process: windows_sys::Win32::Foundation::HANDLE,
    bytes: u64,
) -> Result<Asked, (&'static str, std::io::Error)> {
    use windows_sys::Win32::System::Memory::{
        QUOTA_LIMITS_HARDWS_MAX_DISABLE, QUOTA_LIMITS_HARDWS_MAX_ENABLE, QUOTA_LIMITS_HARDWS_MIN_ENABLE,
        SetProcessWorkingSetSizeEx,
    };
    let before = working_set_limits(process).map_err(|error| ("reading the limits", error))?;
    let plan = minimum_plan(bytes, before);
    let mut after = before;
    if let MinimumPlan::Set(limits) = plan {
        // A call that says a larger enforced maximum raises it without an error, so the plan never says one: the
        // maximum passed is the one in force, or a soft one's rise, with the enforcement it had.
        let maximum = if limits.hard_max { QUOTA_LIMITS_HARDWS_MAX_ENABLE } else { QUOTA_LIMITS_HARDWS_MAX_DISABLE };
        let flags = QUOTA_LIMITS_HARDWS_MIN_ENABLE | maximum;
        // SAFETY: a process handle of the caller's; sizes in bytes.
        let ok =
            unsafe { SetProcessWorkingSetSizeEx(process, limits.min as usize, limits.max as usize, flags) } != 0;
        if !ok {
            return Err(("asking for the minimum", std::io::Error::last_os_error()));
        }
        after = working_set_limits(process).map_err(|error| ("reading the limits back", error))?;
    }
    Ok(Asked { plan, before, after })
}

/// The minimum working set to ask for, in bytes, for `asked_mb` MiB on a PC of `total` bytes of physical
/// memory, and whether it was cut to half of that (in whole 64 KiB, as Windows counts in pages and is asked what it
/// holds); none for nothing.
fn working_set_minimum(asked_mb: u64, total: u64) -> Option<(u64, bool)> {
    let asked = asked_mb.saturating_mul(MIB);
    let most = (total / 2) & !((64 << 10) - 1);
    let bytes = asked.min(most);
    (bytes > 0).then_some((bytes, asked > most))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }

    #[test]
    fn a_working_set_minimum_is_what_is_asked_and_at_most_half_the_memory() {
        assert_eq!(working_set_minimum(0, 16 * GIB), None, "nothing asked");
        assert_eq!(working_set_minimum(6144, 16 * GIB), Some((6 * GIB, false)));
        assert_eq!(working_set_minimum(8192, 16 * GIB), Some((8 * GIB, false)), "exactly half is not cut");
        assert_eq!(working_set_minimum(12288, 16 * GIB), Some((8 * GIB, true)), "cut to half");
        assert_eq!(working_set_minimum(u64::MAX, 16 * GIB), Some((8 * GIB, true)), "a huge value does not wrap");
        assert_eq!(working_set_minimum(1 << 44, 16 * GIB), Some((8 * GIB, true)), "2^64 bytes do not wrap to 0");
        assert_eq!(working_set_minimum(6144, 1), None, "half of the memory is nothing");
        let odd = 16 * GIB - 4096;
        let half = 8 * GIB - (64 << 10);
        assert_eq!(working_set_minimum(12288, odd), Some((half, true)), "half in whole 64 KiB");
    }

    #[test]
    fn a_minimum_keeps_the_maximum_and_its_enforcement() {
        let limits = |min, max, hard_min, hard_max| WorkingSetLimits { min, max, hard_min, hard_max };
        let room = ROOM_ABOVE_MINIMUM;
        // Windows' own limits (200 KB, 1.4 MB, neither enforced): the soft maximum rises just above the minimum.
        assert_eq!(
            minimum_plan(6 * GIB, limits(200 << 10, 1413120, false, false)),
            MinimumPlan::Set(limits(6 * GIB, 6 * GIB + room, true, false))
        );
        // A soft maximum above the minimum stays where it is, and soft; so does an enforced one.
        for hard_max in [false, true] {
            assert_eq!(
                minimum_plan(6 * GIB, limits(MIB, 12 * GIB, false, hard_max)),
                MinimumPlan::Set(limits(6 * GIB, 12 * GIB, true, hard_max))
            );
        }
        // Enforced and without room for the minimum: nothing changes. With room for exactly it: kept.
        assert_eq!(minimum_plan(6 * GIB, limits(MIB, 4 * GIB, false, true)), MinimumPlan::AboveHardMaximum);
        assert_eq!(minimum_plan(6 * GIB, limits(MIB, 6 * GIB, false, true)), MinimumPlan::AboveHardMaximum);
        assert_eq!(
            minimum_plan(6 * GIB, limits(MIB, 6 * GIB + room, false, true)),
            MinimumPlan::Set(limits(6 * GIB, 6 * GIB + room, true, true))
        );
        // A hard minimum as large or larger is left; a smaller one, or a soft one of any size, is not.
        assert_eq!(minimum_plan(6 * GIB, limits(6 * GIB, 12 * GIB, true, false)), MinimumPlan::Held);
        assert_eq!(minimum_plan(6 * GIB, limits(8 * GIB, 12 * GIB, true, true)), MinimumPlan::Held);
        assert_eq!(
            minimum_plan(6 * GIB, limits(4 * GIB, 12 * GIB, true, false)),
            MinimumPlan::Set(limits(6 * GIB, 12 * GIB, true, false))
        );
        assert_eq!(
            minimum_plan(6 * GIB, limits(8 * GIB, 12 * GIB, false, false)),
            MinimumPlan::Set(limits(6 * GIB, 12 * GIB, true, false))
        );
    }

    #[test]
    fn a_minimum_is_in_force_when_windows_holds_at_least_that_hard() {
        let limits = |min, hard_min| WorkingSetLimits { min, max: 12 * GIB, hard_min, hard_max: false };
        assert!(in_force(6 * GIB, limits(6 * GIB, true)));
        assert!(in_force(6 * GIB, limits(8 * GIB, true)));
        assert!(!in_force(6 * GIB, limits(6 * GIB - 4096, true)), "a page short");
        assert!(!in_force(6 * GIB, limits(200 << 10, true)));
        assert!(!in_force(6 * GIB, limits(6 * GIB, false)), "soft is not held");
    }

    /// Against Windows itself, on a process of ours (a command prompt waiting for its input) so that this one's
    /// limits stay. It passes without `SeIncreaseWorkingSetPrivilege` enabled, not as an administrator (Windows 11 26300).
    #[test]
    fn windows_takes_a_minimum_and_keeps_the_maximum() {
        use std::os::windows::io::AsRawHandle;
        use std::process::{Command, Stdio};
        use windows_sys::Win32::System::Memory::{
            QUOTA_LIMITS_HARDWS_MAX_DISABLE, QUOTA_LIMITS_HARDWS_MAX_ENABLE, QUOTA_LIMITS_HARDWS_MIN_DISABLE,
            SetProcessWorkingSetSizeEx,
        };
        struct Waiting(std::process::Child);
        impl Drop for Waiting {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let waiting = || {
            Waiting(
                Command::new("cmd.exe")
                    // /d: without the user's AutoRun command
                    .args(["/d", "/q"])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .expect("cmd.exe starts"),
            )
        };
        let set = |process, min: u64, max: u64, flags| {
            // SAFETY: a process handle of ours; sizes in bytes.
            let ok = unsafe { SetProcessWorkingSetSizeEx(process, min as usize, max as usize, flags) };
            assert_ne!(ok, 0, "{}", std::io::Error::last_os_error());
        };
        let limits = |min, max, hard_min, hard_max| WorkingSetLimits { min, max, hard_min, hard_max };
        const SOFT: u32 = QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE;
        const HARD_MAX: u32 = QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_ENABLE;

        // Windows' own limits: the maximum rises just above the minimum, and stays soft.
        let child = waiting();
        let process = child.0.as_raw_handle();
        let first = hold_minimum(process, 64 * MIB).unwrap();
        let before = first.before;
        assert!(!before.hard_min && !before.hard_max && before.max < 64 * MIB, "{before:?}");
        let held = limits(64 * MIB, 64 * MIB + ROOM_ABOVE_MINIMUM, true, false);
        assert_eq!(first.plan, MinimumPlan::Set(held));
        assert_eq!(first.after, held);
        assert_eq!(working_set_limits(process).unwrap(), held);
        // Asked again, or for less: it holds it already.
        let again = hold_minimum(process, 32 * MIB).unwrap();
        assert_eq!(again.plan, MinimumPlan::Held);
        assert_eq!(again.after, held);
        assert_eq!(working_set_limits(process).unwrap(), held);

        // A soft maximum above the minimum stays.
        let child = waiting();
        let process = child.0.as_raw_handle();
        set(process, MIB, 512 * MIB, SOFT);
        hold_minimum(process, 64 * MIB).unwrap();
        assert_eq!(working_set_limits(process).unwrap(), limits(64 * MIB, 512 * MIB, true, false));

        // An enforced maximum with room stays and stays enforced; without room nothing changes (a call asking for a
        // larger one would raise it).
        let child = waiting();
        let process = child.0.as_raw_handle();
        set(process, MIB, 128 * MIB, HARD_MAX);
        hold_minimum(process, 64 * MIB).unwrap();
        let held = limits(64 * MIB, 128 * MIB, true, true);
        assert_eq!(working_set_limits(process).unwrap(), held);
        assert_eq!(hold_minimum(process, 256 * MIB).unwrap().plan, MinimumPlan::AboveHardMaximum);
        assert_eq!(working_set_limits(process).unwrap(), held);
    }
}

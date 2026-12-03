//! The driver's compiler crashing on a worker is caught, not fatal.
//!
//! AMD's compiler (RX 9070 XT, driver 32.0.32029.2010) ends a worker in an
//! access violation of the first pages on some host pipelines, not the same
//! ones in every run: a read of `0x8` at `amdxc64.dll+0x861b9f`, always
//! during a pipeline's creation. `std::panic::catch_unwind` cannot see a
//! Windows access violation, so the whole process died with the worker.
//!
//! A vectored exception handler catches the worker's access violation,
//! notes where it was and parks that worker for good; [`watch`] then names
//! the pipeline in `warm-bad.txt` beside the pipeline library (the way
//! `leonida warm` names the pipelines a compiler ended its process on),
//! wakes the pipeline's waiters with no host pipeline for it, gives back the
//! counts the worker held and starts another worker in its place.
//! `LEONIDA_COMPILER_GUARD=0` leaves the crash uncaught, as before.
//!
//! The handler itself allocates nothing, takes no lock and touches no file:
//! it may run under any of them. Only the watcher thread does that.
//!
//! Ported from Belobug-AMD's `crates/victory-gpu/src/pipeline/make.rs`
//! (`guard_start`, `compiler_crashed`, `watch` and `lost`), the AMD fork of
//! the VIctory lineage, GPL-3.0, and adapted to this runtime's worker queue,
//! `warm-bad.txt` and `LEONIDA_*` switches.

use std::cell::Cell;
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
use windows_sys::Win32::System::Threading::{CreateEventW, INFINITE, SetEvent, Sleep, WaitForSingleObject};

use super::make::Pending;

/// The pipelines the compiler crashed on, beside the pipeline library
/// (`leonida warm` reads and writes it too: one key to a line, then
/// anything; `#` begins a comment).
const BAD_FILE: &str = "warm-bad.txt";

/// Accesses below this address are the driver reading through a null or
/// crooked pointer, not title memory (`0x8` was the fault).
const FIRST_TITLE_PAGE: usize = 0x10000;

/// Worker threads that can be told apart by the guard, over the run.
const MAX_SLOTS: usize = 128;
/// Per slot: its compile crashed (set in the handler), and where.
static CRASHED: [AtomicBool; MAX_SLOTS] = [const { AtomicBool::new(false) }; MAX_SLOTS];
static FAULT_ADDR: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static FAULT_RIP: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
/// The event the handler signals (a Win32 handle).
static CRASH_EVENT: AtomicUsize = AtomicUsize::new(0);
/// What each slot's worker is making, and whether it takes passes over the
/// screen alone. Never locked by the handler.
static ACTIVE_JOBS: Mutex<Vec<Option<(Arc<Pending>, bool)>>> = Mutex::new(Vec::new());
/// What the watcher does with the worker's pipeline (`make::worker_lost`).
static LOST: OnceLock<fn(usize, Arc<Pending>, bool)> = OnceLock::new();

/// Where our own image is mapped (0 until [`start`] fills it). A fault whose
/// instruction is inside it is ours, not the driver compiler's, and stays
/// fatal: the guard must never name a pipeline for a fault in our own code.
static OWN_IMAGE: AtomicUsize = AtomicUsize::new(0);

/// The allocation our instruction at `pc` belongs to, or 0 when the kernel
/// cannot say (`VirtualQuery` takes no loader lock, so a handler may ask).
fn allocation_base(pc: usize) -> usize {
    // SAFETY: a plain query about this process's own address space.
    unsafe {
        let mut info = std::mem::zeroed::<MEMORY_BASIC_INFORMATION>();
        let asked = VirtualQuery(
            pc as *const std::ffi::c_void,
            &mut info,
            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
        );
        if asked == 0 { 0 } else { info.AllocationBase as usize }
    }
}

thread_local! {
    /// This worker's slot (`usize::MAX`: none).
    static SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
    /// Whether this thread is inside the compile of a pipeline.
    static COMPILING: Cell<bool> = const { Cell::new(false) };
}

/// Whether the driver's compiler crashes are caught
/// (`LEONIDA_COMPILER_GUARD=0`: not).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_COMPILER_GUARD").is_none_or(|v| v != "0"))
}

/// Installs the handler and the thread that deals with what it leaves,
/// once. `lost` does the runtime's part for a worker the compiler ended.
pub(super) fn start(lost: fn(usize, Arc<Pending>, bool)) {
    if !on() {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = LOST.set(lost);
        // SAFETY: an unnamed auto-reset event, no security attributes.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            tracing::warn!("no event for the driver's compiler crashes: they are not caught");
            return;
        }
        CRASH_EVENT.store(event as usize, Ordering::Release);
        if let Err(e) = std::thread::Builder::new().name("leonida-pipeline-watch".into()).spawn(watch) {
            tracing::warn!(error = %e, "no thread for the driver's compiler crashes: they are not caught");
            return;
        }
        // SAFETY: a handler that lives as long as the process.
        let registered = unsafe { AddVectoredExceptionHandler(1, Some(crashed)) };
        if registered.is_null() {
            tracing::warn!(
                "the driver's compiler crashes are not caught: no vectored exception handler was registered"
            );
            return;
        }
        // Where our own instructions are: a fault there is never the compiler's.
        OWN_IMAGE.store(allocation_base(crashed as *const () as usize), Ordering::Release);
        tracing::info!("the driver's compiler crashing on a worker is caught (LEONIDA_COMPILER_GUARD=0: not)");
    });
}

/// The next worker's slot, for [`attach`].
pub(super) fn next_slot() -> usize {
    NEXT_SLOT.fetch_add(1, Ordering::Relaxed)
}

/// Lets the handler tell this thread's slot apart.
pub(super) fn attach(slot: usize) {
    SLOT.with(|mine| mine.set(slot));
}

/// This thread's claim token for a pipeline build: its worker slot plus one,
/// or `usize::MAX` for a thread that is not a guarded worker (a masked twin
/// built as the title draws, or a test).
pub(super) fn claim() -> usize {
    SLOT.try_with(Cell::get)
        .ok()
        .filter(|slot| *slot < MAX_SLOTS)
        .map_or(usize::MAX, |slot| slot + 1)
}

/// Where the compiler crash of `slot` was, for the watcher's report.
pub(super) fn fault(slot: usize) -> (u64, u64) {
    (
        FAULT_ADDR[slot].load(Ordering::Relaxed),
        FAULT_RIP[slot].load(Ordering::Relaxed),
    )
}

/// A worker's compile of `p`, noted for the guard while it lasts.
pub(super) struct Compile {
    slot: usize,
}

impl Compile {
    /// Notes that the worker at `slot` is compiling `p`; dropped when the
    /// compile returns, unless the compiler crashes under it (then the
    /// thread is parked and the watcher takes the note).
    pub(super) fn begin(slot: usize, p: &Arc<Pending>, screens_only: bool) -> Compile {
        if on() && slot < MAX_SLOTS {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if jobs.len() <= slot {
                jobs.resize(slot + 1, None);
            }
            jobs[slot] = Some((p.clone(), screens_only));
            COMPILING.with(|compiling| compiling.set(true));
        }
        Compile { slot }
    }
}

impl Drop for Compile {
    fn drop(&mut self) {
        if COMPILING.try_with(|compiling| compiling.replace(false)).unwrap_or(false) && self.slot < MAX_SLOTS {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = jobs.get_mut(self.slot) {
                *job = None;
            }
        }
    }
}

/// Whether the exception `code`, with `parameters` and the accessed
/// `address`, is the driver's compiler crash of the thread `compiling`.
///
/// Only an access violation of one of the first pages, inside a compile:
/// the driver reading through a null pointer, not a fault of title memory
/// (which stays fatal) and not one of another thread.
fn handles(code: i32, parameters: u32, address: usize, compiling: bool) -> bool {
    compiling && code == EXCEPTION_ACCESS_VIOLATION && parameters >= 2 && address < FIRST_TITLE_PAGE
}

/// The handler: a worker inside a compile read or wrote one of the first
/// pages. See the module: no allocation, no lock, no file.
unsafe extern "system" fn crashed(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes a live record and context.
    let record = unsafe { &*(*info).ExceptionRecord };
    let compiling = COMPILING.try_with(Cell::get).unwrap_or(false);
    if !handles(
        record.ExceptionCode,
        record.NumberParameters,
        record.ExceptionInformation[1],
        compiling,
    ) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // A fault whose instruction is in our own image is not the driver's
    // compiler: it stays fatal, and no pipeline is named for it.
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: the system passes a live context.
        let rip = unsafe { (*(*info).ContextRecord).Rip } as usize;
        let own = OWN_IMAGE.load(Ordering::Acquire);
        if own != 0 && allocation_base(rip) == own {
            return EXCEPTION_CONTINUE_SEARCH;
        }
    }
    let slot = SLOT.try_with(Cell::get).unwrap_or(usize::MAX);
    if slot >= MAX_SLOTS {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let _ = COMPILING.try_with(|compiling| compiling.set(false));
    FAULT_ADDR[slot].store(record.ExceptionInformation[1] as u64, Ordering::Relaxed);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the system passes a live context.
    FAULT_RIP[slot].store(unsafe { (*(*info).ContextRecord).Rip }, Ordering::Relaxed);
    CRASHED[slot].store(true, Ordering::Release);
    let event = CRASH_EVENT.load(Ordering::Acquire);
    if event != 0 {
        // SAFETY: the event lives as long as the process.
        unsafe { SetEvent(event as HANDLE) };
    }
    loop {
        // SAFETY: a plain sleep.
        unsafe { Sleep(u32::MAX - 1) };
    }
}

/// The thread that deals with the workers the compiler crashed under.
fn watch() {
    loop {
        let event = CRASH_EVENT.load(Ordering::Acquire);
        // SAFETY: the event lives as long as the process.
        unsafe { WaitForSingleObject(event as HANDLE, INFINITE) };
        for slot in 0..MAX_SLOTS {
            if CRASHED[slot].swap(false, Ordering::AcqRel)
                && let Some((p, screens_only)) = take_job(slot)
                && let Some(lost) = LOST.get()
            {
                lost(slot, p, screens_only);
            }
        }
    }
}

/// The job the worker at `slot` was on, taken for the watcher.
fn take_job(slot: usize) -> Option<(Arc<Pending>, bool)> {
    let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
    jobs.get_mut(slot).and_then(Option::take)
}

/// The keys of the pipelines the compiler crashed on, loaded from
/// `warm-bad.txt` beside the pipeline library on first use.
static BAD_KEYS: Mutex<Option<HashSet<String>>> = Mutex::new(None);

pub(super) fn bad_keys<R>(f: impl FnOnce(&mut HashSet<String>) -> R) -> R {
    let mut keys = BAD_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let keys = keys.get_or_insert_with(|| {
        super::library::folder()
            .and_then(|dir| std::fs::read_to_string(dir.join(BAD_FILE)).ok())
            .map_or_else(HashSet::new, |listed| parse_bad(&listed))
    });
    f(keys)
}

/// Whether `key` is a pipeline the driver's compiler crashed on before.
pub(super) fn bad_key(key: &str) -> bool {
    bad_keys(|keys| keys.contains(key))
}

/// Names `key` in `warm-bad.txt`, unless it is listed already (the file is
/// read on first use). The key comes first, as `leonida warm` writes it.
pub(super) fn note_bad(key: &str, note: &str) {
    let dir = super::library::folder();
    let added = bad_keys(|keys| match &dir {
        Some(dir) => add_bad(keys, dir, key, note),
        None => keys.insert(key.to_owned()),
    });
    if added && dir.is_none() {
        tracing::warn!(
            pipeline = key,
            "no pipeline library folder: the driver's compiler crash is not written to warm-bad.txt"
        );
    }
}

/// Adds `key` to `listed`; if it is new, appends it to `warm-bad.txt` in
/// `dir`. Whether it was new.
fn add_bad(listed: &mut HashSet<String>, dir: &Path, key: &str, note: &str) -> bool {
    if !listed.insert(key.to_owned()) {
        return false;
    }
    let written = std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::OpenOptions::new().create(true).append(true).open(dir.join(BAD_FILE)))
        .and_then(|mut file| writeln!(file, "{key} {note}"));
    if let Err(e) = written {
        tracing::warn!(
            error = %e,
            pipeline = key,
            "the driver's compiler crash is not written to warm-bad.txt"
        );
    }
    true
}

/// The keys `warm-bad.txt` lists: the first word of each line that is not a
/// comment.
fn parse_bad(listed: &str) -> HashSet<String> {
    listed
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .filter_map(|line| line.split_whitespace().next())
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only an access violation of one of the first pages, on a thread
    /// inside a compile, is the driver's compiler crash the guard handles.
    #[test]
    fn only_a_first_page_access_violation_inside_a_compile_is_caught() {
        assert!(handles(EXCEPTION_ACCESS_VIOLATION, 2, 0x8, true));
        assert!(handles(EXCEPTION_ACCESS_VIOLATION, 2, FIRST_TITLE_PAGE - 1, true));
        // A title address is a real fault of ours: fatal, not the compiler's.
        assert!(!handles(EXCEPTION_ACCESS_VIOLATION, 2, FIRST_TITLE_PAGE, true));
        assert!(!handles(EXCEPTION_ACCESS_VIOLATION, 2, 0x8, false));
        // An illegal instruction, or a fault without an accessed address.
        assert!(!handles(0xc000_001d_u32 as i32, 2, 0x8, true));
        assert!(!handles(EXCEPTION_ACCESS_VIOLATION, 1, 0x8, true));
    }

    /// A crashed pipeline is named in `warm-bad.txt` once, and reads back
    /// from it (comments skipped, the first word is the key).
    #[test]
    fn warm_bad_names_a_crashed_pipeline_once_and_reads_back() {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let mut listed = parse_bad("# written by an older run\nold-key ended the compiler\n");
        assert!(listed.contains("old-key"), "the key is the first word");
        assert!(add_bad(&mut listed, dir.path(), "new-key", "ended the compiler in a run: [Shader]"));
        assert!(!add_bad(&mut listed, dir.path(), "new-key", "again"), "named once");
        let text = std::fs::read_to_string(dir.path().join(BAD_FILE)).expect("warm-bad.txt");
        assert_eq!(text.matches("new-key").count(), 1, "one line per pipeline: {text}");
        let read = parse_bad(&format!("{text}old-key ended the compiler\n"));
        assert_eq!(
            read,
            HashSet::from(["new-key".to_owned(), "old-key".to_owned()]),
            "the file is read back as listed"
        );
    }
}

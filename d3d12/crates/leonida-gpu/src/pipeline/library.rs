//! Compiled host pipelines kept on disk, and the title pipelines worth
//! starting early (decision 0007, "Pipeline cache").
//!
//! 1. Eligible host pipelines go into the host's pipeline library, named by
//!    a hash of all that its host description holds (the translated
//!    shaders' code, which changes when a translation does, our root
//!    signature, the graphics state). The library is saved under the cache
//!    folder; the host refuses a library of another adapter and an entry
//!    whose description differs, and a library of another driver is kept
//!    from it (below), so none of them is ever used. NVIDIA
//!    pipelines with static samplers are named by the places of their
//!    samplers too ([`super::places`]), or left to the driver's own cache.
//! 2. The title pipelines a run drew or dispatched with are listed by a key
//!    known when the title creates them (their shader containers and
//!    graphics state); the next run hands those to the workers at
//!    creation, during loading.
//!
//! Library calls overlap: the host documents the library as safe to use
//! from several threads ("The pipeline library is thread-safe to use, and
//! will internally synchronize as necessary", `CreatePipelineLibrary`,
//! Thread Safety), with one exception kept here: two loads of the same
//! pipeline are made one after the other ([`same_name`]). Under one lock of
//! ours for every call, the eight workers made pipelines one at a time:
//! 87 to 96 of 110 looks at each worker found it waiting for that lock
//! (run 49), and an earlier run's 2,300 pipelines, all in the library, were
//! still being loaded 46 s into the opening cutscene.
//! `LEONIDA_LIBRARY_LOCK=1`: one call at a time, as before.
//!
//! The library's file is mapped, not read into memory ([`Blob`]): the host
//! keeps pointing into the bytes it was made from for as long as it lives,
//! and read into a buffer they were 1,352 MB of the process's own memory
//! for the whole run (run 60), all of it in physical memory. Mapped, the
//! pages are the file's: only those the host reads are in memory, and the
//! system can drop them without writing them anywhere. A save writes the
//! new library through a mapping of the new file in the same way (a buffer
//! of the library's size was made, filled and written out at each save).
//! `LEONIDA_LIBRARY_MAP=0`: read and written through buffers, as before.
//!
//! The mapped file's handle stays open for as long as the mapping lives
//! ([`holds`]). A save renames the new library over the file this run has
//! mapped, and with the handle closed Windows then gives up the old file's
//! contents: every page of the mapping that is not in memory at that
//! moment, or leaves memory later (the trim below, or Windows taking pages
//! back), reads as zeros from then on. The host's library reads such pages
//! as stored pipelines; the driver, handed a pipeline of zeros, removes the
//! device with DXGI_ERROR_DRIVER_INTERNAL_ERROR (runs 72, 73 and 82, each
//! within 5 ms of the first library call after a save and a trim; and the
//! library run 77 saved from such pages was refused by run 78). Measured
//! with a 64 MB file written past the system's cache, mapped and replaced:
//! 16,352 of 16,384 pages read zeros with the handle closed, none with it
//! open (the test below). `LEONIDA_LIBRARY_HANDLE=0`: closed, as before.
//!
//! A library of another driver is not handed to the host. The host is to
//! refuse one itself, and did not (issue 2781: an RTX 4060 Ti whose driver
//! went from 616.64 to 621.01). The library was made from the old file,
//! and each of its pipelines was refused when it was loaded
//! (`E_INVALIDARG`, 0x80070057). A name that is in a library cannot be
//! stored again (the same answer), so each was compiled at its first use
//! in every run, 410 to 5,228 ms a time; every save wrote the old driver's
//! pipelines back, and some minutes in the device was removed
//! (0x887A0005). With the file deleted, none of it. So:
//!
//! 1. A line beside the file names the adapter and driver whose pipelines
//!    it holds ([`NOTE_FILE`]). A library whose line names another is not
//!    made: its files are deleted and the run begins an empty one
//!    ([`open_in`]).
//! 2. A file saved before the line was kept has none. It is used as
//!    before, and its line then says that older pipelines may be in it
//!    ([`OLDER`]). When one of them is refused and the pipeline made in its
//!    stead cannot take its name, the run begins the library anew: an
//!    empty one, in which that pipeline is the first, and which the next
//!    save writes over the file ([`Library::begin_anew`]). The old library
//!    goes with all that is in it, this driver's pipelines too (a library
//!    has no way to let go of one entry); only what the run keeps in it
//!    beside the title's pipelines is stored again. Only such a library is
//!    begun anew. In one that this driver made whole, a pipeline that is
//!    refused is not another driver's: it would be refused again in the
//!    next library, and that one begun anew in turn.
//!
//! `LEONIDA_LIBRARY_DRIVER_CHECK=0`: a library of another driver is handed
//! to the host and never begun anew, as before.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock};

use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HSTRING, Interface, PCWSTR};

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the pipeline library and the early list in `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder the library is kept in.
pub(super) fn folder() -> Option<PathBuf> {
    DIR.get().cloned()
}

/// Host pipelines created, loaded from the library, and title pipelines
/// started at creation, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

std::thread_local! {
    /// Leonida: whether the last pipeline this thread asked [`pipeline`] for by name is in the library now
    /// (loaded from it, or made and stored), for `leonida warm`'s store ([`super::known::store`]). Plain
    /// data, no destructor.
    static LAST_KEPT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Leonida: [`LAST_KEPT`], which goes back to false.
pub(crate) fn take_last_kept() -> bool {
    LAST_KEPT.with(|kept| kept.replace(false))
}
pub(crate) static EARLY: AtomicU64 = AtomicU64::new(0);
/// For the memory lines: the bytes of the library's file, kept in memory
/// while the library lives, and the bytes the last save wrote (a buffer of
/// that size is made, filled and written every time pipelines were added,
/// at most every 20 s).
pub(crate) static BLOB: AtomicU64 = AtomicU64::new(0);
pub(crate) static SAVED: AtomicU64 = AtomicU64::new(0);

/// Whether the library's file is mapped ([`Blob`]) and saved through a
/// mapping. On by default; `LEONIDA_LIBRARY_MAP=0` uses buffers, as before.
fn mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_LIBRARY_MAP").is_none_or(|v| v != "0"))
}

/// Whether the mapped library file's handle is kept open while it is
/// mapped (see the module's notes: without it a save in the same run turns
/// the mapping's pages into zeros as they leave memory). On by default;
/// `LEONIDA_LIBRARY_HANDLE=0` closes it after mapping, as before.
fn holds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_LIBRARY_HANDLE").is_none_or(|v| v != "0"))
}

/// Whether a library of another adapter or driver is kept from the host
/// ([`open_in`]), and one that turns out to hold such pipelines is begun
/// anew ([`Library::begin_anew`]); see the module's notes. On by default;
/// `LEONIDA_LIBRARY_DRIVER_CHECK=0` uses such a library as before.
fn driver_check() -> bool {
    #[cfg(test)]
    if let Some(on) = LIBRARY_DRIVER_CHECK_TEST.get() {
        return on;
    }
    crate::toggled!("LEONIDA_LIBRARY_DRIVER_CHECK")
}

#[cfg(test)]
thread_local! {
    /// A test's own setting of [`driver_check`] on its thread.
    static LIBRARY_DRIVER_CHECK_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A whole file mapped into memory: read-only (the library's file) or
/// writable (the file a save fills). Unmapped when dropped.
struct Mapped {
    at: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    /// The file, for a mapping made by [`Mapped::open`] ([`holds`]): open
    /// until after the view is unmapped, so that the file a rename took
    /// the name from keeps its contents for the view.
    _file: Option<std::fs::File>,
}

impl Mapped {
    /// Maps `file` (`len` bytes, not zero) for reading, or for reading and
    /// writing.
    fn map(file: &std::fs::File, len: usize, write: bool) -> Option<Mapped> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, PAGE_READONLY, PAGE_READWRITE,
        };
        if len == 0 {
            return None;
        }
        // SAFETY: a file we hold open; the view keeps the file's pages
        // after the mapping object and the file are closed.
        let at = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                if write { PAGE_READWRITE } else { PAGE_READONLY },
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return None;
            }
            let at = MapViewOfFile(mapping, if write { FILE_MAP_WRITE } else { FILE_MAP_READ }, 0, 0, 0);
            CloseHandle(mapping);
            at
        };
        (!at.Value.is_null()).then_some(Mapped { at, len, _file: None })
    }

    /// The file at `path`, mapped for reading; `None` if it is not there,
    /// is empty or cannot be mapped.
    fn open(path: &std::path::Path) -> Option<Mapped> {
        Mapped::open_holding(path, holds())
    }

    /// As [`Mapped::open`]; `hold` says whether the file stays open with
    /// the mapping.
    fn open_holding(path: &std::path::Path, hold: bool) -> Option<Mapped> {
        // Opened as the standard library opens a file to read: others may
        // read, write, rename and delete it meanwhile, so a save still
        // renames the new library over this one.
        let file = std::fs::File::open(path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        let mut mapped = Mapped::map(&file, len, false)?;
        if hold {
            mapped._file = Some(file);
        }
        Some(mapped)
    }

    /// A new file of `len` bytes at `path` (replacing what is there),
    /// mapped for writing.
    fn create(path: &std::path::Path, len: usize) -> Option<Mapped> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .ok()?;
        file.set_len(len as u64).ok()?;
        Mapped::map(&file, len, true)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the view holds `len` readable bytes until dropped.
        unsafe { std::slice::from_raw_parts(self.at.Value.cast(), self.len) }
    }

    /// Only for a view made by [`Mapped::create`].
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: a writable view of `len` bytes, ours alone.
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: our view.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.at) };
    }
}

/// The bytes a library is made from: the host reads them for as long as
/// the library lives, so they are kept beside it.
enum Blob {
    /// No file (an empty library).
    None,
    /// The file read into memory (`LEONIDA_LIBRARY_MAP=0`, tests, or a file
    /// that could not be mapped).
    Held(Vec<u8>),
    /// The file itself, mapped.
    Mapped(Mapped),
}

impl Blob {
    /// The library file in `dir`: a library a save left beside it
    /// ([`NEXT_FILE`]) takes its place first.
    fn of(dir: &std::path::Path) -> Blob {
        let path = dir.join(LIBRARY_FILE);
        let next = dir.join(NEXT_FILE);
        if next.exists() && std::fs::rename(&next, &path).is_err() {
            tracing::warn!("the host pipeline library saved last could not take the old one's place");
        }
        if mapped()
            && let Some(file) = Mapped::open(&path)
        {
            return Blob::Mapped(file);
        }
        match std::fs::read(&path) {
            Ok(bytes) if !bytes.is_empty() => Blob::Held(bytes),
            _ => Blob::None,
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Blob::None => &[],
            Blob::Held(bytes) => bytes,
            Blob::Mapped(file) => file.bytes(),
        }
    }
}

/// The mapped library file's view (address, bytes; 0: not mapped), when a
/// pipeline was last loaded from the library (`crate::host::now_ms`), and
/// whether the view's pages were let go since ([`trim`]).
static VIEW: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];
static LOADED_AT: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicBool = AtomicBool::new(false);
/// The bytes of the view let go so far, for the memory line.
pub(crate) static TRIMMED_BYTES: AtomicU64 = AtomicU64::new(0);
/// When the view's pages were last let go (`crate::host::now_ms`), and how
/// often and when a save of this run last renamed a new library over the
/// mapped file: for [`removal_note`].
static TRIMMED_AT: AtomicU64 = AtomicU64::new(0);
static REPLACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The library calls running now: thread, what (load, make, store,
/// serialise), the pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// A library call of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the library calls
/// running at that moment, whether this run replaced the mapped file and
/// let its pages go, and how many pages of the mapping read as zeros now.
/// A library holds no page of zeros (the 259 MB one of run 83 has no run of
/// 2,048 zero bytes): each such page is one whose contents were lost (see
/// the module's notes), and a pipeline stored there is what the driver was
/// handed.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipeline library: ");
    {
        let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        if calls.is_empty() {
            text.push_str("no call running");
        }
        for (i, (thread, what, name, since)) in calls.iter().enumerate() {
            let _ = write!(
                text,
                "{}{what} of {name} running for {:.1} ms on thread {thread}",
                if i == 0 { "" } else { ", " },
                now.saturating_sub(*since) as f64 / 1000.0
            );
        }
    }
    let (at, len) = (VIEW[0].load(Ordering::Acquire), VIEW[1].load(Ordering::Relaxed));
    if at == 0 {
        text.push_str("; its file is not mapped");
        return text;
    }
    let ago = |ms: u64| crate::host::now_ms().saturating_sub(ms) as f64 / 1000.0;
    let _ = write!(
        text,
        "; its file is mapped ({len} bytes), the handle {}",
        if holds() { "kept open" } else { "closed (LEONIDA_LIBRARY_HANDLE=0)" }
    );
    match REPLACED[0].load(Ordering::Relaxed) {
        0 => text.push_str("; this run has not replaced the file"),
        n => {
            let _ = write!(
                text,
                "; this run replaced the file under the mapping {n} times, last {:.1} s ago",
                ago(REPLACED[1].load(Ordering::Relaxed))
            );
        }
    }
    if TRIMMED_BYTES.load(Ordering::Relaxed) > 0 {
        let _ = write!(text, "; its pages were last let go {:.1} s ago", ago(TRIMMED_AT.load(Ordering::Relaxed)));
    }
    // Within two seconds: pages not in memory come from the disk.
    let started = std::time::Instant::now();
    // SAFETY: the view lives for the rest of the run: the run's library is
    // never dropped, and a file it was begun anew from stays mapped
    // (`Library::retired`).
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
    let (mut zero, mut looked, mut first) = (0u64, 0u64, None);
    for (n, page) in bytes.chunks(4096).enumerate() {
        if n % 4096 == 0 && started.elapsed() > std::time::Duration::from_secs(2) {
            break;
        }
        looked += 1;
        if page.iter().all(|&b| b == 0) {
            zero += 1;
            if first.is_none() {
                first = Some(n);
            }
        }
    }
    let _ = write!(text, "; {zero} of the {looked} pages looked at read as zeros now");
    if let Some(first) = first {
        let _ = write!(text, " (the first is page {first}): the library's contents were lost there");
    }
    text
}

/// Lets the mapped library file's pages go from the process's memory once
/// no pipeline has been loaded for ten seconds. The host reads nearly the
/// whole file while the early pipelines load (run 65: all 1,490 MB of it
/// were in the process's memory a minute in, and 1,300 MB still at the
/// end, on a PC with 2 GB free); after that it reads the file again only
/// when a new pipeline loads. Pages let go stay in Windows' file cache
/// while nothing else wants the memory, and come back on the next read.
/// Called once a second by the sweep; does its work on a thread of its own
/// (hundreds of thousands of pages), once after each burst of loads.
/// `LEONIDA_LIBRARY_TRIM=0`: the pages stay until Windows takes them.
pub(crate) fn trim() {
    static ON: OnceLock<bool> = OnceLock::new();
    let (at, len) = (VIEW[0].load(Ordering::Acquire), VIEW[1].load(Ordering::Relaxed));
    if at == 0
        || TRIMMED.load(Ordering::Relaxed)
        || !*ON.get_or_init(|| std::env::var_os("LEONIDA_LIBRARY_TRIM").is_none_or(|v| v != "0"))
    {
        return;
    }
    let quiet_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    if crate::host::now_ms() < LOADED_AT.load(Ordering::Relaxed) + quiet_ms
        || TRIMMED.swap(true, Ordering::Relaxed)
    {
        return;
    }
    let work = move || {
        // SAFETY: the view lives for the rest of the run (see
        // `removal_note`). Unlocking pages that are not locked fails, as
        // expected, and takes them out of the working set: the documented
        // way to let pages of a mapped file go.
        unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(at as *const _, len) };
        TRIMMED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        TRIMMED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        crate::host::trail(|| format!("pipeline library: the mapped file's pages let go from memory ({len} bytes)"));
    };
    if std::thread::Builder::new().name("leonida-library-trim".into()).spawn(work).is_err() {
        TRIMMED.store(false, Ordering::Relaxed);
    }
}

/// Whose pipelines the host's library holds: what one of them that is
/// refused means ([`Library::stale`]), and what the line beside the file is
/// to say ([`Library::note`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Origin {
    /// Begun empty by this run: this run's driver made all of it.
    Empty,
    /// Made from the file, whose line names this run's adapter and driver:
    /// they made all of it.
    Noted,
    /// Made from the file, whose line names them and says that older
    /// pipelines may be in it ([`OLDER`]).
    Older,
    /// Made from the file, which has no line (it was saved before the line
    /// was kept), or the system does not tell this run's driver.
    Unnoted,
    /// Made from the file, whose line names another adapter or driver (the
    /// check is off).
    Another,
}

impl Origin {
    /// Whether pipelines of another driver may be in the library.
    fn doubtful(self) -> bool {
        matches!(self, Origin::Older | Origin::Unnoted | Origin::Another)
    }
}

/// The host's library, and what goes with it when it is begun anew.
struct Active {
    library: ID3D12PipelineLibrary1,
    /// The bytes the library was made from: the host reads them for as long
    /// as the library lives (declared after it, so dropped after it).
    blob: Blob,
    /// How often the library was begun anew in this run.
    generation: u64,
    origin: Origin,
    /// The line beside the file says what it is to say of this library.
    noted: AtomicBool,
    /// Begun anew and not saved since: the file is still the library that
    /// was given up.
    anew: AtomicBool,
}

/// What a run notes of a library that may hold another driver's pipelines
/// ([`Origin::doubtful`]), for when it is begun anew.
#[derive(Default)]
struct Seen {
    /// The names this run stored. A store of one of them that is refused
    /// found this run's pipeline (two threads made the same one), not the
    /// file's.
    stored: HashSet<String>,
    /// The pipelines kept in the library beside the title's
    /// ([`Library::load`], [`Library::store`]): a library begun anew gets
    /// them again.
    beside: Vec<(String, ID3D12PipelineState)>,
}

/// The host's pipeline library. Its locks are taken in this order:
/// [`one_call`], [`same_name`], `saving`, `active`, `seen`.
pub(super) struct Library {
    /// The device the library is on: a library begun anew is made on it.
    device: ID3D12Device1,
    /// The adapter and driver the device is on ([`stamp`]), if the system
    /// tells them.
    stamp: Option<String>,
    /// Every call of the library shares it, and beginning the library anew
    /// takes it alone: the library given up is let go when no call is in
    /// it. A save shares it too (the stores it keeps out with `saving`), so
    /// loads go on while the library is written, as before.
    active: RwLock<Active>,
    /// Pipelines stored since the last save.
    added: AtomicU64,
    /// Stores share it and a save takes it alone: the size the library
    /// asks for must still be its size when it is written out.
    saving: RwLock<()>,
    seen: Mutex<Seen>,
    /// The mapped file of a library that was begun anew. It stays mapped
    /// for the rest of the run: [`trim`] and [`removal_note`] may be
    /// reading the view they found before it was given up.
    retired: OnceLock<Blob>,
    /// Whether this is the global library published to [`VIEW`] and [`BLOB`].
    published: AtomicBool,
}

// SAFETY: D3D12 objects are free-threaded, and the library synchronises
// its own calls (see the module's notes); what it does not, two loads of
// one name, is serialised by `same_name`.
unsafe impl Send for Library {}
// SAFETY: as above; the other fields are atomics, locks, and the bytes of
// the library's file, which are only read.
unsafe impl Sync for Library {}

/// Held by a load of the pipeline named `name`: loads of the same name
/// wait for each other (the host's one exception to the library's thread
/// safety: such a load may change that pipeline's entry). A store holds it
/// too: what this run stored under a name is then known to a store of that
/// name that is refused ([`Library::stale`]). Names share 64 locks, so two
/// different names seldom wait.
fn same_name(name: &str) -> MutexGuard<'static, ()> {
    static LOADING: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];
    let at = name.bytes().fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(usize::from(b)));
    LOADING[at % LOADING.len()].lock().unwrap_or_else(|e| e.into_inner())
}

/// With `LEONIDA_LIBRARY_LOCK=1`: held by every library call, as before.
fn one_call() -> Option<MutexGuard<'static, ()>> {
    static ON: OnceLock<bool> = OnceLock::new();
    static CALLING: Mutex<()> = Mutex::new(());
    ON.get_or_init(|| std::env::var_os("LEONIDA_LIBRARY_LOCK").is_some_and(|v| v == "1"))
        .then(|| CALLING.lock().unwrap_or_else(|e| e.into_inner()))
}

const LIBRARY_FILE: &str = "host-pipelines.bin";
/// A saved library that could not replace [`LIBRARY_FILE`] while this run
/// had it mapped (a system that refuses to replace a mapped file): the next
/// start renames it over the library first ([`Blob::of`]).
const NEXT_FILE: &str = "host-pipelines.next";
/// Beside [`LIBRARY_FILE`]: one line that names the adapter and driver
/// whose pipelines the library holds ([`stamp`]); see the module's notes.
const NOTE_FILE: &str = "host-pipelines.driver";
/// Ends that line for a library taken over as it was (its file was saved
/// before the line was kept, or used under another driver with the check
/// off): pipelines of another driver may be in it.
const OLDER: &str = " older=1";
const EARLY_FILE: &str = "early-pipelines.txt";
/// Title pipelines listed for an early start, at most.
const EARLY_MAX: usize = 100_000;

/// The host's library, for what is kept in it beside title pipelines
/// ([`super::places`]).
pub(super) fn host_library() -> Option<&'static Library> {
    library()
}

impl Library {
    /// The library `library`, made from `blob`, whose pipelines are those
    /// `origin` says.
    fn of(
        device: &ID3D12Device1,
        library: ID3D12PipelineLibrary1,
        blob: Blob,
        origin: Origin,
        stamp: Option<String>,
    ) -> Library {
        Library {
            device: device.clone(),
            stamp,
            active: RwLock::new(Active {
                library,
                blob,
                generation: 0,
                origin,
                noted: AtomicBool::new(matches!(origin, Origin::Noted | Origin::Older)),
                anew: AtomicBool::new(false),
            }),
            added: AtomicU64::new(0),
            saving: RwLock::new(()),
            seen: Mutex::new(Seen::default()),
            retired: OnceLock::new(),
            published: AtomicBool::new(false),
        }
    }

    /// Makes this the run's library: the bytes of its file are counted for
    /// the memory lines, and a mapped file's view is the one [`trim`] lets
    /// go and [`removal_note`] reads. Only for the library that is never
    /// dropped ([`library`]): those two read the view without asking.
    fn publish(&self) {
        self.published.store(true, Ordering::Relaxed);
        let active = self.active.read().unwrap_or_else(|e| e.into_inner());
        BLOB.store(active.blob.bytes().len() as u64, Ordering::Relaxed);
        if let Blob::Mapped(file) = &active.blob {
            VIEW[1].store(file.len, Ordering::Relaxed);
            VIEW[0].store(file.at.Value as usize, Ordering::Release);
            LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        }
    }

    /// The pipeline stored as `name`, loaded by `load`; `None` if it is not
    /// there with that description.
    pub(super) fn load(
        &self,
        name: &str,
        load: impl FnOnce(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    ) -> Option<ID3D12PipelineState> {
        let wide = HSTRING::from(name);
        let _all = one_call();
        let _one = same_name(name);
        let active = self.active.read().unwrap_or_else(|e| e.into_inner());
        let _call = call("load", name);
        let loaded = load(&active.library, PCWSTR(wide.as_ptr())).ok();
        // The load read the library's file (see `trim`).
        LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        TRIMMED.store(false, Ordering::Relaxed);
        if let Some(pso) = &loaded {
            self.beside(&active, name, pso);
        }
        loaded
    }

    /// Stores `pso` as `name` (with the next save); false if the name is
    /// taken.
    pub(super) fn store(&self, name: &str, pso: &ID3D12PipelineState) -> bool {
        let wide = HSTRING::from(name);
        let _all = one_call();
        let _one = same_name(name);
        let _stores = self.saving.read().unwrap_or_else(|e| e.into_inner());
        let active = self.active.read().unwrap_or_else(|e| e.into_inner());
        let _call = call("store", name);
        // SAFETY: a live pipeline; a name already stored is refused, which
        // leaves the library as it was.
        let stored = unsafe { active.library.StorePipeline(PCWSTR(wide.as_ptr()), pso) }.is_ok();
        if stored {
            self.stored(&active, name);
        }
        // Taken or not: a library begun anew takes it.
        self.beside(&active, name, pso);
        stored
    }

    /// `name` was stored in the library.
    fn stored(&self, active: &Active, name: &str) {
        self.added.fetch_add(1, Ordering::Relaxed);
        if active.origin.doubtful() {
            self.seen.lock().unwrap_or_else(|e| e.into_inner()).stored.insert(name.to_owned());
        }
    }

    /// `pso` is kept in the library as `name` beside the title's pipelines.
    fn beside(&self, active: &Active, name: &str, pso: &ID3D12PipelineState) {
        if active.origin.doubtful() {
            self.seen.lock().unwrap_or_else(|e| e.into_inner()).beside.push((name.to_owned(), pso.clone()));
        }
    }

    /// Stores `pso`, made because the library of `generation` refused to
    /// load `name` (`refused`). A name that is taken is left as it is, as
    /// before, unless that shows a library of another driver
    /// ([`Library::stale`]): then the library is begun anew, and `pso` is
    /// stored in the new one.
    fn keep(
        &self,
        name: &str,
        wide: &HSTRING,
        pso: &ID3D12PipelineState,
        generation: u64,
        refused: &windows::core::Error,
    ) -> bool {
        let _all = one_call();
        let _one = same_name(name);
        let _stores = self.saving.read().unwrap_or_else(|e| e.into_inner());
        let _call = call("store", name);
        {
            let active = self.active.read().unwrap_or_else(|e| e.into_inner());
            // SAFETY: a live pipeline; a name already stored (a description that
            // differs) is refused, which leaves the library as it was.
            match unsafe { active.library.StorePipeline(PCWSTR(wide.as_ptr()), pso) } {
                Ok(()) => {
                    self.stored(&active, name);
                    return true;
                }
                Err(taken) if self.stale(&active, name, generation, &taken) => {}
                Err(_) => return false,
            }
        }
        let (anew, kept) = {
            let mut active = self.active.write().unwrap_or_else(|e| e.into_inner());
            if active.generation == generation {
                let anew = self.begin_anew(&mut active, name, wide, pso, refused);
                (anew, anew)
            } else {
                // Another thread began it anew meanwhile: that library is
                // stored in.
                // SAFETY: as above. The name is free there, or this run's
                // (the other thread made the same pipeline).
                let stored = unsafe { active.library.StorePipeline(PCWSTR(wide.as_ptr()), pso) }.is_ok();
                if stored {
                    self.stored(&active, name);
                }
                (false, stored)
            }
        };
        if anew {
            self.let_go();
        }
        kept
    }

    /// Whether `taken`, the host's refusal to store `name`, shows a library
    /// of another driver (issue 2781). The name is taken (`E_INVALIDARG`),
    /// and in the very library that refused to load it; that library was
    /// made from the file and may hold another driver's pipelines
    /// ([`Origin::doubtful`]); and no store of this run put the name there
    /// (two threads that made the same pipeline at once: the second finds
    /// the first one's, which says nothing of the file). That it is the
    /// name the host refused, and not the pipeline, is seen when an empty
    /// library takes the pipeline ([`Library::begin_anew`]).
    fn stale(&self, active: &Active, name: &str, generation: u64, taken: &windows::core::Error) -> bool {
        taken.code() == E_INVALIDARG
            && active.generation == generation
            && active.origin.doubtful()
            && driver_check()
            && !self.seen.lock().unwrap_or_else(|e| e.into_inner()).stored.contains(name)
    }

    /// Begins the library anew (see the module's notes): the run goes on
    /// with an empty one, in which `pso` is stored as `name`, and the
    /// library made from the file is given up with all that is in it.
    /// `refused` is the host's answer to the load of `name`. What the run
    /// keeps in the library beside the title's pipelines goes into the new
    /// one ([`Seen::beside`]): the places of static samplers are checked
    /// against those ([`super::places`]), and the pipelines stored from now
    /// on hold the places that check found. False, and nothing changed, if
    /// the host makes no empty library, or the empty one does not take
    /// `pso` either (it was not the name, then, that the old one refused).
    fn begin_anew(
        &self,
        active: &mut Active,
        name: &str,
        wide: &HSTRING,
        pso: &ID3D12PipelineState,
        refused: &windows::core::Error,
    ) -> bool {
        let fresh = match made(&self.device, &[]) {
            Ok(fresh) => fresh,
            Err(e) => {
                tracing::warn!(
                    name,
                    error = %e,
                    "host pipeline library entry could not be loaded or replaced, and the host made no empty library to start instead"
                );
                return false;
            }
        };
        // SAFETY: a live pipeline.
        if unsafe { fresh.StorePipeline(PCWSTR(wide.as_ptr()), pso) }.is_err() {
            return false;
        }
        tracing::warn!(
            name,
            error = %refused,
            "host pipeline library entry could not be loaded or replaced; discarding stale library and starting an empty one"
        );
        let seen = std::mem::take(&mut *self.seen.lock().unwrap_or_else(|e| e.into_inner()));
        let mut again = 0u64;
        for (name, pso) in &seen.beside {
            let wide = HSTRING::from(name.as_str());
            // SAFETY: a live pipeline; one kept twice is refused the second
            // time.
            again += u64::from(unsafe { fresh.StorePipeline(PCWSTR(wide.as_ptr()), pso) }.is_ok());
        }
        let generation = active.generation + 1;
        let old = std::mem::replace(
            active,
            Active {
                library: fresh,
                blob: Blob::None,
                generation,
                origin: Origin::Empty,
                noted: AtomicBool::new(false),
                anew: AtomicBool::new(true),
            },
        );
        // `pso` and what was stored again: what was stored since the last
        // save went with the old library.
        self.added.store(1 + again, Ordering::Relaxed);
        // No one finds the old file's view from here on; who found it
        // before still reads it (`retired`).
        if self.published.load(Ordering::Relaxed) {
            VIEW[0].store(0, Ordering::Release);
            VIEW[1].store(0, Ordering::Release);
            BLOB.store(0, Ordering::Relaxed);
        }
        let Active { library, blob, .. } = old;
        // The host's last reference to the old library: it reads the bytes
        // no more. Bytes held in memory go; a mapped file stays mapped.
        drop(library);
        if matches!(blob, Blob::Mapped(_))
            && let Err(blob) = self.retired.set(blob)
        {
            std::mem::forget(blob);
        }
        crate::host::trail(|| {
            format!(
                "pipeline library: begun anew ({name} was neither loaded nor replaced: {refused}); {again} of {} pipelines kept beside the title's stored again",
                seen.beside.len()
            )
        });
        true
    }

    /// Lets the pages of the file an earlier library was made from go from
    /// the process's memory, as [`trim`] does for the run's library: the
    /// host read them, and nothing reads them again. The view itself stays
    /// (`retired`).
    fn let_go(&self) {
        let Some(Blob::Mapped(file)) = self.retired.get() else { return };
        // SAFETY: our view, mapped for as long as `self` lives. Unlocking
        // pages that are not locked fails, as expected, and takes them out
        // of the working set (see `trim`).
        unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(file.at.Value, file.len) };
        crate::host::trail(|| {
            format!("pipeline library: the pages of the file it was begun anew from let go ({} bytes)", file.len)
        });
    }

    /// Brings the line beside the library's file in `dir` up to what is
    /// known of the library ([`NOTE_FILE`]); `replaced` when a save just put
    /// the library in the file's place. A library this run began empty is
    /// noted as this driver's once it is the file. One taken over from a
    /// file with no line is noted as possibly older at the first save; one
    /// whose line names another driver (the check off), once this run's
    /// pipelines are written into the file. Under a driver the system does
    /// not name, a library that is written keeps no line.
    fn note(&self, dir: &std::path::Path, active: &Active, replaced: bool) {
        let path = dir.join(NOTE_FILE);
        let Some(stamp) = &self.stamp else {
            if replaced {
                let _ = std::fs::remove_file(path);
            }
            return;
        };
        if active.noted.load(Ordering::Relaxed) {
            return;
        }
        let older = match active.origin {
            Origin::Empty if replaced => "",
            Origin::Unnoted => OLDER,
            Origin::Another if replaced => OLDER,
            _ => return,
        };
        match write_atomically(&path, format!("{stamp}{older}\n").as_bytes()) {
            Ok(()) => active.noted.store(true, Ordering::Relaxed),
            Err(e) => tracing::warn!(error = %e, "the host pipeline library's driver could not be noted beside it"),
        }
    }
}

fn library() -> Option<&'static Library> {
    static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| {
            let host = crate::host::host()?;
            let device = host.device.cast::<ID3D12Device1>().ok()?;
            let dir = DIR.get().map(PathBuf::as_path);
            let library = open_in(&device, dir, dir.and_then(|_| stamp(host)));
            match &library {
                Some(library) => library.publish(),
                None => tracing::warn!("no host pipeline library: pipelines are not kept"),
            }
            library
        })
        .as_ref()
}

/// The adapter and driver the host device is on, as [`NOTE_FILE`] names
/// them. `None` if the system does not tell them: no line is compared or
/// written then.
fn stamp(host: &crate::host::Host) -> Option<String> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
    };
    // SAFETY: plain queries.
    let adapter = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
    }
    .ok()?;
    stamp_of(&adapter, host.driver())
}

/// The line for the adapter `adapter` with the driver `driver`: the
/// adapter's vendor, device, subsystem and revision numbers, and the
/// driver's version as the system counts it (`Host::driver`; 0: not known,
/// and then there is no line).
fn stamp_of(adapter: &windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_DESC1, driver: i64) -> Option<String> {
    (driver != 0).then(|| {
        format!(
            "vendor={:#06x} device={:#06x} subsys={:#010x} rev={:#04x} driver={driver}",
            adapter.VendorId, adapter.DeviceId, adapter.SubSysId, adapter.Revision
        )
    })
}

/// What the line beside the library's file in `dir` says, if there is one
/// that can be read.
fn noted(dir: &std::path::Path) -> Option<String> {
    let text = std::fs::read(dir.join(NOTE_FILE)).ok()?;
    Some(String::from_utf8_lossy(&text).trim().to_owned())
}

/// Deletes the files of the library in `dir`, which is another driver's:
/// the one a save left beside it, the library, and then its line. The line
/// stays while a file does (something else has it open): it goes on saying
/// whose that file is.
fn discard(dir: &std::path::Path) {
    let gone = |file: &str| match std::fs::remove_file(dir.join(file)) {
        Ok(()) => true,
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    };
    // Both, whatever comes of the first.
    let files = [gone(NEXT_FILE), gone(LIBRARY_FILE)];
    if !(files == [true, true] && gone(NOTE_FILE)) {
        tracing::warn!("the host pipeline library of another driver could not be deleted; it is not used");
    }
}

/// A library made from `bytes` (none: an empty one; passed a real null
/// pointer so VKD3D-Proton does not reject a dangling empty-slice pointer).
fn made(device: &ID3D12Device1, bytes: &[u8]) -> windows::core::Result<ID3D12PipelineLibrary1> {
    let ptr = if bytes.is_empty() { std::ptr::null() } else { bytes.as_ptr().cast() };
    let mut raw: Option<ID3D12PipelineLibrary> = None;
    // SAFETY: `ptr` is null when `bytes.len() == 0`, else points to `bytes`
    // which outlive the library (kept beside it).
    unsafe {
        (Interface::vtable(device).CreatePipelineLibrary)(
            Interface::as_raw(device),
            ptr,
            bytes.len(),
            &ID3D12PipelineLibrary::IID,
            (&raw mut raw).cast(),
        )
        .ok()?;
    }
    raw.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?.cast()
}

/// An empty library: nothing of it is in a file yet.
fn begun(device: &ID3D12Device1, stamp: Option<String>) -> Option<Library> {
    let library = made(device, &[]).ok()?;
    Some(Library::of(device, library, Blob::None, Origin::Empty, stamp))
}

/// The library kept in the folder `dir` (none: an empty one that is not
/// kept), for a device on the adapter and driver `stamp` names. A library
/// whose line names another adapter or driver is not made (see the
/// module's notes): its files are deleted, and an empty one is begun.
fn open_in(device: &ID3D12Device1, dir: Option<&std::path::Path>, stamp: Option<String>) -> Option<Library> {
    let Some(dir) = dir else { return open(device, Blob::None, Origin::Empty, stamp) };
    let origin = match (&stamp, stamp.as_ref().and_then(|_| noted(dir))) {
        (Some(stamp), Some(line)) if line == *stamp => Origin::Noted,
        (Some(stamp), Some(line)) if line.strip_suffix(OLDER) == Some(stamp.as_str()) => Origin::Older,
        (Some(stamp), Some(line)) => {
            // What the line says, whatever is in the file.
            let line: String = line.chars().take(160).flat_map(char::escape_debug).collect();
            if driver_check() {
                tracing::info!(
                    noted = %line,
                    now = %stamp,
                    "host pipeline library is from another driver; starting an empty one"
                );
                crate::host::trail(|| {
                    format!("pipeline library: another driver's ({line}), its files deleted; an empty one begun")
                });
                discard(dir);
                return begun(device, Some(stamp.clone()));
            }
            tracing::info!(
                noted = %line,
                now = %stamp,
                "host pipeline library is from another driver; used as it is (LEONIDA_LIBRARY_DRIVER_CHECK=0)"
            );
            Origin::Another
        }
        _ => Origin::Unnoted,
    };
    open(device, Blob::of(dir), origin, stamp)
}

/// The library in `blob`, whose pipelines are those `origin` says, or an
/// empty one if the host rejects the blob (an adapter or driver change,
/// damage).
fn open(device: &ID3D12Device1, blob: Blob, origin: Origin, stamp: Option<String>) -> Option<Library> {
    if !blob.bytes().is_empty() {
        match made(device, blob.bytes()) {
            Ok(library) => {
                let bytes = blob.bytes().len();
                tracing::info!(
                    bytes,
                    mapped = matches!(blob, Blob::Mapped(_)),
                    pipelines = ?origin,
                    "host pipeline library loaded"
                );
                return Some(Library::of(device, library, blob, origin, stamp));
            }
            Err(e) => tracing::info!(error = %e, "host pipeline library rejected; starting an empty one"),
        }
    } else {
        tracing::info!("no host pipeline library yet; starting an empty one");
    }
    // The rejected bytes are let go (a mapped file is unmapped) before the
    // empty library is made: nothing reads them any more.
    drop(blob);
    begun(device, stamp)
}

/// A pipeline's name in the library: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The pipeline named `name`: loaded from the library by `load` if it is
/// there with the same description, else made by `create` and stored. With
/// no name it is made by `create` alone, outside the library.
pub(crate) fn pipeline(
    name: Option<&str>,
    load: impl FnOnce(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let Some((name, library)) = name.and_then(|name| library().map(|library| (name, library))) else {
        MADE.fetch_add(1, Ordering::Relaxed);
        return create();
    };
    pipeline_in(library, name, load, create)
}

/// As [`pipeline`], in `library`.
fn pipeline_in(
    library: &Library,
    name: &str,
    load: impl FnOnce(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let wide = HSTRING::from(name);
    let began = std::time::Instant::now();
    let (loaded, generation) = {
        let _all = one_call();
        let _one = same_name(name);
        let active = library.active.read().unwrap_or_else(|e| e.into_inner());
        let _call = call("load", name);
        (load(&active.library, PCWSTR(wide.as_ptr())), active.generation)
    };
    // The load read the library's file (see `trim`).
    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
    TRIMMED.store(false, Ordering::Relaxed);
    let refused = match loaded {
        Ok(pso) => {
            LOADED.fetch_add(1, Ordering::Relaxed);
            LAST_KEPT.with(|kept| kept.set(true));
            crate::host::trail(|| {
                let label = LABEL.with(|l| l.borrow().clone());
                format!("pipeline library: loaded {label} in {:.1} ms", began.elapsed().as_secs_f64() * 1e3)
            });
            return Ok(pso);
        }
        Err(e) => e,
    };
    // Compiled outside any lock: compiles take up to seconds.
    let pso = {
        let _call = call("make", name);
        create()?
    };
    MADE.fetch_add(1, Ordering::Relaxed);
    crate::host::trail(|| {
        let label = LABEL.with(|l| l.borrow().clone());
        format!(
            "pipeline library: made {label} in {:.1} ms (the library did not load it: {refused})",
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    if library.keep(name, &wide, &pso, generation, &refused) {
        LAST_KEPT.with(|kept| kept.set(true));
    }
    Ok(pso)
}

/// Whether a pipeline with static samplers is kept in the library under its
/// plain name: on every card but NVIDIA's. That driver restores a pipeline
/// with the places its static samplers had in the table of the process
/// that stored it; in a process that made static samplers in another order
/// it samples through others (a wrong filter or address mode). There such
/// pipelines are kept by the places of their samplers, or made by the
/// driver every run ([`super::places`]).
/// `LEONIDA_LIBRARY_STATIC_SAMPLERS=1`: under their plain names on NVIDIA
/// too, for comparison.
pub(super) fn allows_static_samplers(host: &crate::host::Host) -> bool {
    const NVIDIA: u32 = 0x10DE;
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| {
        host.adapter_vendor_id() != Some(NVIDIA)
            || std::env::var_os("LEONIDA_LIBRARY_STATIC_SAMPLERS").is_some_and(|value| value == "1")
    })
}

/// Writes the library and the early list if pipelines were added since the
/// last save and `SAVE_EVERY` has passed (or `now`).
/// The largest library ([`save`]) written while the title runs, in bytes (`LEONIDA_LIBRARY_PLAY_SAVE_MB`, 256 when
/// unset; a large value writes it whatever its size, as before). Larger, it is written at the end of the run only.
fn in_play_most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        let mb = std::env::var("LEONIDA_LIBRARY_PLAY_SAVE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256);
        mb.saturating_mul(1 << 20)
    })
}

pub(crate) fn save(now: bool) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    const SAVE_EVERY: std::time::Duration = std::time::Duration::from_secs(20);
    let (Some(dir), Some(library)) = (DIR.get(), library()) else { return };
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if !now && last.is_some_and(|t| t.elapsed() < SAVE_EVERY) {
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    save_to(dir, library, now);
}

/// Writes `library` and the lists beside it to the folder `dir`, if
/// pipelines were added since the last save (or the library was begun
/// anew) or a list changed.
fn save_to(dir: &std::path::Path, library: &Library, now: bool) {
    static TMP_NEXT: AtomicU64 = AtomicU64::new(0);
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(error = %e, "host pipeline library not saved");
        return;
    }
    let tmp = dir.join(format!("{LIBRARY_FILE}.tmp-{}-{}", std::process::id(), TMP_NEXT.fetch_add(1, Ordering::Relaxed)));
    // The bytes of the library written to `tmp`; 0 when no pipeline was
    // added: the library on disk is then what it was, and only the early
    // list is written (a title pipeline first drawn with wrote all 1,352 MB
    // of the library again: run 60's second save).
    let (bytes, active) = {
        let _all = one_call();
        // No store between asking the size and writing; loads go on.
        let _alone = library.saving.write().unwrap_or_else(|e| e.into_inner());
        // Nor is the library begun anew before its file and the line beside
        // it are written: shared until then.
        let active = library.active.read().unwrap_or_else(|e| e.into_inner());
        library.note(dir, &active, false);
        // A library begun anew counts as added to: its file is still the
        // library that was given up.
        let added = library.added.load(Ordering::Relaxed) + u64::from(active.anew.load(Ordering::Relaxed));
        if !USED_CHANGED.swap(false, Ordering::Relaxed) && added == 0 {
            return;
        }
        // SAFETY: a plain query.
        let size = if added == 0 { 0 } else { unsafe { active.library.GetSerializedSize() } };
        let bytes = if added == 0 {
            0
        } else if !now && size as u64 > in_play_most() {
            // Leonida: not while the title runs. The whole library is written each time, and a pipeline made
            // while playing (a place first seen) asked for that every 20 s: with 1.2 GB of it, a frame of 8.9 s
            // as it was written, and the game ended 8 s later at the next one (run rs2-r1440, 2026-11-28). What
            // was made stays counted, and the end of the run writes it ([`super::save_pipeline_cache`]); the
            // driver's own cache on disk keeps those pipelines meanwhile. The list of pipelines to start early
            // is still written below (it is small).
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(
                    bytes = size,
                    most = in_play_most(),
                    "host pipeline library: not written while the title runs (it is larger than LEONIDA_LIBRARY_PLAY_SAVE_MB); the end of the run writes it"
                )
            });
            0
        } else {
            let _call = call("serialise", "the whole library");
            if let Err(e) = serialise(&active.library, &tmp, size) {
                tracing::warn!(error = %e, "host pipeline library not serialised");
                let _ = std::fs::remove_file(&tmp);
                return;
            }
            library.added.store(0, Ordering::Relaxed);
            SAVED.store(size as u64, Ordering::Relaxed);
            size
        };
        (bytes, active)
    };
    // Through `used`: a process that asked for none yet (`leonida shaders`)
    // must not write the earlier runs' list over with nothing.
    let used: Vec<String> = used().iter().flatten().cloned().collect();
    let library_written = if bytes > 0 {
        match replace_library(dir, &tmp) {
            Ok(in_place) => {
                if in_place && VIEW[0].load(Ordering::Acquire) != 0 {
                    REPLACED[1].store(crate::host::now_ms(), Ordering::Relaxed);
                    REPLACED[0].fetch_add(1, Ordering::Relaxed);
                }
                crate::host::trail(|| {
                    format!(
                        "pipeline library: saved {bytes} bytes, {}",
                        if in_place { "renamed over the library's file" } else { "left beside the library's file for the next start" }
                    )
                });
                // The library begun anew is the file now, or will be at the next
                // start.
                active.anew.store(false, Ordering::Relaxed);
                if in_place {
                    library.note(dir, &active, true);
                }
                Ok(())
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                Err(e)
            }
        }
    } else {
        Ok(())
    };
    drop(active);
    let slow: Vec<String> = slow_ones().iter().flatten().map(|(key, ms)| format!("{key} {ms}")).collect();
    let written = library_written
        .and_then(|()| write_atomically(&dir.join(SLOW_FILE), slow.join("\n").as_bytes()))
        .and_then(|()| write_atomically(&dir.join(EARLY_FILE), used.join("\n").as_bytes()));
    match written {
        Ok(()) => tracing::info!(
            bytes,
            early = used.len(),
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipeline library saved"
        ),
        Err(e) => tracing::warn!(error = %e, "host pipeline library not saved"),
    }
}

/// Writes the library's `size` serialised bytes to the file `tmp`: through
/// a mapping of that file, so that the bytes are the file's pages and not
/// 1.3 GB more of the process's own memory for the seconds a save takes;
/// through a buffer where the file cannot be mapped (and with
/// `LEONIDA_LIBRARY_MAP=0`).
fn serialise(library: &ID3D12PipelineLibrary1, tmp: &std::path::Path, size: usize) -> std::io::Result<()> {
    let failed = |e: windows::core::Error| std::io::Error::other(e.to_string());
    if mapped()
        && let Some(mut file) = Mapped::create(tmp, size)
    {
        // SAFETY: a buffer of the size the library asks for.
        return unsafe { library.Serialize(file.bytes_mut()) }.map_err(failed);
    }
    let mut bytes = vec![0u8; size];
    // SAFETY: a buffer of the size the library asks for.
    unsafe { library.Serialize(&mut bytes) }.map_err(failed)?;
    std::fs::write(tmp, &bytes)
}

/// Renames the written library `tmp` over the library's file in `dir`. This
/// run may have that file mapped: Windows 11 replaces a mapped file, and
/// the mapping goes on reading the old one for as long as a handle on it
/// is open ([`holds`]; with none, only the pages in memory at that moment
/// stay: the rest read as zeros). Where a system refuses, the new library
/// is left beside it as [`NEXT_FILE`] for the next start.
fn replace_library(dir: &std::path::Path, tmp: &std::path::Path) -> std::io::Result<bool> {
    if std::fs::rename(tmp, dir.join(LIBRARY_FILE)).is_ok() {
        let _ = std::fs::remove_file(dir.join(NEXT_FILE));
        return Ok(true);
    }
    std::fs::rename(tmp, dir.join(NEXT_FILE)).map(|()| false)
}

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`: a reader never sees a part. Serialised so concurrent worker and
/// shutdown saves do not race on the same staging file or target rename.
fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::AtomicU64;
    static WRITING: Mutex<()> = Mutex::new(());
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let _guard = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp-{}-{n}", std::process::id()));
    let tmp = path.with_file_name(name);
    let res = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, path));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// How long each title pipeline that took long to make took, in ms (beside
/// the early list; a key may be there more than once).
const SLOW_FILE: &str = "slow-pipelines.txt";
/// A pipeline that takes this long is one ([`slow`]).
pub(crate) const SLOW_MS: u64 = 1000;
static SLOW: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);

fn slow_ones() -> std::sync::MutexGuard<'static, Option<std::collections::HashMap<String, u64>>> {
    let mut slow = SLOW.lock().unwrap_or_else(|e| e.into_inner());
    if slow.is_none() {
        let listed = DIR.get().and_then(|d| std::fs::read_to_string(d.join(SLOW_FILE)).ok()).unwrap_or_default();
        *slow = Some(
            listed
                .lines()
                .filter_map(|l| l.split_once(' '))
                .filter_map(|(key, ms)| Some((key.to_owned(), ms.parse().ok()?)))
                .collect(),
        );
    }
    slow
}

/// Whether making the title pipeline with `key` took [`SLOW_MS`] in this or
/// an earlier run.
pub(crate) fn slow(key: &str) -> bool {
    slow_ones().as_ref().is_some_and(|s| s.contains_key(key))
}

/// The title pipeline with `key` took `ms` to make.
pub(crate) fn note_time(key: &str, ms: u64) {
    if ms < SLOW_MS {
        return;
    }
    let mut slow = slow_ones();
    let known = slow.get_or_insert_default().entry(key.to_owned()).or_insert(0);
    if ms > *known {
        *known = ms;
        // With the next save of the early list.
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
}

/// Title pipeline keys requested by draws or dispatches (this run and the last).
static USED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
static USED_CHANGED: AtomicBool = AtomicBool::new(false);

fn used() -> std::sync::MutexGuard<'static, Option<HashSet<String>>> {
    let mut used = USED.lock().unwrap_or_else(|e| e.into_inner());
    if used.is_none() {
        let listed = DIR
            .get()
            .and_then(|d| std::fs::read_to_string(d.join(EARLY_FILE)).ok())
            .unwrap_or_default();
        let set: HashSet<String> = listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
        tracing::info!(pipelines = set.len(), "title pipelines to start early");
        *used = Some(set);
    }
    used
}

/// Whether the title pipeline with `key` was requested in this or an earlier run.
///
/// `LEONIDA_EARLY_ALL=1`: every title pipeline is started at creation,
/// requested before or not, so that the driver's own cache holds it for
/// later runs.
pub(crate) fn wanted_early(key: &str) -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    if *ALL.get_or_init(|| std::env::var_os("LEONIDA_EARLY_ALL").is_some_and(|v| v == "1")) {
        return true;
    }
    used().as_ref().is_some_and(|s| s.contains(key))
}

/// A draw or dispatch requested the title pipeline with `key`.
pub(crate) fn note_used(key: &str) {
    let mut used = used();
    let set = used.get_or_insert_with(HashSet::new);
    if set.len() < EARLY_MAX && set.insert(key.to_owned()) {
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bypassing_the_library_calls_pipeline_creation() {
        let created = std::cell::Cell::new(false);
        let result = pipeline(
            None,
            |_, _| panic!("loaded a pipeline without a library name"),
            || {
                created.set(true);
                Err(windows::core::Error::empty())
            },
        );
        assert!(created.get());
        assert!(result.is_err());
    }

    #[test]
    fn names_change_with_what_goes_into_the_pipeline() {
        let a = name("graphics", b"root", &[b"vs", b"ps"], "state");
        assert_eq!(a, name("graphics", b"root", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps2"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps"], "state2"));
        assert_ne!(a, name("graphics", b"root2", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("mesh", b"root", &[b"vs", b"ps"], "state"));
        // Parts do not run into each other.
        assert_ne!(a, name("graphics", b"root", &[b"vsp", b"s"], "state"));
    }

    #[test]
    fn a_rejected_blob_gives_an_empty_library() {
        let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else {
            return; // no host GPU here
        };
        let library = open(&device, Blob::Held(b"not a pipeline library".repeat(16)), Origin::Unnoted, None)
            .expect("an empty library");
        let active = library.active.read().unwrap();
        // SAFETY: a plain query on a live library.
        assert!(unsafe { active.library.GetSerializedSize() } > 0);
        assert!(matches!(active.blob, Blob::None));
        assert_eq!(active.origin, Origin::Empty);
    }

    /// A mapped file reads as the file's bytes, a file written through a
    /// mapping holds what was written, and the library's file can be
    /// replaced while it is mapped (or the new one waits as the next).
    #[test]
    fn the_library_file_is_mapped_and_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        assert!(matches!(Blob::of(dir.path()), Blob::None), "no file yet");
        std::fs::write(&path, b"").unwrap();
        assert!(matches!(Blob::of(dir.path()), Blob::None), "an empty file");
        let old: Vec<u8> = (0..200_000u32).map(|i| i as u8).collect();
        std::fs::write(&path, &old).unwrap();
        let blob = Blob::of(dir.path());
        assert!(matches!(blob, Blob::Mapped(_)) || !mapped());
        assert_eq!(blob.bytes(), &old[..]);
        // A save while the old file is mapped.
        let tmp = path.with_extension("tmp");
        let new: Vec<u8> = (0..300_000u32).map(|i| (i * 7) as u8).collect();
        {
            let mut file = Mapped::create(&tmp, new.len()).expect("a new file, mapped");
            file.bytes_mut().copy_from_slice(&new);
        }
        assert_eq!(std::fs::read(&tmp).unwrap(), new);
        replace_library(dir.path(), &tmp).unwrap();
        assert!(!tmp.exists());
        // The mapping still reads the old library.
        assert_eq!(blob.bytes(), &old[..]);
        drop(blob);
        // The next start reads the new one, wherever the save left it.
        assert_eq!(Blob::of(dir.path()).bytes(), &new[..]);
        assert!(!dir.path().join(NEXT_FILE).exists());
    }

    /// The bytes at `at` of the pattern the test below writes.
    fn pattern(at: usize, out: &mut [u8]) {
        for (i, word) in out.chunks_exact_mut(4).enumerate() {
            let v = ((at / 4 + i) as u32).wrapping_mul(2_654_435_761).wrapping_add(1);
            word.copy_from_slice(&v.to_le_bytes());
        }
    }

    /// A file of `len` bytes (whole MiB) of [`pattern`], written past the
    /// system's cache: none of its pages is in memory afterwards. False
    /// where the folder's file system does not take such writes.
    fn write_uncached(path: &std::path::Path, len: usize) -> bool {
        use std::io::Write;
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH
        const UNCACHED: u32 = 0x2000_0000 | 0x8000_0000;
        const CHUNK: usize = 1 << 20;
        let Ok(mut file) = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(UNCACHED)
            .open(path)
        else {
            return false;
        };
        // Such writes want a buffer on a sector boundary.
        let mut store = vec![0u8; CHUNK + 4096];
        let start = store.as_ptr().align_offset(4096);
        for at in (0..len).step_by(CHUNK) {
            let chunk = &mut store[start..start + CHUNK];
            pattern(at, chunk);
            if file.write_all(chunk).is_err() {
                return false;
            }
        }
        true
    }

    /// The device loss of runs 72, 73 and 82: the library's file is
    /// replaced while it is mapped, and pages of the mapping that were not
    /// in memory then are read afterwards (in the runs: pages the trim let
    /// go and Windows gave to something else). With the file's handle kept
    /// open they still read as the old file. (With it closed, as before,
    /// all but the first few read as zeros on the PC this was found on.)
    #[test]
    fn a_replaced_library_file_still_reads_from_the_disk() {
        const LEN: usize = 8 << 20;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        if !write_uncached(&path, LEN) {
            return; // no uncached writes here: nothing to show
        }
        let mapped = Mapped::open_holding(&path, true).expect("the file, mapped");
        // A save: the new library, renamed over the mapped one.
        let tmp = path.with_extension("tmp");
        {
            let mut file = Mapped::create(&tmp, LEN).expect("a new file, mapped");
            file.bytes_mut().fill(0xEE);
        }
        replace_library(dir.path(), &tmp).unwrap();
        // Every page of the old mapping, read for the first time now.
        let mut expected = vec![0u8; 4096];
        for (page, bytes) in mapped.bytes().chunks(4096).enumerate() {
            pattern(page * 4096, &mut expected);
            assert!(bytes == &expected[..], "page {page} of the replaced library no longer reads as the old file");
        }
    }

    #[test]
    fn concurrent_write_atomically_never_fails_or_truncates() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("host-pipelines.bin");
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let target = target.clone();
                std::thread::spawn(move || {
                    let payload = vec![b'a' + t as u8; 4096];
                    for _ in 0..30 {
                        write_atomically(&target, &payload).unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let final_bytes = std::fs::read(&target).unwrap();
        assert_eq!(final_bytes.len(), 4096);
        assert!(final_bytes.iter().all(|&b| b == final_bytes[0]));
    }

    /// Sets [`driver_check`] on the test's thread until dropped.
    struct Check(Option<bool>);

    fn check(on: bool) -> Check {
        Check(LIBRARY_DRIVER_CHECK_TEST.replace(Some(on)))
    }

    impl Drop for Check {
        fn drop(&mut self) {
            LIBRARY_DRIVER_CHECK_TEST.set(self.0);
        }
    }

    /// What the tests below make pipelines of on the host's card: two root
    /// signatures and two compute shaders, so that one description differs
    /// from another by either.
    struct Card {
        device: ID3D12Device1,
        /// The card's line ([`stamp`]).
        stamp: Option<String>,
        roots: [ID3D12RootSignature; 2],
        codes: [Vec<u8>; 2],
    }

    impl Card {
        /// `None` without a host GPU.
        fn new() -> Option<Card> {
            use windows::Win32::Graphics::Direct3D::ID3DBlob;
            use windows::core::s;
            let host = crate::host::host()?;
            let device = host.device.cast::<ID3D12Device1>().ok()?;
            // A buffer to write at `u0`; with `constants`, four of them at
            // `b0` beside it.
            let root = |constants: bool| -> ID3D12RootSignature {
                let parameters = [
                    D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: 0,
                                RegisterSpace: 0,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                            },
                        },
                        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                    },
                    D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Constants: D3D12_ROOT_CONSTANTS {
                                ShaderRegister: 0,
                                RegisterSpace: 0,
                                Num32BitValues: 4,
                            },
                        },
                        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                    },
                ];
                let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                    Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                    Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                        Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                            NumParameters: if constants { 2 } else { 1 },
                            pParameters: parameters.as_ptr(),
                            NumStaticSamplers: 0,
                            pStaticSamplers: std::ptr::null(),
                            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
                        },
                    },
                };
                // SAFETY: the description points at live arrays; the blob is
                // read in full before it is released.
                unsafe {
                    let mut blob: Option<ID3DBlob> = None;
                    D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).expect("serialised");
                    let blob = blob.expect("a blob");
                    let bytes =
                        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
                    device.CreateRootSignature(0, bytes).expect("a root signature")
                }
            };
            let code = |number: u32| {
                let source = format!(
                    "RWByteAddressBuffer o : register(u0);\n\
                     [numthreads(1, 1, 1)] void main() {{ o.Store(0, {number}u); }}"
                );
                crate::host::compile(&source, s!("main"), s!("cs_5_1")).expect("compiled")
            };
            let (roots, codes) = ([root(false), root(true)], [code(7), code(8)]);
            Some(Card { device, stamp: stamp(host), roots, codes })
        }

        /// The description of the compute pipeline with that root signature
        /// and that shader.
        fn desc(&self, root: usize, code: usize) -> D3D12_COMPUTE_PIPELINE_STATE_DESC {
            D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&self.roots[root]) },
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: self.codes[code].as_ptr().cast(),
                    BytecodeLength: self.codes[code].len(),
                },
                ..Default::default()
            }
        }

        fn make(&self, desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC) -> ID3D12PipelineState {
            // SAFETY: the description points at live data.
            unsafe { self.device.CreateComputePipelineState(desc) }.expect("a pipeline")
        }

        /// The bytes of a library that holds `pipelines` under those names:
        /// the file of an earlier run.
        fn file(&self, pipelines: &[(&str, &ID3D12PipelineState)]) -> Vec<u8> {
            let library = made(&self.device, &[]).expect("an empty library");
            // SAFETY: live pipelines, and a buffer of the size the library
            // asks for.
            unsafe {
                for (name, pso) in pipelines {
                    let wide = HSTRING::from(*name);
                    library.StorePipeline(PCWSTR(wide.as_ptr()), *pso).expect("stored");
                }
                let mut bytes = vec![0u8; library.GetSerializedSize()];
                library.Serialize(&mut bytes).expect("serialised");
                bytes
            }
        }

        /// A folder with such a file and no line beside it, as a run before
        /// the line was kept left it; and the file's bytes.
        fn folder(&self, pipelines: &[(&str, &ID3D12PipelineState)]) -> (tempfile::TempDir, Vec<u8>) {
            let dir = tempfile::tempdir().unwrap();
            let bytes = self.file(pipelines);
            std::fs::write(dir.path().join(LIBRARY_FILE), &bytes).unwrap();
            (dir, bytes)
        }

        /// The library of the folder `dir`, as a run opens it.
        fn open(&self, dir: &tempfile::TempDir) -> Library {
            open_in(&self.device, Some(dir.path()), self.stamp.clone()).expect("a library")
        }
    }

    /// How often `library` was begun anew, and whose pipelines it holds.
    fn state(library: &Library) -> (u64, Origin) {
        let active = library.active.read().unwrap();
        (active.generation, active.origin)
    }

    /// The host's answer if it refused (`None`: it did not).
    fn refusal<T>(answer: windows::core::Result<T>) -> Option<windows::core::HRESULT> {
        answer.err().map(|e| e.code())
    }

    /// What the host answers to a load of `name` with `desc` from `library`.
    fn load(
        library: &Library,
        name: &str,
        desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    ) -> windows::core::Result<ID3D12PipelineState> {
        let wide = HSTRING::from(name);
        let active = library.active.read().unwrap();
        // SAFETY: the description points at live data.
        unsafe { active.library.LoadComputePipeline(PCWSTR(wide.as_ptr()), desc) }
    }

    /// `name` with `desc` through `library`, as a host pipeline of the title
    /// goes ([`pipeline_in`]): the host's answer to the load if it refused,
    /// and whether the pipeline was made.
    fn through(
        card: &Card,
        library: &Library,
        name: &str,
        desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    ) -> (Option<windows::core::HRESULT>, bool) {
        let (refused, made) = (std::cell::Cell::new(None), std::cell::Cell::new(false));
        pipeline_in(
            library,
            name,
            |library, name| {
                // SAFETY: the description points at live data.
                let loaded: windows::core::Result<ID3D12PipelineState> =
                    unsafe { library.LoadComputePipeline(name, desc) };
                refused.set(loaded.as_ref().err().map(|e| e.code()));
                loaded
            },
            || {
                made.set(true);
                // SAFETY: as above.
                unsafe { card.device.CreateComputePipelineState(desc) }
            },
        )
        .expect("a pipeline");
        (refused.get(), made.get())
    }

    /// The line beside the library's file in `dir`, if there is one.
    fn line(dir: &tempfile::TempDir) -> Option<String> {
        std::fs::read_to_string(dir.path().join(NOTE_FILE)).ok()
    }

    #[test]
    fn the_adapter_and_driver_are_named_on_one_line() {
        use windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_DESC1;
        let adapter = DXGI_ADAPTER_DESC1 {
            VendorId: 0x10DE,
            DeviceId: 0x2803,
            SubSysId: 0x1234_5678,
            Revision: 0xA1,
            ..Default::default()
        };
        assert_eq!(
            stamp_of(&adapter, 9_007_199_256_360_997).as_deref(),
            Some("vendor=0x10de device=0x2803 subsys=0x12345678 rev=0xa1 driver=9007199256360997")
        );
        // Another driver, another line; no version known, no line.
        assert_ne!(stamp_of(&adapter, 9_007_199_256_360_998), stamp_of(&adapter, 9_007_199_256_360_997));
        assert_eq!(stamp_of(&adapter, 0), None);
        // The host's own: one line, the same each time it is asked for.
        if let Some(host) = crate::host::host() {
            let line = stamp(host);
            assert_eq!(line, stamp(host));
            assert!(line.is_none_or(|l| l.starts_with("vendor=0x") && l.is_ascii() && !l.contains('\n')));
        }
    }

    /// A library whose line names another driver is not made, and its files
    /// go (issue 2781's change of driver); with the check off it is used as
    /// before.
    #[test]
    fn a_library_of_another_driver_is_not_handed_to_the_host() {
        let Some(card) = Card::new() else {
            return; // no host GPU here
        };
        let Some(stamp) = card.stamp.clone() else {
            return; // the system tells no driver: no line is kept
        };
        let desc = card.desc(0, 0);
        let (dir, bytes) = card.folder(&[("kept", &card.make(&desc))]);
        let file = |name: &str| dir.path().join(name);
        // The same card, as an earlier driver noted it.
        let another = format!("{stamp}0\n");
        std::fs::write(file(NOTE_FILE), &another).unwrap();
        {
            let _off = check(false);
            let library = card.open(&dir);
            assert_eq!(state(&library), (0, Origin::Another));
            assert_eq!(through(&card, &library, "kept", &desc), (None, false), "loaded, as before");
            assert_eq!(line(&dir), Some(another.clone()));
        }
        // A library a save left beside the file is the old driver's too.
        std::fs::write(file(NEXT_FILE), &bytes).unwrap();
        let _on = check(true);
        let library = card.open(&dir);
        assert_eq!(state(&library), (0, Origin::Empty));
        for name in [LIBRARY_FILE, NEXT_FILE, NOTE_FILE] {
            assert!(!file(name).exists(), "{name} is left");
        }
        // What only the old file held is not there: it is made, stored and
        // saved, and the line names this driver.
        assert_eq!(through(&card, &library, "kept", &desc), (Some(E_INVALIDARG), true));
        assert_eq!(library.added.load(Ordering::Relaxed), 1);
        save_to(dir.path(), &library, true);
        assert!(file(LIBRARY_FILE).exists());
        assert_eq!(line(&dir), Some(format!("{stamp}\n")));
        drop(library);
        // The next run under this driver has it from the file.
        let library = card.open(&dir);
        assert_eq!(state(&library), (0, Origin::Noted));
        assert_eq!(through(&card, &library, "kept", &desc), (None, false));
        drop(library);
        // And a run under another driver begins an empty one again, whatever
        // the line says of older pipelines.
        std::fs::write(file(NOTE_FILE), format!("{stamp}0{OLDER}\n")).unwrap();
        assert_eq!(state(&card.open(&dir)), (0, Origin::Empty));
        assert!(!file(LIBRARY_FILE).exists());
    }

    /// A library of another driver whose file cannot be deleted (something
    /// has it open) is not used either, and no line calls that file this
    /// driver's.
    #[test]
    fn a_library_of_another_driver_that_cannot_be_deleted_is_not_called_this_drivers() {
        use std::os::windows::fs::OpenOptionsExt;
        let Some(card) = Card::new() else {
            return; // no host GPU here
        };
        let Some(stamp) = card.stamp.clone() else {
            return; // the system tells no driver: no line is kept
        };
        let _on = check(true);
        let desc = card.desc(0, 0);
        let (dir, bytes) = card.folder(&[("kept", &card.make(&desc))]);
        let file = |name: &str| dir.path().join(name);
        std::fs::write(file(NOTE_FILE), format!("{stamp}0\n")).unwrap();
        // Something has the old library open and shares it with no one.
        let held = std::fs::OpenOptions::new().read(true).share_mode(0).open(file(LIBRARY_FILE)).unwrap();
        let library = card.open(&dir);
        assert_eq!(state(&library), (0, Origin::Empty), "it is not used");
        assert_eq!(through(&card, &library, "kept", &desc), (Some(E_INVALIDARG), true));
        save_to(dir.path(), &library, true);
        drop((library, held));
        // The line names this driver only if this driver's library is the
        // file (where the system let the old one go after all).
        let ours = !file(NEXT_FILE).exists() && std::fs::read(file(LIBRARY_FILE)).is_ok_and(|now| now != bytes);
        assert_eq!(line(&dir) == Some(format!("{stamp}\n")), ours);
        // The next run uses what the line vouches for, and nothing else.
        let library = card.open(&dir);
        assert_eq!(state(&library), (0, if ours { Origin::Noted } else { Origin::Empty }));
    }

    /// Issue 2781 as it was (the check off). The file's pipeline is refused
    /// with `E_INVALIDARG` (here its description differs, as the old
    /// driver's pipeline was not the new driver's), the pipeline made in its
    /// stead cannot take the name, and the next run finds the same.
    #[test]
    fn with_the_check_off_a_refused_pipeline_is_made_in_every_run() {
        let Some(card) = Card::new() else {
            return; // no host GPU here
        };
        let _off = check(false);
        let (old, new) = (card.desc(0, 0), card.desc(1, 0));
        let (dir, bytes) = card.folder(&[("test_pso_a", &card.make(&old))]);
        for _run in 0..2 {
            let library = card.open(&dir);
            assert_eq!(through(&card, &library, "test_pso_a", &new), (Some(E_INVALIDARG), true));
            // Not stored: the name is taken, and stays so.
            assert_eq!(library.added.load(Ordering::Relaxed), 0);
            let wide = HSTRING::from("test_pso_a");
            // SAFETY: a live pipeline.
            let taken = unsafe {
                library.active.read().unwrap().library.StorePipeline(PCWSTR(wide.as_ptr()), &card.make(&new))
            };
            assert_eq!(refusal(taken), Some(E_INVALIDARG));
            assert_eq!(refusal(load(&library, "test_pso_a", &new)), Some(E_INVALIDARG));
            assert!(load(&library, "test_pso_a", &old).is_ok());
            assert_eq!(state(&library).0, 0);
            // The save has nothing to write: the file stays the old one.
            save_to(dir.path(), &library, true);
            drop(library);
            assert_eq!(std::fs::read(dir.path().join(LIBRARY_FILE)).unwrap(), bytes);
        }
    }

    /// The same with the check on: the run begins the library anew. The
    /// pipeline made is stored and loaded from then on, the old library is
    /// given up with all that is in it, and the save writes the new one
    /// over the file, under this driver's line.
    #[test]
    fn a_pipeline_neither_loaded_nor_replaced_begins_the_library_anew() {
        let Some(card) = Card::new() else {
            return; // no host GPU here
        };
        let _on = check(true);
        let (old, new, other) = (card.desc(0, 0), card.desc(1, 0), card.desc(0, 1));
        // The file mapped, as a run has it, and its bytes held in memory.
        for held in [false, true] {
            let (dir, bytes) = card.folder(&[("test_pso_a", &card.make(&old)), ("other", &card.make(&other))]);
            let library = if held {
                open(&card.device, Blob::Held(bytes.clone()), Origin::Unnoted, card.stamp.clone()).expect("a library")
            } else {
                card.open(&dir)
            };
            assert_eq!(state(&library), (0, Origin::Unnoted));
            let mapped = matches!(library.active.read().unwrap().blob, Blob::Mapped(_));
            assert_eq!(through(&card, &library, "test_pso_a", &new), (Some(E_INVALIDARG), true));
            assert_eq!(state(&library), (1, Origin::Empty));
            assert_eq!(library.added.load(Ordering::Relaxed), 1);
            // Loaded now, not made.
            let began = std::time::Instant::now();
            assert_eq!(through(&card, &library, "test_pso_a", &new), (None, false));
            println!("loaded from the library begun anew in {:.3} ms", began.elapsed().as_secs_f64() * 1e3);
            // The old library is gone with all that was in it.
            assert_eq!(refusal(load(&library, "test_pso_a", &old)), Some(E_INVALIDARG));
            assert_eq!(refusal(load(&library, "other", &other)), Some(E_INVALIDARG));
            // Its mapped file stays mapped (`trim` and `removal_note` may
            // be reading it) and reads as it did; bytes held in memory go.
            assert!(matches!(library.active.read().unwrap().blob, Blob::None));
            match library.retired.get() {
                Some(Blob::Mapped(file)) => assert!(mapped && file.bytes() == &bytes[..]),
                Some(_) => panic!("only a mapped file is kept"),
                None => assert!(!mapped),
            }
            // The save writes the new library over the old file, and the
            // line says whose it is.
            save_to(dir.path(), &library, true);
            assert!(!library.active.read().unwrap().anew.load(Ordering::Relaxed));
            assert_eq!(library.added.load(Ordering::Relaxed), 0);
            let in_place = !dir.path().join(NEXT_FILE).exists();
            if in_place {
                assert_ne!(std::fs::read(dir.path().join(LIBRARY_FILE)).unwrap(), bytes);
                assert_eq!(line(&dir), card.stamp.as_ref().map(|stamp| format!("{stamp}\n")));
            }
            drop(library);
            // The next run has the pipeline from the file.
            let library = card.open(&dir);
            if in_place && card.stamp.is_some() {
                assert_eq!(state(&library), (0, Origin::Noted));
            }
            assert_eq!(through(&card, &library, "test_pso_a", &new), (None, false));
            assert_eq!(refusal(load(&library, "other", &other)), Some(E_INVALIDARG));
        }
    }

    /// Two threads that make the same new pipeline at once: the second
    /// finds the name taken by the first one's. That is this run's
    /// pipeline, says nothing of the file, and begins nothing anew.
    #[test]
    fn a_name_stored_in_this_run_does_not_begin_the_library_anew() {
        let Some(card) = Card::new() else {
            return; // no host GPU here
        };
        let _on = check(true);
        let (old, new) = (card.desc(0, 0), card.desc(1, 1));
        let file = card.file(&[("old", &card.make(&old))]);
        let library = open(&card.device, Blob::Held(file), Origin::Unnoted, card.stamp.clone()).expect("a library");
        // One after the other: the first stores it; the second was refused
        // the load before that, and makes it too.
        assert_eq!(through(&card, &library, "test_pso_x", &new), (Some(E_INVALIDARG), true));
        let second = pipeline_in(
            &library,
            "test_pso_x",
            |_, _| Err(E_INVALIDARG.into()),
            // SAFETY: the description points at live data.
            || unsafe { card.device.CreateComputePipelineState(&new) },
        );
        assert!(second.is_ok());
        assert_eq!((state(&library), library.added.load(Ordering::Relaxed)), ((0, Origin::Unnoted), 1));
        // And at once: no thread makes it before every thread was refused
        // the load.
        const THREADS: usize = 4;
        let refused = std::sync::Barrier::new(THREADS);
        std::thread::scope(|scope| {
            for _ in 0..THREADS {
                scope.spawn(|| {
                    let _on = check(true);
                    let desc = card.desc(0, 1);
                    let made = pipeline_in(
                        &library,
                        "test_pso_y",
                        // SAFETY: the description points at live data.
                        |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                        || {
                            refused.wait();
                            // SAFETY: as above.
                            unsafe { card.device.CreateComputePipelineState(&desc) }
                        },
                    );
                    assert!(made.is_ok());
                });
            }
        });
        assert_eq!((state(&library), library.added.load(Ordering::Relaxed)), ((0, Origin::Unnoted), 2));
        // The file's own pipeline is still there.
        assert_eq!(through(&card, &library, "old", &old), (None, false));
    }

    /// Threads that find the old driver's pipelines at the same time begin
    /// the library anew once, and each one's pipeline is in the new one.
    #[test]
    fn threads_that_find_it_out_together_begin_the_library_anew_once() {
        let Some(card) = Card::new() else {
            return; // no host GPU here
        };
        let _on = check(true);
        const THREADS: usize = 8;
        const EACH: usize = 6;
        let (old, new) = (card.desc(0, 0), card.desc(1, 1));
        let made = card.make(&old);
        // In the file under the old description: `kept` are asked for as
        // they are, `stale` with the new one.
        let names = |kind: &str| (0..EACH).map(|n| format!("{kind} {n}")).collect::<Vec<_>>();
        let (kept, stale) = (names("kept"), names("stale"));
        let in_file: Vec<_> = kept.iter().chain(&stale).map(|name| (name.as_str(), &made)).collect();
        let library = open(&card.device, Blob::Held(card.file(&in_file)), Origin::Unnoted, card.stamp.clone())
            .expect("a library");
        let start = std::sync::Barrier::new(THREADS);
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let (card, library, start, kept, stale) = (&card, &library, &start, &kept, &stale);
                scope.spawn(move || {
                    let _on = check(true);
                    let (old, new) = (card.desc(0, 0), card.desc(1, 1));
                    start.wait();
                    for n in 0..EACH {
                        let n = (n + thread) % EACH;
                        for (name, desc) in [(&kept[n], &old), (&stale[n], &new)] {
                            let made = pipeline_in(
                                library,
                                name,
                                // SAFETY: the description points at live data.
                                |library, name| unsafe { library.LoadComputePipeline(name, desc) },
                                // SAFETY: as above.
                                || unsafe { card.device.CreateComputePipelineState(desc) },
                            );
                            assert!(made.is_ok(), "{name}");
                        }
                    }
                });
            }
        });
        assert_eq!(state(&library), (1, Origin::Empty));
        for name in &stale {
            assert!(load(&library, name, &new).is_ok(), "{name}");
            assert_eq!(refusal(load(&library, name, &old)), Some(E_INVALIDARG), "{name}");
        }
    }

    /// What a run keeps in the library beside the title's pipelines (the
    /// pipelines the places of static samplers are checked with) is in the
    /// library begun anew: what was loaded from the file, what this run
    /// stored, and what the file refused.
    #[test]
    fn pipelines_kept_beside_the_titles_go_into_the_library_begun_anew() {
        let Some(card) = Card::new() else {
            return; // no host GPU here
        };
        let _on = check(true);
        let descs = [card.desc(0, 0), card.desc(0, 1), card.desc(1, 0), card.desc(1, 1)];
        let old = card.make(&descs[0]);
        let (dir, _) = card.folder(&[("loads", &old), ("differs", &old), ("title", &old), ("unused", &old)]);
        let library = card.open(&dir);
        // As the places are checked: each pipeline loaded, or made and
        // stored.
        let beside = |name: &str, desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC| {
            // SAFETY: the description points at live data.
            library.load(name, |library, name| unsafe { library.LoadComputePipeline(name, desc) }).is_some()
        };
        assert!(beside("loads", &descs[0]));
        assert!(!beside("differs", &descs[1]));
        assert!(!library.store("differs", &card.make(&descs[1])), "the file's has the name");
        assert!(!beside("new", &descs[2]));
        assert!(library.store("new", &card.make(&descs[2])));
        assert_eq!(state(&library), (0, Origin::Unnoted), "none of that begins it anew");
        // A pipeline of the title does.
        assert_eq!(through(&card, &library, "title", &descs[3]), (Some(E_INVALIDARG), true));
        assert_eq!(state(&library), (1, Origin::Empty));
        assert_eq!(library.added.load(Ordering::Relaxed), 4);
        let kept = [("loads", &descs[0]), ("differs", &descs[1]), ("new", &descs[2]), ("title", &descs[3])];
        for (name, desc) in kept {
            assert!(load(&library, name, desc).is_ok(), "{name}");
        }
        assert_eq!(refusal(load(&library, "unused", &descs[0])), Some(E_INVALIDARG));
        // And in its file.
        save_to(dir.path(), &library, true);
        drop(library);
        let library = card.open(&dir);
        for (name, desc) in kept {
            assert!(load(&library, name, desc).is_ok(), "{name} in the file");
        }
    }

    /// Only a library that may hold another driver's pipelines is begun
    /// anew. In one that its line calls this driver's own, a pipeline that
    /// is refused is left as it is, as before.
    #[test]
    fn a_library_this_driver_made_whole_is_not_begun_anew() {
        let Some(card) = Card::new() else {
            return; // no host GPU here
        };
        let Some(stamp) = card.stamp.clone() else {
            return; // the system tells no driver: no line is kept
        };
        let _on = check(true);
        let (old, new) = (card.desc(0, 0), card.desc(1, 0));
        let lines = [(format!("{stamp}\n"), Origin::Noted, 0), (format!("{stamp}{OLDER}\n"), Origin::Older, 1)];
        for (line, origin, anew) in lines {
            let (dir, _) = card.folder(&[("test_pso_a", &card.make(&old))]);
            std::fs::write(dir.path().join(NOTE_FILE), line).unwrap();
            let library = card.open(&dir);
            assert_eq!(state(&library), (0, origin));
            assert_eq!(through(&card, &library, "test_pso_a", &new), (Some(E_INVALIDARG), true));
            assert_eq!(state(&library).0, anew, "{origin:?}");
            // Left as it is, the file's pipeline is still there; begun
            // anew, the one just made.
            assert!(load(&library, "test_pso_a", if anew == 0 { &old } else { &new }).is_ok());
        }
    }

    /// The line says no more of a library than is known of it.
    #[test]
    fn the_line_beside_the_file_says_what_is_known_of_the_library() {
        let Some(card) = Card::new() else {
            return; // no host GPU here
        };
        let Some(stamp) = card.stamp.clone() else {
            return; // the system tells no driver: no line is kept
        };
        let (dir, bytes) = card.folder(&[("old", &card.make(&card.desc(0, 0)))]);
        let in_place = || !dir.path().join(NEXT_FILE).exists();
        // A file from before the line was kept is taken over at the first
        // save, which has nothing else to write: older pipelines may be in
        // it.
        let library = card.open(&dir);
        assert_eq!(state(&library), (0, Origin::Unnoted));
        save_to(dir.path(), &library, true);
        assert_eq!(line(&dir), Some(format!("{stamp}{OLDER}\n")));
        assert_eq!(std::fs::read(dir.path().join(LIBRARY_FILE)).unwrap(), bytes);
        drop(library);
        assert_eq!(state(&card.open(&dir)), (0, Origin::Older));
        // With the check off a library of another driver is used. Its line
        // names that driver until this run's pipelines are in the file.
        let _off = check(false);
        let another = format!("{stamp}0\n");
        std::fs::write(dir.path().join(NOTE_FILE), &another).unwrap();
        let library = card.open(&dir);
        save_to(dir.path(), &library, true);
        assert_eq!(line(&dir), Some(another));
        assert_eq!(through(&card, &library, "new", &card.desc(1, 1)), (Some(E_INVALIDARG), true));
        save_to(dir.path(), &library, true);
        if in_place() {
            assert_eq!(line(&dir), Some(format!("{stamp}{OLDER}\n")));
        }
        drop(library);
        // Under a driver the system does not name, a library that is
        // written keeps no line.
        let library = open_in(&card.device, Some(dir.path()), None).expect("a library");
        assert_eq!(state(&library), (0, Origin::Unnoted));
        assert_eq!(through(&card, &library, "newer", &card.desc(1, 0)), (Some(E_INVALIDARG), true));
        save_to(dir.path(), &library, true);
        if in_place() {
            assert_eq!(line(&dir), None);
        }
    }
}

//! What was recorded, put in order: the Chrome trace, and the text summary
//! with the chain each present came out of.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use super::record::{
    COPY_QUEUE, DEPTH, Data, Event, Kind, StallData, StallMeta, frequency, summary_path,
};

/// The process's threads at a moment.
#[derive(Default)]
pub(super) struct Threads {
    /// By number: its processor cycles so far, its name, where it started.
    all: HashMap<u32, (u64, String, usize)>,
    /// The processor's clock and the performance counter then.
    cycles: u64,
    ticks: u64,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryThreadCycleTime(thread: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQueryInformationThread(
        thread: *mut std::ffi::c_void,
        class: i32,
        out: *mut std::ffi::c_void,
        len: u32,
        returned: *mut u32,
    ) -> i32;
}

impl Threads {
    pub(super) fn now() -> Threads {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, LocalFree};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
        };
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcessId, GetThreadDescription, OpenThread, THREAD_QUERY_INFORMATION,
        };
        /// `ThreadQuerySetWin32StartAddress`.
        const START: i32 = 9;
        let mut threads = Threads::default();
        // SAFETY: a snapshot of our own, walked with a sized entry; handles
        // opened here are closed; the name is the system's, freed as asked.
        unsafe {
            let own = GetCurrentProcessId();
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snapshot == INVALID_HANDLE_VALUE {
                return threads;
            }
            let mut entry = THREADENTRY32 {
                dwSize: size_of::<THREADENTRY32>() as u32,
                ..Default::default()
            };
            let mut more = Thread32First(snapshot, &mut entry) != 0;
            while more {
                if entry.th32OwnerProcessID == own {
                    let thread = OpenThread(THREAD_QUERY_INFORMATION, 0, entry.th32ThreadID);
                    if !thread.is_null() {
                        let (mut cycles, mut start, mut name) = (0, 0usize, std::ptr::null_mut());
                        QueryThreadCycleTime(thread, &mut cycles);
                        NtQueryInformationThread(thread, START, (&raw mut start).cast(), 8, std::ptr::null_mut());
                        let mut text = String::new();
                        if GetThreadDescription(thread, &mut name) >= 0 && !name.is_null() {
                            let len = (0..).take_while(|&i| *name.add(i) != 0).count();
                            text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
                            LocalFree(name.cast());
                        }
                        CloseHandle(thread);
                        threads.all.insert(entry.th32ThreadID, (cycles, text, start));
                    }
                }
                more = Thread32Next(snapshot, &mut entry) != 0;
            }
            CloseHandle(snapshot);
            threads.cycles = std::arch::x86_64::_rdtsc();
        }
        threads.ticks = super::record::ticks();
        threads
    }
}

/// Names of addresses.
pub(super) struct Names {
    known: HashMap<usize, String>,
    symbols: Option<Symbols>,
}

/// The system's symbol library (asked for when a timeline is written, not
/// at start).
struct Symbols {
    from_address: unsafe extern "system" fn(*mut std::ffi::c_void, u64, *mut u64, *mut u8) -> i32,
    process: *mut std::ffi::c_void,
}

impl Symbols {
    fn load() -> Option<Symbols> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        type Initialize = unsafe extern "system" fn(*mut std::ffi::c_void, *const u16, i32) -> i32;
        type Options = unsafe extern "system" fn(u32) -> u32;
        // SAFETY: the system's own library and functions, by their names and
        // signatures.
        unsafe {
            let module = LoadLibraryExA(c"dbghelp.dll".as_ptr().cast(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if module.is_null() {
                return None;
            }
            let options: Options = std::mem::transmute(GetProcAddress(module, c"SymSetOptions".as_ptr().cast())?);
            let initialize: Initialize = std::mem::transmute(GetProcAddress(module, c"SymInitializeW".as_ptr().cast())?);
            let from_address = std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                unsafe extern "system" fn(*mut std::ffi::c_void, u64, *mut u64, *mut u8) -> i32,
            >(GetProcAddress(module, c"SymFromAddr".as_ptr().cast())?);
            let process = GetCurrentProcess();
            // Undecorated names, loaded when asked for, no dialogs.
            options(0x2 | 0x4 | 0x200);
            // Our symbols lie beside the program, which names them by their
            // file alone. (It fails if a backtrace was asked for before:
            // then it is there, and looks beside every module.)
            let beside = std::env::current_exe().ok().and_then(|p| Some(p.parent()?.to_path_buf())).unwrap_or_default();
            let beside: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(beside.as_os_str()).chain([0]).collect();
            initialize(process, beside.as_ptr(), 1);
            Some(Symbols { from_address, process })
        }
    }

    fn name(&self, address: usize) -> Option<String> {
        // `SYMBOL_INFO`: 88 bytes with the name's first character at 84.
        const NAME: usize = 84;
        const ROOM: usize = 512;
        let mut info = [0u64; (NAME + ROOM) / 8 + 1];
        let at = info.as_mut_ptr().cast::<u8>();
        let mut off = 0u64;
        // SAFETY: a buffer of the structure's size and the name's, its size
        // fields set as asked.
        unsafe {
            at.cast::<u32>().write(88);
            at.add(80).cast::<u32>().write(ROOM as u32);
            if (self.from_address)(self.process, address as u64 - 1, &mut off, at) == 0 {
                return None;
            }
            let name = std::ffi::CStr::from_ptr(at.add(NAME).cast());
            Some(name.to_string_lossy().into_owned())
        }
    }
}

impl Names {
    pub(super) fn new() -> Names {
        Names {
            known: HashMap::new(),
            symbols: Symbols::load(),
        }
    }

    /// The module `address` lies in, and where in it; whether it is ours.
    fn module(address: usize) -> (String, usize, bool) {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
            GetModuleHandleExW, GetModuleHandleW,
        };
        let mut module = std::ptr::null_mut();
        let mut path = [0u16; 260];
        // SAFETY: an address, no name; plain queries.
        unsafe {
            let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
            if GetModuleHandleExW(flags, address as *const u16, &mut module) == 0 {
                return ("?".into(), address, false);
            }
            let len = GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) as usize;
            let path = String::from_utf16_lossy(&path[..len]);
            let file = path.rsplit('\\').next().unwrap_or("?").to_string();
            (file, address - module as usize, module == GetModuleHandleW(std::ptr::null()))
        }
    }

    /// A name for `address`: our own functions by their names, others by
    /// their module and place in it.
    fn of(&mut self, address: usize) -> String {
        if let Some(name) = self.known.get(&address) {
            return name.clone();
        }
        let (file, at, ours) = Self::module(address);
        let name = match self.symbols.as_ref().filter(|_| ours).and_then(|s| s.name(address)) {
            Some(name) => name,
            None => format!("{}+{at:#x}", file.strip_suffix(".dll").unwrap_or(&file)),
        };
        self.known.insert(address, name.clone());
        name
    }

    /// Where a stack says the thread was: the innermost functions that are
    /// not the standard library's or this module's.
    fn site(&mut self, stack: &[usize; DEPTH]) -> String {
        let mut parts: Vec<String> = Vec::new();
        for &address in stack.iter().take_while(|a| **a != 0) {
            let name = self.of(address);
            let plain = name.trim_start_matches('<').trim_start_matches("impl$").trim_start_matches(|c: char| c.is_ascii_digit());
            let skipped = ["std::", "core::", "alloc::", "windows_core::", "windows::"].iter().any(|p| plain.starts_with(p))
                || ["timeline::hooks::", "timeline::record::"].iter().any(|p| name.contains(p))
                || ["KERNEL", "ntdll", "kernel"].iter().any(|p| name.starts_with(p));
            if !skipped {
                parts.push(name.replace("leonida_gpu::", "").replace("leonida_hle::", "hle::"));
            }
            if parts.len() == 3 {
                break;
            }
        }
        parts.join(" < ")
    }
}

/// A part of a chain: what was done, or waited for, from when to when.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Part {
    pub(super) from: u64,
    pub(super) to: u64,
    /// The thread (0: the card).
    pub(super) thread: u32,
    pub(super) cause: String,
}

/// A wait that ended, as the chains see it.
#[derive(Clone, Copy, Debug)]
struct Wait {
    t0: u64,
    t1: u64,
    object: u64,
    fence: u64,
    event: usize,
}

/// A submission: when it went to the card, from which thread, and from when
/// to when it ran there.
#[derive(Clone, Copy, Debug)]
pub(super) struct Run {
    pub(super) fence: u64,
    pub(super) t0: u64,
    pub(super) t1: u64,
    pub(super) thread: u32,
    pub(super) on: (u64, u64),
}

/// What was recorded, by thread and in order.
pub(super) struct Trace {
    pub(super) events: Vec<Event>,
    /// The spans of a thread (places among the events), by their beginning.
    spans: HashMap<u32, Vec<usize>>,
    /// The waits of a thread, by their end.
    waits: HashMap<u32, Vec<Wait>>,
    /// Who signalled an object when.
    wakes: HashMap<u64, Vec<(u64, u32)>>,
    /// The submissions, by the fence's value.
    pub(super) runs: Vec<Run>,
    pub(super) frames: Vec<(u64, u32)>,
}

impl Trace {
    /// `stamps`: the card's times of a submission by its place, as ticks.
    pub(super) fn new(mut events: Vec<Event>, stamps: &[(u64, u64)]) -> Trace {
        events.sort_by_key(|e| (e.t0, std::cmp::Reverse(e.t1)));
        let mut trace = Trace {
            events: Vec::new(),
            spans: HashMap::new(),
            waits: HashMap::new(),
            wakes: HashMap::new(),
            runs: Vec::new(),
            frames: Vec::new(),
        };
        for (i, e) in events.iter().enumerate() {
            match e.kind {
                Kind::Span | Kind::Calls | Kind::Kernel => trace.spans.entry(e.thread).or_default().push(i),
                Kind::Wait => trace.waits.entry(e.thread).or_default().push(Wait {
                    t0: e.t0,
                    t1: e.t1,
                    object: e.a,
                    fence: e.b,
                    event: i,
                }),
                Kind::Wake => trace.wakes.entry(e.a).or_default().push((e.t0, e.thread)),
                Kind::Sent => {
                    let on = (e.b as usize).checked_sub(1).and_then(|at| stamps.get(at)).copied().unwrap_or((0, 0));
                    trace.runs.push(Run {
                        fence: e.a,
                        t0: e.t0,
                        t1: e.t1,
                        thread: e.thread,
                        on,
                    });
                    trace.spans.entry(e.thread).or_default().push(i);
                }
                Kind::Frame => trace.frames.push((e.t1, e.thread)),
                Kind::Told | Kind::Poll | Kind::Sample => {}
            }
        }
        for waits in trace.waits.values_mut() {
            waits.sort_by_key(|w| w.t1);
        }
        trace.runs.sort_by_key(|r| r.fence);
        trace.events = events;
        trace
    }

    /// Who ended the wait `w` of `thread`, and when.
    fn waker(&self, thread: u32, w: &Wait) -> Option<(u32, u64)> {
        let wakes = self.wakes.get(&w.object)?;
        let end = wakes.partition_point(|k| k.0 <= w.t1);
        wakes[..end].iter().rev().take_while(|k| k.0 >= w.t0).find(|k| k.1 != thread).map(|k| (k.1, k.0))
    }

    /// What `thread` was doing in `[from, to)`, the innermost span counting;
    /// the newest part first.
    fn doing(&self, thread: u32, from: u64, to: u64, stall: bool, out: &mut Vec<Part>) {
        if from >= to {
            return;
        }
        let none = Vec::new();
        let spans = self.spans.get(&thread).unwrap_or(&none);
        // The spans that touch it (a span is at most some frames long).
        let end = spans.partition_point(|&i| self.events[i].t0 < to);
        let touching: Vec<&Event> =
            spans[..end].iter().map(|&i| &self.events[i]).filter(|e| e.t1 > from).collect();
        let mut edges: Vec<u64> = vec![from, to];
        for e in &touching {
            edges.extend([e.t0, e.t1].iter().filter(|t| **t > from && **t < to));
        }
        edges.sort_unstable();
        edges.dedup();
        let mut parts: Vec<Part> = Vec::new();
        for pair in edges.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let inner = touching.iter().filter(|e| e.t0 <= a && e.t1 >= b).max_by_key(|e| (e.t0, std::cmp::Reverse(e.t1)));
            let cause = match inner {
                Some(e) if e.kind == Kind::Calls => {
                    // Of a run of list calls, the part that was ours.
                    let ours = (b - a) * e.b.min(e.t1 - e.t0) / (e.t1 - e.t0).max(1);
                    parts.push(Part {
                        from: a,
                        to: a + ours,
                        thread,
                        cause: "recording: inside our list calls".into(),
                    });
                    parts.push(Part {
                        from: a + ours,
                        to: b,
                        thread,
                        cause: "recording: between list calls (the caller's code)".into(),
                    });
                    continue;
                }
                Some(e) if e.kind == Kind::Kernel => format!("kernel: {}", e.name),
                Some(e) if stall && e.kind == Kind::Sent => "CPU-side submission (elapsed)".into(),
                Some(e) => e.name.to_string(),
                None => OUTSIDE.into(),
            };
            match parts.last_mut() {
                Some(last) if last.cause == cause => last.to = b,
                _ => parts.push(Part { from: a, to: b, thread, cause }),
            }
        }
        out.extend(parts.into_iter().rev().filter(|p| p.from < p.to));
    }

    /// The chain that ended at `t` on `thread`, back to `until`: what that
    /// thread did since its last wait ended, then what the thread that ended
    /// the wait had done, or the card, and so on. Newest first, end to end.
    pub(super) fn chain(&self, thread: u32, t: u64, until: u64) -> Vec<Part> {
        self.chain_inner(thread, t, until, false)
    }

    /// Chain walk for stall mode where GPU execution timestamps are unmeasured.
    pub(super) fn chain_stall(&self, thread: u32, t: u64, until: u64) -> Vec<Part> {
        self.chain_inner(thread, t, until, true)
    }

    fn chain_inner(&self, mut thread: u32, mut t: u64, until: u64, stall: bool) -> Vec<Part> {
        let mut out = Vec::new();
        for _ in 0..200_000 {
            if t <= until {
                break;
            }
            let waits = self.waits.get(&thread).map_or(&[][..], |w| w);
            let last = waits[..waits.partition_point(|w| w.t1 <= t)].last().filter(|w| w.t1 > until).copied();
            let Some(w) = last else {
                self.doing(thread, until, t, stall, &mut out);
                break;
            };
            self.doing(thread, w.t1, t, stall, &mut out);
            let name = self.events[w.event].name;
            if !stall && w.fence != 0 && w.fence != COPY_QUEUE {
                match self.card(w.fence, w.t1, until, &mut out) {
                    CardWalk::Handoff(sender, at) if at < t => {
                        (thread, t) = (sender, at);
                        continue;
                    }
                    CardWalk::Handoff(_, _) | CardWalk::Unavailable => {}
                    CardWalk::ReachedUntil => break,
                }
            }
            match self.waker(thread, &w) {
                Some((other, at)) if at < t && w.fence == 0 => {
                    out.push(Part {
                        from: at.max(until),
                        to: w.t1,
                        thread,
                        cause: "woken, not running yet".into(),
                    });
                    (thread, t) = (other, at);
                }
                _ => {
                    let cause = match (w.fence, stall) {
                        (0, _) => format!("a wait nobody seen here ended ({name})"),
                        (COPY_QUEUE, false) => "the card's copy queue".into(),
                        (COPY_QUEUE, true) => {
                            "wait linked to host copy queue (GPU execution unmeasured)".into()
                        }
                        (_, false) => "the card (no times of it)".into(),
                        (_, true) => "wait linked to host fence (GPU execution unmeasured)".into(),
                    };
                    out.push(Part {
                        from: w.t0.max(until),
                        to: w.t1,
                        thread,
                        cause,
                    });
                    t = w.t0;
                }
            }
        }
        out.retain(|p| p.from < p.to);
        out
    }

    /// The card's part of a chain: it reached `fence` by `t`. Back through
    /// the submissions that stood in its queue, to the sending of one that
    /// found it idle: by whom, and when; [`CardWalk::ReachedUntil`] if that
    /// goes back before `until`, or [`CardWalk::Unavailable`] if the card's
    /// times are not known.
    fn card(&self, fence: u64, t: u64, until: u64, out: &mut Vec<Part>) -> CardWalk {
        let mut i = self.runs.partition_point(|r| r.fence < fence);
        let Some(first) = self.runs.get(i) else {
            return CardWalk::Unavailable;
        };
        if first.on == (0, 0) || first.t0 >= t {
            return CardWalk::Unavailable;
        }
        let part = |from: u64, to: u64, cause: &str| Part {
            from: from.max(until),
            to: to.max(until),
            thread: 0,
            cause: cause.into(),
        };
        let mut end = first.on.1.min(t);
        out.push(part(end, t, "the card was done, the wait not over yet"));
        loop {
            let run = self.runs[i];
            let begun = run.on.0.clamp(run.t0.min(end), end);
            out.push(part(begun, end, "the card running submissions"));
            if begun <= until {
                return CardWalk::ReachedUntil;
            }
            match i.checked_sub(1).map(|before| self.runs[before]) {
                Some(before) if before.on != (0, 0) && before.on.1 >= run.t0 => {
                    let to = before.on.1.min(begun);
                    out.push(part(to, begun, "the card between submissions"));
                    end = to;
                    i -= 1;
                    if end <= until {
                        return CardWalk::ReachedUntil;
                    }
                }
                _ => {
                    let sent = run.t1.min(begun);
                    out.push(part(sent, begun, "sent, the card not started yet"));
                    return CardWalk::Handoff(run.thread, sent);
                }
            }
        }
    }
}

enum CardWalk {
    Handoff(u32, u64),
    ReachedUntil,
    Unavailable,
}

/// The cause of what a thread did outside every span.
const OUTSIDE: &str = "outside our spans";

fn ms_at(ticks: u64, freq: u64) -> f64 {
    ticks as f64 * 1e3 / freq.max(1) as f64
}

fn ms(ticks: u64) -> f64 {
    ms_at(ticks, frequency())
}

/// `parts` by cause, the largest first.
fn by_cause(parts: &[Part], label: &dyn Fn(u32) -> String) -> Vec<(String, u64)> {
    let mut sums: BTreeMap<String, u64> = BTreeMap::new();
    for p in parts {
        let cause = if p.cause == OUTSIDE { format!("{} on {}", p.cause, label(p.thread)) } else { p.cause.clone() };
        *sums.entry(cause).or_default() += p.to - p.from;
    }
    let mut sums: Vec<(String, u64)> = sums.into_iter().collect();
    sums.sort_by_key(|s| std::cmp::Reverse(s.1));
    sums
}

const LONG_LIST_CALL: &str = "a long list call";
const LONG_LIST_CALL_PREFIX: &str = "a long list call: ";

fn is_long_list_call(name: &str) -> bool {
    name == LONG_LIST_CALL || name.starts_with(LONG_LIST_CALL_PREFIX)
}

fn list_call_op(name: &str) -> &str {
    name.strip_prefix(LONG_LIST_CALL_PREFIX).unwrap_or(name)
}

fn clean_site_name(name: String) -> String {
    name.replace("leonida_gpu::", "").replace("leonida_hle::", "hle::")
}

fn long_list_call_site(e: &Event, names: &mut Names, stacks: &[[usize; DEPTH]]) -> String {
    (e.stack as usize)
        .checked_sub(1)
        .and_then(|s| stacks.get(s))
        .map(|s| names.site(s))
        .filter(|s| !s.is_empty())
        .or_else(|| (e.a != 0).then(|| clean_site_name(names.of(e.a as usize))))
        .unwrap_or_default()
}

fn format_long_list_call(op_name: &str, site: &str, pipeline: u64) -> String {
    let op = list_call_op(op_name);
    if op == LONG_LIST_CALL && !site.is_empty() && pipeline == 0 {
        return site.to_string();
    }
    let mut parts = Vec::with_capacity(3);
    parts.push(op.to_string());
    if !site.is_empty() {
        parts.push(format!("at {site}"));
    }
    if pipeline != 0 {
        parts.push(format!("pipeline {pipeline:#x}"));
    }
    parts.join(" | ")
}

/// The summary.
pub(super) fn summary(trace: &Trace, names: &mut Names, stacks: &[[usize; DEPTH]], before: &Threads, after: &Threads) -> String {
    let mut text = String::new();
    let Some((&(start, _), &(stop, _))) = trace.frames.first().zip(trace.frames.last()) else {
        return "no frames\n".into();
    };
    let frames = (trace.frames.len() - 1).max(1) as f64;
    let mut labels: HashMap<u32, String> = HashMap::new();
    for (&id, (_, name, begun)) in after.all.iter().chain(before.all.iter()) {
        labels.entry(id).or_insert_with(|| match name.is_empty() {
            true => format!("{id} ({})", names.of(*begun + 1)),
            false => format!("{id} \"{name}\""),
        });
    }
    let label = |id: u32| match id {
        0 => "the card".to_string(),
        id => labels.get(&id).cloned().unwrap_or_else(|| id.to_string()),
    };
    let _ = writeln!(text, "{} frames in {:.1} ms ({:.1} ms a frame); {} events", frames, ms(stop - start), ms(stop - start) / frames, trace.events.len());

    // The chains.
    let mut all: Vec<Part> = Vec::new();
    for pair in trace.frames.windows(2) {
        let chain = trace.chain(pair[1].1, pair[1].0, pair[0].0);
        let _ = writeln!(text, "\nframe of {:.1} ms, present on {}: the chain it came out of, by cause", ms(pair[1].0 - pair[0].0), label(pair[1].1));
        for (cause, sum) in by_cause(&chain, &label).into_iter().take(24) {
            let _ = writeln!(text, "  {:7.2} ms  {cause}", ms(sum));
        }
        all.extend(chain);
    }
    let whole = trace.chain(trace.frames.last().map_or(0, |f| f.1), stop, start);
    let _ = writeln!(text, "\nthe chain back through all frames, per frame, by cause");
    for (cause, sum) in by_cause(&whole, &label).into_iter().take(40) {
        let _ = writeln!(text, "  {:7.2} ms  {cause}", ms(sum) / frames);
    }
    let _ = writeln!(text, "\nby thread, per frame");
    let mut by_thread: BTreeMap<u32, u64> = BTreeMap::new();
    for p in &whole {
        *by_thread.entry(p.thread).or_default() += p.to - p.from;
    }
    let mut by_thread: Vec<(u32, u64)> = by_thread.into_iter().collect();
    by_thread.sort_by_key(|t| std::cmp::Reverse(t.1));
    for (thread, sum) in by_thread {
        let _ = writeln!(text, "  {:7.2} ms  {}", ms(sum) / frames, label(thread));
    }
    let _ = writeln!(text, "\nthat chain, oldest first (parts under 0.15 ms left out; ms since the first present)");
    for p in whole.iter().rev().filter(|p| ms(p.to - p.from) >= 0.15) {
        let _ = writeln!(text, "  {:8.2} +{:6.2}  {:32} {}", ms(p.from - start), ms(p.to - p.from), label(p.thread), p.cause);
    }

    // The card.
    let runs: Vec<&Run> = trace.runs.iter().filter(|r| r.on != (0, 0) && r.on.1 > start && r.on.0 < stop).collect();
    let (mut busy, mut reach) = (0, start);
    let mut idle: BTreeMap<String, u64> = BTreeMap::new();
    let mut idle_all = 0;
    for r in &runs {
        let (a, b) = (r.on.0.clamp(start, stop), r.on.1.clamp(start, stop));
        if a > reach {
            idle_all += a - reach;
            if r.t1 > reach {
                for p in trace.chain(r.thread, r.t1.min(a), reach) {
                    let cause = if p.cause == OUTSIDE { format!("{} on {}", p.cause, label(p.thread)) } else { p.cause };
                    *idle.entry(cause).or_default() += p.to - p.from;
                }
            }
        }
        busy += b.saturating_sub(a.max(reach));
        reach = reach.max(b);
    }
    let _ = writeln!(
        text,
        "\nthe card, per frame: {:.2} ms running {:.1} submissions, {:.2} ms idle between them; of the idle time, by what the chain to the \
         next submission was",
        ms(busy) / frames,
        runs.len() as f64 / frames,
        ms(idle_all) / frames
    );
    let mut idle: Vec<(String, u64)> = idle.into_iter().collect();
    idle.sort_by_key(|i| std::cmp::Reverse(i.1));
    for (cause, sum) in idle.into_iter().take(30) {
        let _ = writeln!(text, "  {:7.2} ms  {cause}", ms(sum) / frames);
    }

    // Threads.
    let rate = (after.cycles.saturating_sub(before.cycles)) as f64 / ms(after.ticks.saturating_sub(before.ticks)).max(1e-9);
    let mut threads: Vec<(u32, f64, u64)> = after
        .all
        .iter()
        .map(|(&id, t)| {
            let ran = t.0.saturating_sub(before.all.get(&id).map_or(0, |b| b.0)) as f64 / rate.max(1e-9);
            let waits = trace.waits.get(&id).map_or(&[][..], |w| w);
            let waited = waits.iter().map(|w| w.t1.min(stop).saturating_sub(w.t0.max(start))).sum();
            (id, ran, waited)
        })
        .collect();
    threads.sort_by(|a, b| b.1.total_cmp(&a.1));
    let _ = writeln!(text, "\nthreads, per frame: running, waiting in what is wrapped, outermost spans of ours");
    for (id, ran, waited) in threads.into_iter().filter(|t| t.1 / frames >= 0.2).take(60) {
        let mut sums: BTreeMap<&str, u64> = BTreeMap::new();
        let mut reach = 0;
        for &i in trace.spans.get(&id).map_or(&[][..], |s| s) {
            let e = &trace.events[i];
            if e.t1 > reach {
                *sums.entry(e.name).or_default() += e.t1.min(stop).saturating_sub(e.t0.max(reach).max(start));
                reach = e.t1;
            }
        }
        let mut sums: Vec<(&str, u64)> = sums.into_iter().collect();
        sums.sort_by_key(|s| std::cmp::Reverse(s.1));
        let spans: Vec<String> = sums.iter().take(5).map(|(name, sum)| format!("{name} {:.1}", ms(*sum) / frames)).collect();
        let _ = writeln!(text, "  {:6.1} ran {:6.1} waited  {:36} {}", ran / frames, ms(waited) / frames, label(id), spans.join(", "));
    }

    // Spans, all threads, each by name with what lies in it.
    let mut sums: BTreeMap<&str, (u64, u64, u64)> = BTreeMap::new();
    for e in trace.events.iter().filter(|e| matches!(e.kind, Kind::Span | Kind::Kernel | Kind::Sent) && e.t1 > start && e.t0 < stop) {
        let s = sums.entry(e.name).or_default();
        let took = e.t1.min(stop) - e.t0.max(start);
        *s = (s.0 + took, s.1 + 1, s.2.max(took));
    }
    let mut sums: Vec<_> = sums.into_iter().collect();
    sums.sort_by_key(|s| std::cmp::Reverse(s.1.0));
    let _ = writeln!(text, "\nspans and kernel calls, all threads, per frame (a span counts what lies in it)");
    for (name, (sum, n, most)) in sums.into_iter().take(80) {
        let _ = writeln!(text, "  {:8.2} ms in {:8.1}, longest {:6.2}  {name}", ms(sum) / frames, n as f64 / frames, ms(most));
    }

    // Waits: who, where, for whom.
    let mut groups: HashMap<(u32, String, String), (u64, u64, u64)> = HashMap::new();
    for (&thread, waits) in &trace.waits {
        for w in waits.iter().filter(|w| w.t1 > start && w.t0 < stop && ms(w.t1 - w.t0) >= 0.05) {
            let e = &trace.events[w.event];
            let site = (e.stack as usize).checked_sub(1).and_then(|s| stacks.get(s)).map_or(String::new(), |s| names.site(s));
            let by = match (w.fence, self_waker(trace, thread, w)) {
                (COPY_QUEUE, _) => "the card's copy queue".to_string(),
                (0, Some((other, _))) => label(other),
                (0, None) => "nobody seen".into(),
                _ => "the card".into(),
            };
            let g = groups.entry((thread, format!("{} at {site}", e.name), by)).or_default();
            let took = w.t1.min(stop) - w.t0.max(start);
            *g = (g.0 + took, g.1 + 1, g.2.max(took));
        }
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.1.0));
    let _ = writeln!(text, "\nwaits of 50 us or more, per frame: who, what and where, who ended them");
    for ((thread, what, by), (sum, n, most)) in groups.into_iter().take(150) {
        let _ = writeln!(
            text,
            "  {:7.2} ms in {:7.1}, longest {:6.2}  {} | {what} | ended by {by}",
            ms(sum) / frames,
            n as f64 / frames,
            ms(most),
            label(thread)
        );
    }

    // Long list calls.
    let mut calls: HashMap<String, (u64, u64)> = HashMap::new();
    for e in trace
        .events
        .iter()
        .filter(|e| e.kind == Kind::Span && is_long_list_call(e.name) && e.t1 > start && e.t0 < stop)
    {
        let site = long_list_call_site(e, names, stacks);
        let key = format_long_list_call(e.name, &site, e.b);
        let c = calls.entry(key).or_default();
        *c = (c.0 + (e.t1 - e.t0), c.1 + 1);
    }
    let mut calls: Vec<_> = calls.into_iter().collect();
    calls.sort_by_key(|c| std::cmp::Reverse(c.1.0));
    let _ = writeln!(text, "\nlist calls of 50 us or more, per frame");
    for (site, (sum, n)) in calls.into_iter().take(25) {
        let _ = writeln!(text, "  {:7.2} ms in {:7.1}  {site}", ms(sum) / frames, n as f64 / frames);
    }
    text
}

/// Text summary for a one-shot stall capture (`LEONIDA_TIMELINE_STALL_MS`).
pub(super) fn summary_stall_with_freq(
    trace: &Trace,
    meta: &StallMeta,
    names: &mut Names,
    threads: &Threads,
    freq: u64,
) -> String {
    let mut text = String::new();
    let freq = freq.max(1);
    let to_ms = |ticks: u64| ms_at(ticks, freq);
    let start = meta.trigger.start.tick;
    let stop = meta.trigger.end.tick;
    let observed_ms = to_ms(meta.trigger.gap_ticks);

    let mut labels: HashMap<u32, String> = HashMap::new();
    for (&id, (_, name, begun)) in &threads.all {
        labels.entry(id).or_insert_with(|| match name.is_empty() {
            true => format!("{id} ({})", names.of(*begun + 1)),
            false => format!("{id} \"{name}\""),
        });
    }
    let label = |id: u32| match id {
        0 => "unattributed".to_string(),
        id => labels.get(&id).cloned().unwrap_or_else(|| id.to_string()),
    };

    let _ = writeln!(text, "stall capture (LEONIDA_TIMELINE_STALL_MS)");
    let _ = writeln!(
        text,
        "trigger interval: {:.2} ms (threshold {} ms, inclusive; present threads {} -> {})",
        observed_ms,
        meta.trigger.threshold_ms,
        label(meta.trigger.start.thread),
        label(meta.trigger.end.thread),
    );

    match meta.retained_range {
        Some((r0, r1)) => {
            let span_ms = to_ms(r1.saturating_sub(r0));
            let relation = if r0 <= start {
                format!("{:.2} ms before trigger start", to_ms(start - r0))
            } else {
                format!(
                    "{:.2} ms after trigger start (earlier events were evicted)",
                    to_ms(r0 - start)
                )
            };
            let _ = writeln!(
                text,
                "retained ring coverage: {:.2} ms across {} ring events (capacity {}); earliest retained event is {relation}",
                span_ms, meta.ring_events_retained, meta.capacity,
            );
        }
        None => {
            let _ = writeln!(
                text,
                "retained ring coverage: 0.00 ms across 0 ring events (capacity {})",
                meta.capacity,
            );
        }
    }
    if meta.start_boundary_preserved {
        let _ = writeln!(
            text,
            "trigger boundary markers: start present was evicted/dropped from the ring and preserved separately; both trigger presents are included"
        );
    } else {
        let _ = writeln!(
            text,
            "trigger boundary markers: both trigger presents are included (start present retained in ring)"
        );
    }
    let _ = write!(
        text,
        "dropped events: {} overwritten (ring capacity), {} dropped on contention",
        meta.overwritten, meta.dropped_contention,
    );
    if meta.trimmed_after_cutoff > 0 {
        let _ = write!(
            text,
            ", {} trimmed after trigger cutoff",
            meta.trimmed_after_cutoff
        );
    }
    let _ = writeln!(text);
    let _ = writeln!(text, "total events in trace: {}", trace.events.len());

    let lost_any = meta.overwritten > 0 || meta.dropped_contention > 0;
    if lost_any {
        let _ = writeln!(
            text,
            "completeness: partial (events were lost before freeze, and only waits that returned before the trigger cutoff are recorded)"
        );
    } else {
        let _ = writeln!(
            text,
            "completeness: ring lost no events before freeze; wait analysis remains partial because waits still in progress at trigger time have not returned"
        );
    }

    // Trigger interval chain.
    let chain = trace.chain_stall(meta.trigger.end.thread, stop, start);
    let _ = writeln!(
        text,
        "\ntrigger interval of {:.2} ms, present on {}: the chain it came out of, by cause",
        observed_ms,
        label(meta.trigger.end.thread),
    );
    for (cause, sum) in by_cause(&chain, &label).into_iter().take(40) {
        let _ = writeln!(text, "  {:7.2} ms  {cause}", to_ms(sum));
    }

    let _ = writeln!(text, "\ntrigger chain by thread");
    let mut by_thread: BTreeMap<u32, u64> = BTreeMap::new();
    for p in &chain {
        *by_thread.entry(p.thread).or_default() += p.to.saturating_sub(p.from);
    }
    let mut by_thread: Vec<(u32, u64)> = by_thread.into_iter().collect();
    by_thread.sort_by_key(|t| std::cmp::Reverse(t.1));
    for (thread, sum) in by_thread {
        let _ = writeln!(text, "  {:7.2} ms  {}", to_ms(sum), label(thread));
    }

    let _ = writeln!(
        text,
        "\ntrigger chain, oldest first (parts under 0.15 ms left out; ms since trigger start)"
    );
    for p in chain
        .iter()
        .rev()
        .filter(|p| to_ms(p.to.saturating_sub(p.from)) >= 0.15)
    {
        let _ = writeln!(
            text,
            "  {:8.2} +{:6.2}  {:32} {}",
            to_ms(p.from.saturating_sub(start)),
            to_ms(p.to.saturating_sub(p.from)),
            label(p.thread),
            p.cause,
        );
    }

    // Pre-stall present intervals retained in the ring, if any.
    let pre_frames: Vec<(u64, u32)> = trace
        .frames
        .iter()
        .copied()
        .filter(|&(t, _)| t <= start)
        .collect();
    if pre_frames.len() >= 2 {
        let _ = writeln!(text, "\nretained pre-stall present intervals");
        for pair in pre_frames
            .windows(2)
            .rev()
            .take(12)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            let _ = writeln!(
                text,
                "  {:7.2} ms  ending {:.2} ms before trigger start (thread {})",
                to_ms(pair[1].0.saturating_sub(pair[0].0)),
                to_ms(start.saturating_sub(pair[1].0)),
                label(pair[1].1),
            );
        }
    }

    // GPU execution timing is unavailable in stall mode; CPU-side submissions are reported separately.
    let _ = writeln!(
        text,
        "\nGPU execution timing: unavailable in stall mode (GPU command-queue timestamp queries are disabled; use timed mode without LEONIDA_TIMELINE_STALL_MS for measured GPU execution)"
    );

    let interval_runs: Vec<&Run> = trace
        .runs
        .iter()
        .filter(|r| r.t1 > start && r.t0 < stop)
        .collect();
    let total_cpu_send: u64 = interval_runs
        .iter()
        .map(|r| r.t1.min(stop).saturating_sub(r.t0.max(start)))
        .sum();
    let longest_cpu_send: u64 = interval_runs
        .iter()
        .map(|r| r.t1.saturating_sub(r.t0))
        .max()
        .unwrap_or(0);
    let _ = writeln!(
        text,
        "\nCPU-side submissions in trigger interval (elapsed CPU-side submission time and fence ID only; covers host submit work up to queue signal/fence setup, not measured GPU execution): {} submissions ({} retained total), {:.2} ms elapsed CPU submission time, longest {:.2} ms",
        interval_runs.len(),
        trace.runs.len(),
        to_ms(total_cpu_send),
        to_ms(longest_cpu_send),
    );
    if let (Some(first), Some(last)) = (interval_runs.first(), interval_runs.last()) {
        let _ = writeln!(
            text,
            "  fence IDs in trigger interval: {}..={}",
            first.fence, last.fence
        );
    }
    let mut shown_runs = interval_runs;
    shown_runs.sort_by_key(|r| r.t0);
    for r in shown_runs.into_iter().take(60) {
        let rel = if r.t0 >= start {
            format!("+{:7.2}", to_ms(r.t0 - start))
        } else {
            format!("-{:7.2}", to_ms(start - r.t0))
        };
        let _ = writeln!(
            text,
            "  {rel} ms  cpu-submit {:6.2} ms  fence {:<10}  {}",
            to_ms(r.t1.saturating_sub(r.t0)),
            r.fence,
            label(r.thread),
        );
    }

    // Paired thread-cycle snapshots are unavailable in stall mode.
    let _ = writeln!(
        text,
        "\nthread CPU cycles: unavailable in stall mode (no paired before/after thread-cycle snapshot; thread labels come from a single post-trigger enumeration)"
    );

    // Observed spans and kernel calls in trigger interval.
    let mut sums: BTreeMap<&str, (u64, u64, u64)> = BTreeMap::new();
    for e in trace.events.iter().filter(|e| {
        matches!(e.kind, Kind::Span | Kind::Kernel | Kind::Sent) && e.t1 > start && e.t0 < stop
    }) {
        let name = if e.kind == Kind::Sent {
            "CPU-side submission (elapsed)"
        } else {
            e.name
        };
        let s = sums.entry(name).or_default();
        let took = e.t1.min(stop).saturating_sub(e.t0.max(start));
        *s = (s.0 + took, s.1 + 1, s.2.max(took));
    }
    let mut sums: Vec<_> = sums.into_iter().collect();
    sums.sort_by_key(|s| std::cmp::Reverse(s.1.0));
    let _ = writeln!(
        text,
        "\nspans, kernel calls and CPU submissions in trigger interval (a span counts what lies in it)"
    );
    for (name, (sum, n, most)) in sums.into_iter().take(80) {
        let _ = writeln!(
            text,
            "  {:8.2} ms in {:6}, longest {:6.2}  {name}",
            to_ms(sum),
            n,
            to_ms(most),
        );
    }

    // Long list calls in trigger interval (thread, op, caller return site, and bound title pipeline).
    let mut list_calls: HashMap<(u32, String), (u64, u64, u64)> = HashMap::new();
    for e in trace
        .events
        .iter()
        .filter(|e| e.kind == Kind::Span && is_long_list_call(e.name) && e.t1 > start && e.t0 < stop)
    {
        let site = long_list_call_site(e, names, &[]);
        let desc = format_long_list_call(e.name, &site, e.b);
        let entry = list_calls.entry((e.thread, desc)).or_default();
        let took = e.t1.min(stop).saturating_sub(e.t0.max(start));
        *entry = (entry.0 + took, entry.1 + 1, entry.2.max(took));
    }
    if !list_calls.is_empty() {
        let mut list_calls: Vec<_> = list_calls.into_iter().collect();
        list_calls.sort_by_key(|c| std::cmp::Reverse(c.1.0));
        let _ = writeln!(
            text,
            "\nlist calls of 50 us or more in trigger interval: who, op, caller site, bound title pipeline"
        );
        for ((thread, desc), (sum, n, most)) in list_calls.into_iter().take(40) {
            let _ = writeln!(
                text,
                "  {:8.2} ms in {:5}, longest {:6.2}  {} | {desc}",
                to_ms(sum),
                n,
                to_ms(most),
                label(thread),
            );
        }
    }

    // Completed waits in trigger interval (partial analysis).
    let mut groups: HashMap<(u32, String, String), (u64, u64, u64)> = HashMap::new();
    for (&thread, waits) in &trace.waits {
        for w in waits
            .iter()
            .filter(|w| w.t1 > start && w.t0 < stop && to_ms(w.t1.saturating_sub(w.t0)) >= 0.05)
        {
            let e = &trace.events[w.event];
            let by = match (w.fence, self_waker(trace, thread, w)) {
                (COPY_QUEUE, _) => "copy queue fence (GPU execution time unmeasured)".to_string(),
                (0, Some((other, _))) => label(other),
                (0, None) => "nobody seen".into(),
                (fence, _) => format!("host fence {fence} (GPU execution time unmeasured)"),
            };
            let g = groups.entry((thread, e.name.to_string(), by)).or_default();
            let took = w.t1.min(stop).saturating_sub(w.t0.max(start));
            *g = (g.0 + took, g.1 + 1, g.2.max(took));
        }
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.1.0));
    let wait_note = if lost_any {
        "partial: events were lost and in-flight waits not yet returned are excluded; stack sites unavailable in stall mode"
    } else {
        "partial: only completed waits returned before the trigger cutoff are included; stack sites unavailable in stall mode"
    };
    let _ = writeln!(
        text,
        "\ncompleted waits of 50 us or more in trigger interval ({wait_note}): who, what, wake/fence linkage"
    );
    for ((thread, what, by), (sum, n, most)) in groups.into_iter().take(150) {
        let _ = writeln!(
            text,
            "  {:7.2} ms in {:5}, longest {:6.2}  {} | {what} | linked to {by}",
            to_ms(sum),
            n,
            to_ms(most),
            label(thread),
        );
    }

    let _ = writeln!(
        text,
        "\nstack sampling and call-site backtraces: unavailable in stall mode (use timed mode without LEONIDA_TIMELINE_STALL_MS)"
    );
    text
}

fn self_waker(trace: &Trace, thread: u32, w: &Wait) -> Option<(u32, u64)> {
    trace.waker(thread, w)
}

fn escaped(text: &str) -> String {
    text.chars()
        .flat_map(|c| match c {
            '"' => vec!['\\', '"'],
            '\\' => vec!['\\', '\\'],
            c if (c as u32) < 32 => vec![' '],
            c => vec![c],
        })
        .collect()
}

/// The Chrome trace (timed mode).
pub(super) fn chrome(
    trace: &Trace,
    names: &mut Names,
    stacks: &[[usize; DEPTH]],
    threads: &Threads,
    out: &mut impl std::io::Write,
) -> std::io::Result<()> {
    chrome_inner(trace, names, stacks, threads, None, frequency(), out)
}

/// The Chrome trace (stall mode, with explicit QPC frequency for testing).
pub(super) fn chrome_stall_with_freq(
    trace: &Trace,
    meta: &StallMeta,
    names: &mut Names,
    threads: &Threads,
    freq: u64,
    out: &mut impl std::io::Write,
) -> std::io::Result<()> {
    chrome_inner(trace, names, &[], threads, Some(meta), freq, out)
}

fn chrome_inner(
    trace: &Trace,
    names: &mut Names,
    stacks: &[[usize; DEPTH]],
    threads: &Threads,
    stall: Option<&StallMeta>,
    freq: u64,
    out: &mut impl std::io::Write,
) -> std::io::Result<()> {
    let freq = freq.max(1);
    let start = trace.events.first().map_or(0, |e| e.t0);
    let us = |t: u64| t.saturating_sub(start) as f64 * 1e6 / freq as f64;
    let track0 = if stall.is_some() {
        "stall interval"
    } else {
        "the card"
    };
    write!(
        out,
        "{{\"traceEvents\":[\n{{\"ph\":\"M\",\"pid\":1,\"tid\":0,\"name\":\"thread_name\",\"args\":{{\"name\":\"{track0}\"}}}}"
    )?;
    for (id, (_, name, begun)) in &threads.all {
        let name = if name.is_empty() { names.of(*begun + 1) } else { name.clone() };
        write!(
            out,
            ",\n{{\"ph\":\"M\",\"pid\":1,\"tid\":{id},\"name\":\"thread_name\",\"args\":{{\"name\":\"{}\"}}}}",
            escaped(&name)
        )?;
    }
    if let Some(meta) = stall {
        let ts = us(meta.trigger.start.tick);
        let dur = (us(meta.trigger.end.tick) - ts).max(0.0);
        let observed_ms = ms_at(meta.trigger.gap_ticks, freq);
        let retained_coverage_ms = meta
            .retained_range
            .map_or(0.0, |(r0, r1)| ms_at(r1.saturating_sub(r0), freq));
        write!(
            out,
            ",\n{{\"ph\":\"X\",\"pid\":1,\"tid\":0,\"ts\":{ts:.1},\"dur\":{dur:.1},\"cat\":\"stall\",\"cname\":\"terrible\",\
             \"name\":\"stall interval\",\"args\":{{\"threshold_ms\":{},\"observed_ms\":{observed_ms:.3},\
             \"start_thread\":{},\"end_thread\":{},\"retained_coverage_ms\":{retained_coverage_ms:.3},\
             \"retained_ring_events\":{},\"ring_capacity\":{},\"overwritten_events\":{},\
             \"dropped_contention_events\":{},\"trimmed_after_cutoff_events\":{},\
             \"start_boundary_preserved\":{},\"gpu_execution_timing\":\"unavailable\"}}}}",
            meta.trigger.threshold_ms,
            meta.trigger.start.thread,
            meta.trigger.end.thread,
            meta.ring_events_retained,
            meta.capacity,
            meta.overwritten,
            meta.dropped_contention,
            meta.trimmed_after_cutoff,
            meta.start_boundary_preserved,
        )?;
    }
    for e in &trace.events {
        let (ts, dur) = (us(e.t0), (us(e.t1) - us(e.t0)).max(0.0));
        let (pid, tid, cpu) = (1, e.thread, e.cpu);
        match e.kind {
            Kind::Wake if stall.is_some() => write!(
                out,
                ",\n{{\"ph\":\"i\",\"s\":\"t\",\"pid\":{pid},\"tid\":{tid},\"ts\":{ts:.1},\"cat\":\"wake\",\"name\":\"{}\",\
                 \"args\":{{\"object\":\"{:#x}\",\"thread\":{tid},\"cpu\":{cpu}}}}}",
                escaped(e.name),
                e.a
            )?,
            Kind::Wake => {}
            Kind::Told => write!(
                out,
                ",\n{{\"ph\":\"i\",\"s\":\"t\",\"pid\":{pid},\"tid\":{tid},\"ts\":{ts:.1},\"cat\":\"told\",\"name\":\"{}\",\"args\":{{\"at\":\"{:#x}\",\"value\":\"{:#x}\"}}}}",
                escaped(e.name),
                e.a,
                e.b
            )?,
            Kind::Sample => {
                let stack = (e.stack as usize).checked_sub(1).and_then(|s| stacks.get(s)).map_or(&[][..], |s| &s[..]);
                let stack: Vec<String> = stack.iter().take_while(|a| **a != 0).map(|a| format!("{a:#x}")).collect();
                write!(
                    out,
                    ",\n{{\"ph\":\"i\",\"s\":\"t\",\"pid\":{pid},\"tid\":{tid},\"ts\":{ts:.1},\"cat\":\"sample\",\"name\":\"{}\",\"args\":{{\"at\":\"{:#x}\",\"stack\":\"{}\"}}}}",
                    escaped(&names.of(e.a as usize)),
                    e.a,
                    stack.join(" ")
                )?;
            }
            Kind::Frame => write!(out, ",\n{{\"ph\":\"i\",\"s\":\"g\",\"pid\":{pid},\"tid\":{tid},\"ts\":{ts:.1},\"name\":\"a frame ends\"}}")?,
            Kind::Wait => {
                let site = (e.stack as usize).checked_sub(1).and_then(|s| stacks.get(s)).map_or(String::new(), |s| names.site(s));
                if stall.is_some() && e.b != 0 {
                    write!(
                        out,
                        ",\n{{\"ph\":\"X\",\"pid\":{pid},\"tid\":{tid},\"ts\":{ts:.1},\"dur\":{dur:.1},\"cat\":\"wait\",\"cname\":\"grey\",\
                         \"name\":\"wait\",\"args\":{{\"what\":\"{}\",\"object\":\"{:#x}\",\"fence\":\"{}\",\"gpu_timing\":\"unmeasured\",\"at\":\"{}\"}}}}",
                        escaped(e.name),
                        e.a,
                        e.b,
                        escaped(&site)
                    )?;
                } else {
                    write!(
                        out,
                        ",\n{{\"ph\":\"X\",\"pid\":{pid},\"tid\":{tid},\"ts\":{ts:.1},\"dur\":{dur:.1},\"cat\":\"wait\",\"cname\":\"grey\",\
                         \"name\":\"wait\",\"args\":{{\"what\":\"{}\",\"object\":\"{:#x}\",\"fence\":\"{}\",\"at\":\"{}\"}}}}",
                        escaped(e.name),
                        e.a,
                        e.b,
                        escaped(&site)
                    )?;
                }
            }
            Kind::Sent if stall.is_some() => write!(
                out,
                ",\n{{\"ph\":\"X\",\"pid\":{pid},\"tid\":{tid},\"ts\":{ts:.1},\"dur\":{dur:.1},\"cat\":\"Sent\",\"name\":\"CPU-side submission\",\
                 \"args\":{{\"a\":{},\"b\":{},\"fence\":{},\"timing\":\"cpu_submission_elapsed\",\"cpu\":{cpu}}}}}",
                e.a, e.b, e.a
            )?,
            Kind::Span if is_long_list_call(e.name) => {
                let at = long_list_call_site(e, names, stacks);
                let pipeline = if e.b != 0 {
                    format!("{:#x}", e.b)
                } else {
                    String::new()
                };
                write!(
                    out,
                    ",\n{{\"ph\":\"X\",\"pid\":{pid},\"tid\":{tid},\"ts\":{ts:.1},\"dur\":{dur:.1},\"cat\":\"Span\",\"name\":\"{}\",\
                     \"args\":{{\"op\":\"{}\",\"at\":\"{}\",\"site\":\"{:#x}\",\"pipeline\":\"{}\",\"a\":{},\"b\":{},\"cpu\":{cpu}}}}}",
                    escaped(e.name),
                    escaped(list_call_op(e.name)),
                    escaped(&at),
                    e.a,
                    pipeline,
                    e.a,
                    e.b
                )?
            }
            _ => write!(
                out,
                ",\n{{\"ph\":\"X\",\"pid\":{pid},\"tid\":{tid},\"ts\":{ts:.1},\"dur\":{dur:.1},\"cat\":\"{:?}\",\"name\":\"{}\",\
                 \"args\":{{\"a\":{},\"b\":{},\"cpu\":{cpu}}}}}",
                e.kind,
                escaped(e.name),
                e.a,
                e.b
            )?,
        }
    }
    if stall.is_none() {
        for r in trace.runs.iter().filter(|r| r.on != (0, 0)) {
            write!(
                out,
                ",\n{{\"ph\":\"X\",\"pid\":1,\"tid\":0,\"ts\":{:.1},\"dur\":{:.1},\"name\":\"submission {}\",\"args\":{{\"sent by\":{}}}}}",
                us(r.on.0),
                (us(r.on.1) - us(r.on.0)).max(0.0),
                r.fence,
                r.thread
            )?;
        }
    }
    // Who woke whom.
    let mut id = 0u64;
    for (&thread, waits) in &trace.waits {
        for w in waits
            .iter()
            .filter(|w| ms_at(w.t1.saturating_sub(w.t0), freq) >= 0.1)
        {
            if let Some((other, at)) = trace.waker(thread, w) {
                id += 1;
                write!(
                    out,
                    ",\n{{\"ph\":\"s\",\"pid\":1,\"tid\":{other},\"ts\":{:.1},\"id\":{id},\"cat\":\"wake\",\"name\":\"woke\"}},\
                     \n{{\"ph\":\"f\",\"bp\":\"e\",\"pid\":1,\"tid\":{thread},\"ts\":{:.1},\"id\":{id},\"cat\":\"wake\",\"name\":\"woke\"}}",
                    us(at),
                    us(w.t1)
                )?;
            }
        }
    }
    writeln!(out, "\n]}}")
}

/// Writes both files (timed mode).
pub(super) fn write(
    file: &Path,
    data: Data,
    before: &Threads,
    after: &Threads,
    stamps: Vec<(u64, u64)>,
) {
    let mut names = Names::new();
    let (events, lost) = (data.events.len(), data.lost);
    let trace = Trace::new(data.events, &stamps);
    let mut text = summary(&trace, &mut names, &data.stacks, before, after);
    if lost > 0 {
        let _ = writeln!(text, "\n{lost} events were lost: the buffer was full");
    }
    let beside = summary_path(file);
    let written = std::fs::write(&beside, text).and_then(|()| {
        let mut out = std::io::BufWriter::new(std::fs::File::create(file)?);
        chrome(&trace, &mut names, &data.stacks, after, &mut out)?;
        std::io::Write::flush(&mut out)
    });
    match written {
        Ok(()) => tracing::info!(file = %file.display(), summary = %beside.display(), events, lost, "the timeline is written"),
        Err(e) => tracing::warn!(error = %e, file = %file.display(), "the timeline could not be written"),
    }
}

/// Writes the stall summary `.txt` and Chrome trace `.json` files without
/// overwriting existing destinations or filesystem aliases.
pub(super) fn write_stall_files(
    file: &Path,
    data: StallData,
    threads: &Threads,
    freq: u64,
) -> std::io::Result<(usize, PathBuf)> {
    let beside = summary_path(file);
    if std::fs::symlink_metadata(&beside).is_ok() || std::fs::symlink_metadata(file).is_ok() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "stall timeline destination already exists",
        ));
    }
    let mut txt_file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&beside)?;
    let json_file = match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(file)
    {
        Ok(f) => f,
        Err(error) => {
            drop(txt_file);
            let _ = std::fs::remove_file(&beside);
            return Err(error);
        }
    };

    let mut names = Names::new();
    let meta = data.meta;
    let events = data.events.len();
    let trace = Trace::new(data.events, &[]);
    let text = summary_stall_with_freq(&trace, &meta, &mut names, threads, freq);

    let result = std::io::Write::write_all(&mut txt_file, text.as_bytes())
        .and_then(|()| std::io::Write::flush(&mut txt_file))
        .and_then(|()| {
            let mut out = std::io::BufWriter::new(json_file);
            chrome_stall_with_freq(&trace, &meta, &mut names, threads, freq, &mut out)?;
            std::io::Write::flush(&mut out)
        });
    if let Err(error) = result {
        drop(txt_file);
        let _ = std::fs::remove_file(&beside);
        let _ = std::fs::remove_file(file);
        return Err(error);
    }
    Ok((events, beside))
}

/// Writes both files for a one-shot stall capture and logs the outcome once.
pub(super) fn write_stall(file: &Path, data: StallData, threads: &Threads) {
    let freq = frequency();
    let meta = data.meta;
    let observed_ms = ms_at(meta.trigger.gap_ticks, freq);
    match write_stall_files(file, data, threads, freq) {
        Ok((events, beside)) => tracing::info!(
            file = %file.display(),
            summary = %beside.display(),
            events,
            observed_ms,
            threshold_ms = meta.trigger.threshold_ms,
            overwritten = meta.overwritten,
            dropped_contention = meta.dropped_contention,
            "the stall timeline is written"
        ),
        Err(error) => tracing::warn!(
            %error,
            file = %file.display(),
            "the stall timeline could not be written"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(kind: Kind, name: &'static str, thread: u32, t: (u64, u64), a: u64, b: u64) -> Event {
        Event {
            t0: t.0,
            t1: t.1,
            a,
            b,
            name,
            thread,
            stack: 0,
            cpu: 0,
            kind,
        }
    }

    fn causes(parts: &[Part]) -> Vec<(u32, u64, u64, &str)> {
        parts.iter().map(|p| (p.thread, p.from, p.to, p.cause.as_str())).collect()
    }

    /// The present's thread waited for the title's, which waited for the
    /// relay, which waited for the card, whose submission a third thread
    /// sent: the chain goes back through all of them, end to end.
    #[test]
    fn a_chain_goes_back_through_who_woke_whom_and_the_card() {
        let events = vec![
            event(Kind::Frame, "present", 1, (1000, 1000), 0, 0),
            event(Kind::Frame, "present", 1, (2000, 2000), 0, 0),
            // Thread 1 presents after waiting for object 7.
            event(Kind::Span, "present", 1, (1900, 2000), 0, 0),
            event(Kind::Wait, "WaitForSingleObject", 1, (1100, 1850), 7, 0),
            event(Kind::Wake, "SetEvent", 2, (1840, 1840), 7, 0),
            // (An earlier wake of the same object, before the wait.)
            event(Kind::Wake, "SetEvent", 9, (1050, 1050), 7, 0),
            // Thread 2 landed flights after the card reached 12.
            event(Kind::Span, "landing", 2, (1700, 1845), 0, 0),
            event(Kind::Span, "merging", 2, (1750, 1800), 0, 0),
            event(Kind::Wait, "WaitForSingleObject", 2, (1200, 1690), 99, 12),
            // The card ran 11 and 12, both sent by thread 3; 11 found it idle.
            event(Kind::Sent, "ExecuteCommandLists", 3, (1290, 1300), 11, 1),
            event(Kind::Sent, "ExecuteCommandLists", 3, (1390, 1400), 12, 2),
            event(Kind::Span, "steps", 3, (1100, 1290), 0, 0),
        ];
        let trace = Trace::new(events, &[(1310, 1500), (1500, 1680)]);
        let chain = trace.chain(1, 2000, 1000);
        assert_eq!(
            causes(&chain),
            [
                (1, 1900, 2000, "present"),
                (1, 1850, 1900, OUTSIDE),
                (1, 1840, 1850, "woken, not running yet"),
                (2, 1800, 1840, "landing"),
                (2, 1750, 1800, "merging"),
                (2, 1700, 1750, "landing"),
                (2, 1690, 1700, OUTSIDE),
                (0, 1680, 1690, "the card was done, the wait not over yet"),
                (0, 1500, 1680, "the card running submissions"),
                (0, 1310, 1500, "the card running submissions"),
                (0, 1300, 1310, "sent, the card not started yet"),
                (3, 1290, 1300, "ExecuteCommandLists"),
                (3, 1100, 1290, "steps"),
                (3, 1000, 1100, OUTSIDE),
            ]
        );
        // End to end: no part of the frame is missing or counted twice.
        assert!(chain.windows(2).all(|p| p[0].from == p[1].to));
    }

    /// A wait nobody was seen to end (a timer) is a cause of its own, and
    /// the chain goes on with the thread before it.
    #[test]
    fn a_wait_without_a_waker_stays_with_its_thread() {
        let events = vec![
            event(Kind::Wait, "Sleep", 1, (120, 180), 0, 0),
            event(Kind::Wait, "WaitOnAddress", 1, (20, 60), 5, 0),
            event(Kind::Wake, "WakeByAddressSingle", 1, (50, 50), 5, 0),
        ];
        let trace = Trace::new(events, &[]);
        assert_eq!(
            causes(&trace.chain(1, 200, 0)),
            [
                (1, 180, 200, OUTSIDE),
                (1, 120, 180, "a wait nobody seen here ended (Sleep)"),
                (1, 60, 120, OUTSIDE),
                (1, 20, 60, "a wait nobody seen here ended (WaitOnAddress)"),
                (1, 0, 20, OUTSIDE),
            ]
        );
    }

    /// Real threads, real waits: what the wrappers record names who ended
    /// them, and the chain leads to the thread that worked.
    #[test]
    fn real_waits_are_recorded_with_who_ended_them() {
        use super::super::{hooks, record, span};
        use std::sync::{Arc, Condvar, Mutex};
        let _global = record::TEST_GLOBAL_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        hooks::wrap_own();
        record::make_room();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let lock = Arc::new(Mutex::new(()));
        record::begin();
        record::frame();
        let first = super::super::record::ticks();
        let worker = {
            let (gate, lock) = (gate.clone(), lock.clone());
            std::thread::spawn(move || {
                let held = lock.lock().unwrap();
                let working = span("the work of a test");
                std::thread::sleep(std::time::Duration::from_millis(5));
                let spun = std::time::Instant::now();
                while spun.elapsed().as_millis() < 30 {
                    std::hint::spin_loop();
                }
                working.end();
                drop(held);
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
                record::thread()
            })
        };
        {
            let mut open = gate.0.lock().unwrap();
            while !*open {
                open = gate.1.wait(open).unwrap();
            }
        }
        let last = super::super::record::ticks();
        let me = record::thread();
        let other = worker.join().unwrap();
        // A contended lock.
        let held = lock.lock().unwrap();
        let second = {
            let lock = lock.clone();
            std::thread::spawn(move || {
                drop(lock.lock().unwrap());
                record::thread()
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(20));
        drop(held);
        let second = second.join().unwrap();
        let data = record::end();
        assert_eq!(data.lost, 0);
        let trace = Trace::new(data.events, &[]);
        let chain = trace.chain(me, last, first);
        let work: u64 = chain.iter().filter(|p| p.thread == other && p.cause == "the work of a test").map(|p| p.to - p.from).sum();
        assert!(ms(work) >= 20.0, "{chain:?}");
        let contended = trace.waits[&second]
            .iter()
            .filter(|w| ms(w.t1 - w.t0) >= 10.0)
            .find_map(|w| trace.waker(second, w));
        assert_eq!(contended.map(|c| c.0), Some(me));
        let mut names = Names::new();
        let sites: Vec<String> = data.stacks.iter().map(|s| names.site(s)).collect();
        assert!(sites.iter().any(|s| s.contains("real_waits_are_recorded")), "{sites:?}");
        let mut json = Vec::new();
        chrome(&trace, &mut names, &data.stacks, &Threads::now(), &mut json).unwrap();
        assert!(json.starts_with(b"{\"traceEvents\""));
        let text = summary(&trace, &mut names, &data.stacks, &Threads::now(), &Threads::now());
        assert!(text.contains("frames in"));
    }

    #[derive(Debug, PartialEq)]
    enum JsonValue {
        Null,
        Bool(bool),
        Number(f64),
        String(String),
        Array(Vec<JsonValue>),
        Object(BTreeMap<String, JsonValue>),
    }

    impl JsonValue {
        fn as_obj(&self) -> &BTreeMap<String, JsonValue> {
            match self {
                JsonValue::Object(map) => map,
                other => panic!("expected JSON object, got {other:?}"),
            }
        }

        fn as_arr(&self) -> &[JsonValue] {
            match self {
                JsonValue::Array(items) => items,
                other => panic!("expected JSON array, got {other:?}"),
            }
        }

        fn as_str(&self) -> &str {
            match self {
                JsonValue::String(s) => s,
                other => panic!("expected JSON string, got {other:?}"),
            }
        }

        fn as_f64(&self) -> f64 {
            match self {
                JsonValue::Number(n) => *n,
                other => panic!("expected JSON number, got {other:?}"),
            }
        }

        fn as_bool(&self) -> bool {
            match self {
                JsonValue::Bool(b) => *b,
                other => panic!("expected JSON bool, got {other:?}"),
            }
        }
    }

    struct JsonParser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> JsonParser<'a> {
        fn new(src: &'a str) -> Self {
            JsonParser {
                bytes: src.as_bytes(),
                pos: 0,
            }
        }

        fn skip_ws(&mut self) {
            while let Some(&b) = self.bytes.get(self.pos) {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.bytes.get(self.pos).copied()
        }

        fn expect(&mut self, expected: u8) -> Result<(), String> {
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b) if b == expected => {
                    self.pos += 1;
                    Ok(())
                }
                other => Err(format!(
                    "expected {:?} at {}, got {other:?}",
                    expected as char, self.pos
                )),
            }
        }

        fn parse_value(&mut self) -> Result<JsonValue, String> {
            match self.peek() {
                Some(b'{') => self.parse_object(),
                Some(b'[') => self.parse_array(),
                Some(b'"') => self.parse_string().map(JsonValue::String),
                Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
                Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
                Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
                Some(b'-' | b'0'..=b'9') => self.parse_number(),
                other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
            }
        }

        fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
            self.skip_ws();
            if self.bytes[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                Ok(val)
            } else {
                Err(format!("invalid literal at {}", self.pos))
            }
        }

        fn parse_string(&mut self) -> Result<String, String> {
            self.expect(b'"')?;
            let mut out = String::new();
            while let Some(&b) = self.bytes.get(self.pos) {
                self.pos += 1;
                if b == b'"' {
                    return Ok(out);
                }
                if b == b'\\' {
                    let esc = *self.bytes.get(self.pos).ok_or("unterminated escape")?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        other => {
                            return Err(format!(
                                "unsupported escape \\{} at {}",
                                other as char, self.pos
                            ));
                        }
                    }
                } else if b < 0x20 {
                    return Err(format!("unescaped control char {b:#x} at {}", self.pos));
                } else {
                    let start = self.pos - 1;
                    let rest =
                        std::str::from_utf8(&self.bytes[start..]).map_err(|e| e.to_string())?;
                    let ch = rest.chars().next().ok_or("unexpected EOF in string")?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
            Err("unterminated string".into())
        }

        fn parse_number(&mut self) -> Result<JsonValue, String> {
            self.skip_ws();
            let start = self.pos;
            if self.bytes.get(self.pos) == Some(&b'-') {
                self.pos += 1;
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.bytes.get(self.pos) == Some(&b'.') {
                self.pos += 1;
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            let slice =
                std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
            let n = slice
                .parse::<f64>()
                .map_err(|e| format!("invalid number {slice:?}: {e}"))?;
            if !n.is_finite() {
                return Err(format!("non-finite number {slice:?}"));
            }
            Ok(JsonValue::Number(n))
        }

        fn parse_array(&mut self) -> Result<JsonValue, String> {
            self.expect(b'[')?;
            let mut items = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsonValue::Array(items));
            }
            loop {
                items.push(self.parse_value()?);
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(JsonValue::Array(items));
                    }
                    other => {
                        return Err(format!(
                            "expected ',' or ']' at {}, got {other:?}",
                            self.pos
                        ));
                    }
                }
            }
        }

        fn parse_object(&mut self) -> Result<JsonValue, String> {
            self.expect(b'{')?;
            let mut map = BTreeMap::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(JsonValue::Object(map));
            }
            loop {
                let key = self.parse_string()?;
                self.expect(b':')?;
                let val = self.parse_value()?;
                map.insert(key, val);
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(JsonValue::Object(map));
                    }
                    other => {
                        return Err(format!(
                            "expected ',' or '}}' at {}, got {other:?}",
                            self.pos
                        ));
                    }
                }
            }
        }
    }

    fn parse_json(src: &str) -> Result<JsonValue, String> {
        let mut parser = JsonParser::new(src);
        let value = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(format!("trailing bytes at {}", parser.pos));
        }
        Ok(value)
    }

    #[test]
    fn stall_report_outputs_valid_chrome_json_and_keeps_cpu_submissions_distinct_from_gpu_execution()
     {
        use super::super::record::{PresentMark, StallTrigger};

        // Use 1,000,000 Hz so 1 tick == 1 us (1,000 ticks == 1 ms).
        let freq = 1_000_000u64;
        let trigger_start = PresentMark {
            tick: 100_000,
            thread: 10,
            cpu: 0,
        };
        let trigger_end = PresentMark {
            tick: 400_000,
            thread: 10,
            cpu: 0,
        }; // 300 ms stall

        // Deliberately unsorted events to confirm sorting in Trace::new and Chrome JSON output.
        let events = vec![
            event(Kind::Frame, "present", 10, (400_000, 400_000), 0, 0),
            event(
                Kind::Span,
                "the title's Present",
                10,
                (395_000, 400_000),
                0,
                0,
            ),
            // Unmatched wake just before recovery (no corresponding completed Wait in the ring).
            event(
                Kind::Wake,
                "SetEvent",
                40,
                (398_000, 398_000),
                0xdead_beef,
                0,
            ),
            // Wait linked to fence 42 on thread 10 (CPU Sent exists, NO GPU execution timestamps).
            event(
                Kind::Wait,
                "WaitForSingleObject",
                10,
                (240_000, 390_000),
                0x2000,
                42,
            ),
            // Historical wait linked to fence 99 on thread 20 whose Sent submission was evicted from the ring.
            event(
                Kind::Wait,
                "WaitForSingleObject",
                20,
                (110_000, 140_000),
                0x3000,
                99,
            ),
            // Elapsed CPU-side submission window for fence 42 on thread 30 (not measured GPU execution).
            event(
                Kind::Sent,
                "ExecuteCommandLists",
                30,
                (230_000, 232_500),
                42,
                0,
            ),
            // Normal CPU wait on thread 10 woken by thread 20.
            event(
                Kind::Wait,
                "WaitOnAddress",
                10,
                (150_000, 225_000),
                0x1000,
                0,
            ),
            event(
                Kind::Wake,
                "WakeByAddressSingle",
                20,
                (224_000, 224_000),
                0x1000,
                0,
            ),
            event(
                Kind::Span,
                "streaming: a request",
                20,
                (160_000, 224_000),
                0,
                0,
            ),
            // Earlier retained pre-stall frame and trigger start boundary.
            event(Kind::Frame, "present", 10, (100_000, 100_000), 0, 0),
            event(Kind::Frame, "present", 10, (80_000, 80_000), 0, 0),
        ];

        let meta = StallMeta {
            trigger: StallTrigger {
                start: trigger_start,
                end: trigger_end,
                threshold_ms: 250,
                threshold_ticks: 250_000,
                gap_ticks: 300_000,
            },
            capacity: 64,
            ring_events_retained: 9,
            retained_range: Some((80_000, 400_000)),
            start_boundary_preserved: false,
            overwritten: 12,
            dropped_contention: 3,
            trimmed_after_cutoff: 1,
        };

        let mut threads = Threads::default();
        threads.all.insert(10, (0, "title-present".into(), 0));
        threads.all.insert(20, (0, "worker-stream".into(), 0));
        threads.all.insert(30, (0, "submit-thread".into(), 0));

        let trace = Trace::new(events, &[]);
        let mut names = Names {
            known: HashMap::new(),
            symbols: None,
        };

        // 1. Verify chain does NOT truncate at the evicted fence-99 wait and never claims GPU execution.
        let chain = trace.chain_stall(10, trigger_end.tick, trigger_start.tick);
        assert!(
            chain.windows(2).all(|p| p[0].from == p[1].to),
            "chain should stay contiguous: {chain:?}"
        );
        assert!(
            chain.iter().any(|p| p.thread == 20
                && p.from == 110_000
                && p.to == 140_000
                && p.cause.contains("GPU execution unmeasured")),
            "evicted fence-99 wait must stay in chain without claiming GPU execution: {chain:?}"
        );
        assert!(
            chain.iter().any(|p| p.thread == 10
                && p.from == 240_000
                && p.to == 390_000
                && p.cause.contains("GPU execution unmeasured")),
            "fence-42 wait must stay in chain without claiming GPU execution: {chain:?}"
        );
        // Also verify timed-mode chain does not truncate when a fence's Sent run is missing.
        let timed_chain = trace.chain(10, trigger_end.tick, trigger_start.tick);
        assert!(
            timed_chain.iter().any(|p| p.thread == 20
                && p.from == 110_000
                && p.to == 140_000
                && p.cause == "the card (no times of it)"),
            "missing Sent run should not truncate chain: {timed_chain:?}"
        );
        assert!(
            !chain
                .iter()
                .any(|p| p.cause.contains("the card running")
                    || p.cause.contains("the card was done")),
            "stall chain must never fabricate measured GPU execution: {chain:?}"
        );

        // 2. Verify text summary metadata, gating, partial wait notice, and CPU vs GPU distinction.
        let text = summary_stall_with_freq(&trace, &meta, &mut names, &threads, freq);
        assert!(
            text.contains("trigger interval: 300.00 ms (threshold 250 ms, inclusive"),
            "{text}"
        );
        assert!(
            text.contains("retained ring coverage: 320.00 ms across 9 ring events (capacity 64)"),
            "{text}"
        );
        assert!(text.contains("12 overwritten (ring capacity), 3 dropped on contention, 1 trimmed after trigger cutoff"), "{text}");
        assert!(text.contains("completeness: partial"), "{text}");
        assert!(
            text.contains("GPU execution timing: unavailable in stall mode"),
            "{text}"
        );
        assert!(
            text.contains("CPU-side submissions in trigger interval (elapsed CPU-side submission time and fence ID only"),
            "{text}"
        );
        assert!(text.contains("CPU-side submission (elapsed)"), "{text}");
        assert!(
            !text.contains("ExecuteCommandLists CPU call duration"),
            "{text}"
        );
        assert!(text.contains("fence 42"), "{text}");
        assert!(
            text.contains("thread CPU cycles: unavailable in stall mode"),
            "{text}"
        );
        assert!(
            text.contains("stack sampling and call-site backtraces: unavailable in stall mode"),
            "{text}"
        );
        assert!(
            text.contains("host fence 42 (GPU execution time unmeasured)"),
            "{text}"
        );
        assert!(
            text.contains("host fence 99 (GPU execution time unmeasured)"),
            "{text}"
        );
        assert!(!text.contains("ended by the card"), "{text}");

        // 3. Verify parseable Chrome JSON, ordering, boundaries, stall marker, wait/submission entries and wake flows.
        let mut json_bytes = Vec::new();
        chrome_stall_with_freq(&trace, &meta, &mut names, &threads, freq, &mut json_bytes).unwrap();
        let json_text = String::from_utf8(json_bytes).unwrap();
        let parsed = parse_json(&json_text).expect("stall Chrome trace must be valid JSON");
        let trace_events = parsed.as_obj()["traceEvents"].as_arr();

        // Check stall interval marker on tid 0.
        let stall_marker = trace_events
            .iter()
            .find(|e| {
                e.as_obj()
                    .get("name")
                    .is_some_and(|n| n.as_str() == "stall interval")
            })
            .expect("missing stall interval marker")
            .as_obj();
        assert_eq!(stall_marker["ph"].as_str(), "X");
        assert_eq!(stall_marker["tid"].as_f64(), 0.0);
        // Earliest event is at 80,000 us -> trigger start at 100,000 us is ts=20,000.0 us, dur=300,000.0 us.
        assert!((stall_marker["ts"].as_f64() - 20_000.0).abs() < 0.2);
        assert!((stall_marker["dur"].as_f64() - 300_000.0).abs() < 0.2);
        let stall_args = stall_marker["args"].as_obj();
        assert_eq!(stall_args["threshold_ms"].as_f64(), 250.0);
        assert!((stall_args["observed_ms"].as_f64() - 300.0).abs() < 0.01);
        assert!((stall_args["retained_coverage_ms"].as_f64() - 320.0).abs() < 0.01);
        assert_eq!(stall_args["overwritten_events"].as_f64(), 12.0);
        assert_eq!(stall_args["dropped_contention_events"].as_f64(), 3.0);
        assert_eq!(stall_args["trimmed_after_cutoff_events"].as_f64(), 1.0);
        assert!(!stall_args["start_boundary_preserved"].as_bool());
        assert_eq!(stall_args["gpu_execution_timing"].as_str(), "unavailable");

        // Check non-metadata, non-stall-marker, non-wake-flow events are ordered by `ts`.
        let timed_ts: Vec<f64> = trace_events
            .iter()
            .filter(|e| {
                let obj = e.as_obj();
                let ph = obj["ph"].as_str();
                let cat = obj.get("cat").map(|v| v.as_str()).unwrap_or("");
                ph != "M" && ph != "s" && ph != "f" && cat != "stall"
            })
            .map(|e| e.as_obj()["ts"].as_f64())
            .collect();
        assert!(
            timed_ts.windows(2).all(|w| w[0] <= w[1]),
            "events not sorted by ts: {timed_ts:?}"
        );

        // Check both trigger present boundaries appear as `"a frame ends"` global markers.
        let frame_ts: Vec<f64> = trace_events
            .iter()
            .filter(|e| {
                e.as_obj()
                    .get("name")
                    .is_some_and(|n| n.as_str() == "a frame ends")
            })
            .map(|e| e.as_obj()["ts"].as_f64())
            .collect();
        assert!(
            frame_ts.iter().any(|&t| (t - 20_000.0).abs() < 0.2),
            "{frame_ts:?}"
        );
        assert!(
            frame_ts.iter().any(|&t| (t - 320_000.0).abs() < 0.2),
            "{frame_ts:?}"
        );

        // Check CPU-side submission entry and absence of fabricated GPU execution spans on tid 0.
        let sent_entry = trace_events
            .iter()
            .find(|e| e.as_obj().get("cat").is_some_and(|c| c.as_str() == "Sent"))
            .expect("missing Sent submission entry")
            .as_obj();
        assert_eq!(sent_entry["tid"].as_f64(), 30.0);
        assert_eq!(sent_entry["name"].as_str(), "CPU-side submission");
        assert!((sent_entry["dur"].as_f64() - 2_500.0).abs() < 0.2);
        assert_eq!(sent_entry["args"].as_obj()["fence"].as_f64(), 42.0);
        assert_eq!(
            sent_entry["args"].as_obj()["timing"].as_str(),
            "cpu_submission_elapsed"
        );

        assert!(
            !trace_events.iter().any(|e| e
                .as_obj()
                .get("name")
                .is_some_and(|n| n.as_str().starts_with("submission "))),
            "stall Chrome trace must not emit measured GPU execution spans"
        );

        // Check fence-linked wait carries fence ID and explicit unmeasured GPU timing marker.
        let fence_wait = trace_events
            .iter()
            .find(|e| {
                let obj = e.as_obj();
                obj.get("cat").is_some_and(|c| c.as_str() == "wait")
                    && obj["args"]
                        .as_obj()
                        .get("fence")
                        .is_some_and(|f| f.as_str() == "42")
            })
            .expect("missing fence-linked wait entry")
            .as_obj();
        assert_eq!(
            fence_wait["args"].as_obj()["gpu_timing"].as_str(),
            "unmeasured"
        );

        // Check unmatched raw wake event is exported with object and thread IDs.
        let unmatched_wake = trace_events
            .iter()
            .find(|e| {
                let obj = e.as_obj();
                obj["ph"].as_str() == "i"
                    && obj.get("cat").is_some_and(|c| c.as_str() == "wake")
                    && obj["args"]
                        .as_obj()
                        .get("object")
                        .is_some_and(|o| o.as_str() == "0xdeadbeef")
            })
            .expect("missing unmatched raw wake event")
            .as_obj();
        assert_eq!(unmatched_wake["s"].as_str(), "t");
        assert_eq!(unmatched_wake["name"].as_str(), "SetEvent");
        assert_eq!(unmatched_wake["tid"].as_f64(), 40.0);
        assert!((unmatched_wake["ts"].as_f64() - 318_000.0).abs() < 0.2);
        assert_eq!(unmatched_wake["args"].as_obj()["thread"].as_f64(), 40.0);

        // Check matched wake is exported both as a raw wake instant and as a wake flow pair.
        let matched_raw_wake = trace_events
            .iter()
            .find(|e| {
                let obj = e.as_obj();
                obj["ph"].as_str() == "i"
                    && obj.get("cat").is_some_and(|c| c.as_str() == "wake")
                    && obj["args"]
                        .as_obj()
                        .get("object")
                        .is_some_and(|o| o.as_str() == "0x1000")
            })
            .expect("missing matched raw wake event")
            .as_obj();
        assert_eq!(matched_raw_wake["tid"].as_f64(), 20.0);
        assert_eq!(matched_raw_wake["args"].as_obj()["thread"].as_f64(), 20.0);

        let wake_start = trace_events
            .iter()
            .find(|e| e.as_obj()["ph"].as_str() == "s" && e.as_obj()["cat"].as_str() == "wake")
            .expect("missing wake flow start")
            .as_obj();
        let wake_end = trace_events
            .iter()
            .find(|e| e.as_obj()["ph"].as_str() == "f" && e.as_obj()["cat"].as_str() == "wake")
            .expect("missing wake flow end")
            .as_obj();
        assert_eq!(wake_start["tid"].as_f64(), 20.0);
        assert_eq!(wake_end["tid"].as_f64(), 10.0);
        assert_eq!(wake_start["id"].as_f64(), wake_end["id"].as_f64());

        // Timed mode Chrome export retains its existing behavior (no raw wake instants).
        let mut timed_json_bytes = Vec::new();
        chrome(&trace, &mut names, &[], &threads, &mut timed_json_bytes).unwrap();
        let timed_parsed = parse_json(&String::from_utf8(timed_json_bytes).unwrap()).unwrap();
        let timed_events = timed_parsed.as_obj()["traceEvents"].as_arr();
        assert!(
            !timed_events.iter().any(|e| {
                let obj = e.as_obj();
                obj["ph"].as_str() == "i" && obj.get("cat").is_some_and(|c| c.as_str() == "wake")
            }),
            "timed mode must preserve existing omission of raw wake instants"
        );
    }

    #[test]
    fn stall_writer_writes_unicode_path_and_handles_io_failure_cleanly() {
        use super::super::record::{PresentMark, StallTrigger};

        let dir = tempfile::tempdir().unwrap();
        let unicode_json = dir.path().join("stall trace 日本語 01.json");
        let expected_txt = summary_path(&unicode_json);
        assert_ne!(unicode_json, expected_txt);

        let start = PresentMark {
            tick: 10_000,
            thread: 1,
            cpu: 0,
        };
        let end = PresentMark {
            tick: 260_000,
            thread: 1,
            cpu: 0,
        };
        let make_data = || StallData {
            events: vec![
                event(Kind::Frame, "present", 1, (10_000, 10_000), 0, 0),
                event(Kind::Frame, "present", 1, (260_000, 260_000), 0, 0),
            ],
            meta: StallMeta {
                trigger: StallTrigger {
                    start,
                    end,
                    threshold_ms: 250,
                    threshold_ticks: 250_000,
                    gap_ticks: 250_000,
                },
                capacity: 16,
                ring_events_retained: 1,
                retained_range: Some((10_000, 10_000)),
                start_boundary_preserved: false,
                overwritten: 0,
                dropped_contention: 0,
                trimmed_after_cutoff: 0,
            },
        };

        let (count, summary_written) =
            write_stall_files(&unicode_json, make_data(), &Threads::default(), 1_000_000).unwrap();
        assert_eq!(count, 2);
        assert_eq!(summary_written, expected_txt);
        assert!(unicode_json.exists());
        assert!(expected_txt.exists());

        let json_src = std::fs::read_to_string(&unicode_json).unwrap();
        let parsed = parse_json(&json_src).expect("written Unicode JSON file must parse");
        assert!(!parsed.as_obj()["traceEvents"].as_arr().is_empty());
        let txt_src = std::fs::read_to_string(&expected_txt).unwrap();
        assert!(txt_src.contains("trigger interval: 250.00 ms"));

        // Nonexistent parent directory fails with an I/O error without panicking.
        let bad_path = dir.path().join("missing_parent_dir").join("stall.json");
        let err = write_stall_files(&bad_path, make_data(), &Threads::default(), 1_000_000);
        assert!(err.is_err());
        // `write_stall` logs once and returns cleanly so the present path is never disrupted.
        write_stall(&bad_path, make_data(), &Threads::default());
    }

    #[test]
    fn stall_writer_refuses_to_overwrite_existing_or_hard_linked_outputs() {
        use super::super::record::{PresentMark, StallTrigger};

        let dir = tempfile::tempdir().unwrap();
        let start = PresentMark {
            tick: 10_000,
            thread: 1,
            cpu: 0,
        };
        let end = PresentMark {
            tick: 260_000,
            thread: 1,
            cpu: 0,
        };
        let make_data = || StallData {
            events: vec![
                event(Kind::Frame, "present", 1, (10_000, 10_000), 0, 0),
                event(Kind::Frame, "present", 1, (260_000, 260_000), 0, 0),
            ],
            meta: StallMeta {
                trigger: StallTrigger {
                    start,
                    end,
                    threshold_ms: 250,
                    threshold_ticks: 250_000,
                    gap_ticks: 250_000,
                },
                capacity: 16,
                ring_events_retained: 1,
                retained_range: Some((10_000, 10_000)),
                start_boundary_preserved: false,
                overwritten: 0,
                dropped_contention: 0,
                trimmed_after_cutoff: 0,
            },
        };

        // 1. Pre-existing .json and .txt pair survives untouched.
        let pair_json = dir.path().join("existing-pair.json");
        let pair_txt = summary_path(&pair_json);
        std::fs::write(&pair_json, "existing-json-sentinel").unwrap();
        std::fs::write(&pair_txt, "existing-txt-sentinel").unwrap();
        let err =
            write_stall_files(&pair_json, make_data(), &Threads::default(), 1_000_000).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(
            std::fs::read_to_string(&pair_json).unwrap(),
            "existing-json-sentinel"
        );
        assert_eq!(
            std::fs::read_to_string(&pair_txt).unwrap(),
            "existing-txt-sentinel"
        );

        // 2. Pre-existing .json alone survives untouched and leaves no stray .txt file.
        let only_json = dir.path().join("only-json.json");
        let only_json_txt = summary_path(&only_json);
        std::fs::write(&only_json, "only-json-sentinel").unwrap();
        let err =
            write_stall_files(&only_json, make_data(), &Threads::default(), 1_000_000).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(
            std::fs::read_to_string(&only_json).unwrap(),
            "only-json-sentinel"
        );
        assert!(!only_json_txt.exists());

        // 3. Pre-existing .txt alone survives untouched and leaves no stray .json file.
        let only_txt_json = dir.path().join("only-txt.json");
        let only_txt = summary_path(&only_txt_json);
        std::fs::write(&only_txt, "only-txt-sentinel").unwrap();
        let err = write_stall_files(&only_txt_json, make_data(), &Threads::default(), 1_000_000)
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(
            std::fs::read_to_string(&only_txt).unwrap(),
            "only-txt-sentinel"
        );
        assert!(!only_txt_json.exists());

        // 4. Direct self-aliasing path (where JSON path and sibling .txt resolve to the same file)
        // is rejected atomically by `create_new` and leaves no partial file behind.
        let alias_txt = dir.path().join("same-target.txt");
        let err =
            write_stall_files(&alias_txt, make_data(), &Threads::default(), 1_000_000).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert!(!alias_txt.exists());

        // 5. Hard-linked trace.json and trace.txt (filesystem alias) survive untouched when
        // the host filesystem/environment permits hard links.
        let linked_json = dir.path().join("hardlinked.json");
        let linked_txt = summary_path(&linked_json);
        std::fs::write(&linked_json, "hardlink-sentinel").unwrap();
        match std::fs::hard_link(&linked_json, &linked_txt) {
            Ok(()) => {
                let err =
                    write_stall_files(&linked_json, make_data(), &Threads::default(), 1_000_000)
                        .unwrap_err();
                assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
                assert_eq!(
                    std::fs::read_to_string(&linked_json).unwrap(),
                    "hardlink-sentinel"
                );
                assert_eq!(
                    std::fs::read_to_string(&linked_txt).unwrap(),
                    "hardlink-sentinel"
                );
            }
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::Unsupported
                ) => {}
            Err(err) => panic!("unexpected hard_link failure: {err}"),
        }
    }

    #[test]
    fn long_list_call_attribution_formats_op_site_and_pipeline_in_stall_and_timed_reports() {
        use super::super::record::{PresentMark, StallTrigger};

        let freq = 1_000_000u64; // 1 tick == 1 us
        let trigger_start = PresentMark {
            tick: 100_000,
            thread: 10,
            cpu: 0,
        };
        let trigger_end = PresentMark {
            tick: 900_000,
            thread: 10,
            cpu: 0,
        }; // 800 ms freeze

        const CALLER_SITE: usize = 0x0001_4023_4560;
        const OUTER_SITE: usize = 0x0001_4023_9900;
        const TITLE_PIPELINE: u64 = 0x0000_024a_3b01_7c00;

        let events = vec![
            event(Kind::Frame, "present", 10, (100_000, 100_000), 0, 0),
            event(Kind::Frame, "present", 10, (900_000, 900_000), 0, 0),
            // Present thread 10 waits on leonida-list-3 (thread 33) via WaitOnAddress.
            event(
                Kind::Wait,
                "WaitOnAddress",
                10,
                (110_000, 892_000),
                0x5000,
                0,
            ),
            event(
                Kind::Wake,
                "WakeByAddressAll",
                33,
                (891_000, 891_000),
                0x5000,
                0,
            ),
            // leonida-list-3 spends 785 ms inside DrawIndexedInstanced with caller site and bound title pipeline.
            event(
                Kind::Span,
                "a long list call: DrawIndexedInstanced",
                33,
                (106_000, 891_000),
                CALLER_SITE as u64,
                TITLE_PIPELINE,
            ),
            // Generic fallback span with both caller site and bound title pipeline keeps `"a long list call"`.
            event(
                Kind::Span,
                "a long list call",
                33,
                (892_500, 893_000),
                CALLER_SITE as u64,
                TITLE_PIPELINE,
            ),
        ];

        let meta = StallMeta {
            trigger: StallTrigger {
                start: trigger_start,
                end: trigger_end,
                threshold_ms: 250,
                threshold_ticks: 250_000,
                gap_ticks: 800_000,
            },
            capacity: 64,
            ring_events_retained: 6,
            retained_range: Some((100_000, 900_000)),
            start_boundary_preserved: false,
            overwritten: 0,
            dropped_contention: 0,
            trimmed_after_cutoff: 0,
        };

        let mut threads = Threads::default();
        threads.all.insert(10, (0, "title-present".into(), 0));
        threads.all.insert(33, (0, "leonida-list-3".into(), 0));

        let mut names = Names {
            known: HashMap::new(),
            symbols: None,
        };
        names
            .known
            .insert(CALLER_SITE, "leonida_gpu::list::thin::translate".into());
        names
            .known
            .insert(OUTER_SITE, "leonida_hle::draw::submit".into());

        let trace = Trace::new(events, &[]);

        // 1. `Trace::doing` / `chain_stall` attributes the stall directly to the specific list Op.
        let chain = trace.chain_stall(10, trigger_end.tick, trigger_start.tick);
        assert!(
            chain.iter().any(|p| p.thread == 33
                && p.from == 106_000
                && p.to == 891_000
                && p.cause == "a long list call: DrawIndexedInstanced"),
            "expected specific list Op in stall chain: {chain:?}"
        );

        // 2. `summary_stall_with_freq` formats the Op, resolved caller site, and bound title
        // pipeline pointer (matching `?this` in `"first bind"` log lines).
        let stall_txt = summary_stall_with_freq(&trace, &meta, &mut names, &threads, freq);
        assert!(
            stall_txt.contains("a long list call: DrawIndexedInstanced"),
            "{stall_txt}"
        );
        assert!(
            stall_txt.contains(
                "list calls of 50 us or more in trigger interval: who, op, caller site, bound title pipeline"
            ),
            "{stall_txt}"
        );
        assert!(
            stall_txt.contains(
                "33 \"leonida-list-3\" | DrawIndexedInstanced | at list::thin::translate | pipeline 0x24a3b017c00"
            ),
            "{stall_txt}"
        );
        assert!(
            stall_txt.contains(
                "33 \"leonida-list-3\" | a long list call | at list::thin::translate | pipeline 0x24a3b017c00"
            ),
            "{stall_txt}"
        );

        // 3. Timed `summary` also formats named long list calls with fallback to `Event.a` + `Event.b`.
        let timed_txt = summary(&trace, &mut names, &[], &threads, &threads);
        assert!(
            timed_txt.contains(
                "DrawIndexedInstanced | at list::thin::translate | pipeline 0x24a3b017c00"
            ),
            "{timed_txt}"
        );

        // 4. `chrome_stall_with_freq` emits valid JSON carrying `op`, `at`, `site`, and `pipeline` in `args`.
        let mut json_bytes = Vec::new();
        chrome_stall_with_freq(&trace, &meta, &mut names, &threads, freq, &mut json_bytes).unwrap();
        let parsed = parse_json(&String::from_utf8(json_bytes).unwrap())
            .expect("stall Chrome JSON with long list call must parse");
        let list_entry = parsed.as_obj()["traceEvents"]
            .as_arr()
            .iter()
            .find(|e| {
                e.as_obj()
                    .get("name")
                    .is_some_and(|n| n.as_str() == "a long list call: DrawIndexedInstanced")
            })
            .expect("missing long list call Chrome trace event")
            .as_obj();
        let args = list_entry["args"].as_obj();
        assert_eq!(args["op"].as_str(), "DrawIndexedInstanced");
        assert_eq!(args["at"].as_str(), "list::thin::translate");
        assert_eq!(args["site"].as_str(), "0x140234560");
        assert_eq!(args["pipeline"].as_str(), "0x24a3b017c00");
        assert_eq!(args["a"].as_f64(), CALLER_SITE as f64);

        // 5. Timed `chrome` prefers `Event.stack` (`names.site`) over `Event.a` when present.
        let mut timed_span = event(
            Kind::Span,
            "a long list call: DrawIndexedInstanced",
            33,
            (106_000, 891_000),
            CALLER_SITE as u64,
            TITLE_PIPELINE,
        );
        timed_span.stack = 1;
        let mut stack_row = [0usize; DEPTH];
        stack_row[0] = CALLER_SITE;
        stack_row[1] = OUTER_SITE;
        let timed_trace = Trace::new(vec![timed_span], &[]);
        let mut timed_json = Vec::new();
        chrome(&timed_trace, &mut names, &[stack_row], &threads, &mut timed_json).unwrap();
        let timed_parsed = parse_json(&String::from_utf8(timed_json).unwrap())
            .expect("timed Chrome JSON with long list call must parse");
        let timed_entry = timed_parsed.as_obj()["traceEvents"]
            .as_arr()
            .iter()
            .find(|e| {
                e.as_obj()
                    .get("name")
                    .is_some_and(|n| n.as_str() == "a long list call: DrawIndexedInstanced")
            })
            .expect("missing timed long list call Chrome trace event")
            .as_obj();
        assert_eq!(
            timed_entry["args"].as_obj()["at"].as_str(),
            "list::thin::translate < hle::draw::submit"
        );
    }
}

//! `leonida warm`: host pipelines made ahead of a run (`known_pipelines`), in
//! processes of their own: a compiler that crashes or hangs costs one pipeline.

use std::cell::Cell;
use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use leonida_hle::known_pipelines as known;

use crate::out::say;

/// Pipelines a process makes before another takes its place: the compiler's
/// and the translations' memory goes with it.
const AT_ONCE: usize = 40;
/// A pipeline that takes longer is taken for one the compiler hangs on.
const LONGEST: Duration = Duration::from_secs(180);

/// As the runs count one that takes long.
const SLOW_MS: f64 = 1000.0;

fn folder() -> Result<PathBuf> {
    let cfg = leonida_core::Config::load()?;
    Ok(cfg.cache_subdir("shaders")?.with_file_name("pipelines"))
}

pub fn run(jobs: Option<usize>, limit: Option<usize>, again: bool, used: bool, these: Option<String>, store: bool) -> Result<()> {
    let dir = folder()?;
    if let Some(these) = these {
        return if store { store_these(&dir, &these) } else { make(&dir, &these) };
    }
    let began = Instant::now();
    leonida_hle::known_pipelines::use_translations(dir.with_file_name("shaders"));
    let fingerprint = known::fingerprint();
    // Leonida: the driver keeps a cache on disk for each name a process runs under (the launcher's
    // `leonida_sm.exe` beside `leonida.exe`), so what was made is noted for the name it was made under.
    let mark = driver_mark(&fingerprint);
    // Those in the pipeline library already are not compiled here: the store loads them under this
    // name, which fills the name's cache in a fraction of the time ([`store_in_library`]).
    let in_library = library_done(&dir, &fingerprint);
    let done_file = dir.join("warm-done.txt");
    let bad_file = dir.join("warm-bad.txt");
    let keys = known::keys(&dir);
    let listed = std::fs::read_to_string(&done_file).unwrap_or_default();
    let mut done: HashSet<&str> = HashSet::new();
    for line in listed.lines() {
        if let Some((of, key)) = line.split_once(' ')
            && of == mark
        {
            done.insert(key);
        }
    }
    let bad = std::fs::read_to_string(&bad_file).unwrap_or_default();
    let bad: HashSet<&str> = bad.lines().filter_map(|l| l.split(' ').next()).collect();
    let early = std::fs::read_to_string(dir.join("early-pipelines.txt")).unwrap_or_default();
    let early: HashSet<&str> = early.lines().collect();
    // Those earlier runs drew with first, the others in no order (by key).
    let mut all: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = keys[n].as_str();
            (again || !done.contains(key))
                && !in_library.contains(key)
                && !bad.contains(key)
                && (!used || early.contains(key))
        })
        .collect();
    all.sort_by_key(|&n| (!early.contains(keys[n].as_str()), &keys[n]));
    all.truncate(limit.unwrap_or(usize::MAX));
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let jobs = jobs.unwrap_or(cores * 2 / 3).max(1);
    say!(
        "{} pipelines known, {} made before ({mark}), {} bad; {} to make, {jobs} processes",
        keys.len(),
        done.len(),
        bad.len(),
        all.len()
    );
    let chunks: Vec<&[usize]> = all.chunks(AT_ONCE).collect();
    let next = AtomicUsize::new(0);
    let state = Mutex::new((Vec::<f64>::new(), 0usize, 0usize));
    let done_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&done_file)?);
    // (Read back by the runs: these are made beside the others, not before.)
    let slow_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(dir.join("slow-pipelines.txt"))?);
    let bad_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&bad_file)?);
    let done_all = done_all();
    std::thread::scope(|s| {
        for _ in 0..jobs.min(chunks.len()) {
            s.spawn(|| {
                while let Some(&chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let mut rest = chunk;
                    while !rest.is_empty() {
                        let (made, ended) = child(rest, None, |n, ms, there| {
                            if ms >= SLOW_MS {
                                let _ = writeln!(lock(&slow_out), "\n{} {ms:.0}", keys[n]);
                            }
                            let mut state = lock(&state);
                            state.0.push(ms);
                            state.1 += usize::from(!there);
                            let count = state.0.len();
                            if count.is_multiple_of(1000) {
                                say!("{count} of {}, {:.0} s", all.len(), began.elapsed().as_secs_f64());
                            }
                            drop(state);
                            if there || done_all {
                                let _ = writeln!(lock(&done_out), "{mark} {}", keys[n]);
                            }
                        });
                        rest = &rest[made.min(rest.len())..];
                        match (ended, rest.split_first()) {
                            (Some(why), Some((&n, after))) => {
                                // The one it was at.
                                say!("pipeline {n} {}: {why}", keys[n]);
                                let _ = writeln!(lock(&bad_out), "{} {why}", keys[n]);
                                lock(&state).2 += 1;
                                rest = after;
                            }
                            _ => break,
                        }
                    }
                }
            });
        }
    });
    let (mut times, refused, crashed) = state.into_inner().unwrap_or_else(|e| e.into_inner());
    times.sort_by(f64::total_cmp);
    let at = |q: f64| times.get((times.len() as f64 * q) as usize).copied().unwrap_or(0.0);
    say!(
        "{} made in {:.0} s ({refused} have no host pipeline, {crashed} ended their process); ms each: median {:.1}, p90 {:.1}, p99 {:.1}, most {:.0}, sum {:.0} s",
        times.len(),
        began.elapsed().as_secs_f64(),
        at(0.5),
        at(0.9),
        at(0.99),
        times.last().copied().unwrap_or(0.0),
        times.iter().sum::<f64>() / 1e3
    );
    // Leonida: then the pipeline library, where the game looks first. Those made for this translation that
    // are not in it are put there, and those in it this name's driver cache has not seen are loaded from it
    // under this name (with `again`: all of them, its cache was emptied); in the order they were made in.
    let made_now = std::fs::read_to_string(&done_file).unwrap_or_default();
    let made_now: HashSet<&str> = made_now
        .lines()
        .filter_map(|l| l.split_once(' '))
        .filter(|(of, _)| *of == mark)
        .map(|(_, key)| key)
        .collect();
    let mut todo: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = keys[n].as_str();
            let (made, kept) = (made_now.contains(key), in_library.contains(key));
            into_library(made, kept, again, bad.contains(key), early.contains(key))
        })
        .collect();
    todo.sort_by_key(|&n| &keys[n]);
    todo.truncate(limit.unwrap_or(usize::MAX));
    store_in_library(&dir, &fingerprint, &mark, &keys, &todo);
    Ok(())
}

/// Leonida: whether a pipeline goes through the library step: made here or kept there, not both unless `again`
/// (the driver's cache was emptied), not one that failed, and only one an earlier run drew with
/// (`early-pipelines.txt`), also when every known one was made above (without `--used`, -PrecompileAll).
/// Those never drawn with stay in the driver's cache alone: the driver checks an entry of its own cache
/// against the pipeline asked for and compiles again where they differ, while a library entry is taken as it
/// was stored. With some 85,000 never-drawn pipelines put in the library, the device was removed (no hang,
/// no page fault, the library file whole) during a burst of their first loads in a new place, twice (RTX 3060,
/// driver 621.40, 2026-12-01); with them kept out, a run of the same settings stayed up. The cause inside
/// the driver is not known.
fn into_library(made: bool, kept: bool, again: bool, bad: bool, early: bool) -> bool {
    (made || kept) && (again || !(made && kept)) && !bad && early
}

/// Leonida: what `warm-done.txt` notes pipelines made by: the translation's fingerprint, with the
/// executable's name after it where that is not `leonida` (the driver's cache on disk is the name's;
/// the launcher's Smooth Motion copy runs as `leonida_sm.exe`). `leonida.exe` keeps the bare
/// fingerprint the precompile noted before names were.
fn driver_mark(fingerprint: &str) -> String {
    let name = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .unwrap_or_default();
    if name.is_empty() || name.eq_ignore_ascii_case("leonida") {
        fingerprint.to_owned()
    } else {
        format!("{fingerprint}-{name}")
    }
}

/// Leonida: the keys `library-done.txt` notes in the pipeline library for this translation; none
/// where the library's file is gone (one begun anew holds none of them).
fn library_done(dir: &Path, fingerprint: &str) -> HashSet<String> {
    if !dir.join("host-pipelines.bin").exists() {
        return HashSet::new();
    }
    std::fs::read_to_string(dir.join("library-done.txt"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once(' '))
        .filter(|(of, _)| *of == fingerprint)
        .map(|(_, key)| key.to_owned())
        .collect()
}

/// Leonida: whether the precompile puts what it made into the pipeline library (`LEONIDA_WARM_LIBRARY`,
/// on unless `0`).
fn library_store_on() -> bool {
    std::env::var("LEONIDA_WARM_LIBRARY").map_or(true, |v| v.trim() != "0")
}

/// Leonida: the pipelines of `todo` go through one process of their own ([`store_these`]) with the
/// pipeline library in use: each is loaded from the library by the name the game looks it up by, or
/// made (from the driver's cache, which the processes before filled, where it still has them) and
/// stored, then the library is written. Those in the library are noted in `library-done.txt` for the
/// translation and in `warm-done.txt` for this name's driver cache (`mark`), only once it is written.
/// A load fills the name's driver cache too: 400 pipelines loaded as `leonida_sm.exe` the first time
/// took 43 s together (90th percentile 214 ms), the next time 16 s, as `leonida.exe` 28 s.
///
/// The precompile left its pipelines to the driver's own cache on disk, and the game's runs did not
/// take them from it: right after a precompile that had made them, 1,100 to 2,300 pipelines were
/// "being made" in the first world frames (runs d257, d285, d286, d287), compiled again at a few to
/// thirty a second with frames of 2 to 10 s (the launcher waits 10 s a frame for a pipeline), and
/// none of the driver's files was written in the four minutes of d287's compiling. The game loads
/// from the library (run of 2026-11-27: 2,338 loaded, none made), which it writes only at a run's end.
fn store_in_library(dir: &Path, fingerprint: &str, mark: &str, keys: &[String], todo: &[usize]) {
    if !library_store_on() || todo.is_empty() {
        return;
    }
    let done_file = dir.join("library-done.txt");
    // A store that ended badly twice for this translation (a driver that fails on one of them) is not tried
    // again for it: every start would lose that time.
    let failed_file = dir.join("library-failed.txt");
    let failed = std::fs::read_to_string(&failed_file).unwrap_or_default();
    if failed.lines().filter(|l| *l == fingerprint).count() >= 2 {
        say!("the pipeline library is not written for this translation (its store failed twice)");
        return;
    }
    say!("{} pipelines through the pipeline library (put there, or loaded for this name's driver cache)", todo.len());
    let began = Instant::now();
    let mut there = Vec::new();
    let mut count = 0;
    let listed = dir.join("library-todo.txt");
    let list: Vec<String> = todo.iter().map(usize::to_string).collect();
    if let Err(e) = std::fs::write(&listed, list.join(",")) {
        say!("the pipeline library was not written (its list: {e}): the game makes those pipelines itself");
        return;
    }
    let (_, ended) = child(todo, Some(&listed), |n, _, kept| {
        if kept {
            there.push(n);
        }
        count += 1;
        if count % 1000 == 0 {
            say!("{count} of {} into the pipeline library, {:.0} s", todo.len(), began.elapsed().as_secs_f64());
        }
    });
    let _ = std::fs::remove_file(&listed);
    match ended {
        None => {
            // In the library for the translation, and seen by this name's driver cache.
            for (file, of) in [(done_file, fingerprint), (dir.join("warm-done.txt"), mark)] {
                let lines: String = there.iter().map(|&n| format!("{of} {}\n", keys[n])).collect();
                let noted = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&file)
                    .and_then(|mut f| f.write_all(lines.as_bytes()));
                if let Err(e) = noted {
                    say!("the pipeline library's lists could not be written: {e}");
                }
            }
            say!(
                "{} of {} in the pipeline library, written in {:.0} s",
                there.len(),
                todo.len(),
                began.elapsed().as_secs_f64()
            );
        }
        Some(why) => {
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&failed_file)
                .and_then(|mut f| writeln!(f, "{fingerprint}"));
            say!("the pipeline library was not written ({why}): the game makes those pipelines itself");
        }
    }
}

/// Leonida: what the process that puts pipelines into the library does ([`store_in_library`]).
fn store_these(dir: &Path, these: &str) -> Result<()> {
    let these = match these.strip_prefix('@') {
        Some(file) => std::fs::read_to_string(file).context("--these @file")?,
        None => these.to_owned(),
    };
    let these: Vec<usize> = these.trim().split(',').map(|n| n.parse().context("--these")).collect::<Result<_>>()?;
    let cfg = leonida_core::Config::load()?;
    // As the game has them, before the host device is made: the library, and beside it the list the
    // static samplers' places follow.
    known::use_library(dir.to_path_buf());
    leonida_hle::known_pipelines::use_translations(cfg.cache_subdir("shaders")?);
    let mut out = std::io::stdout();
    // As many threads as the precompile has processes: what the driver's cache lost is compiled again here.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()) * 2 / 3;
    // The periodic saver (see [`save_every_from`]) runs inside this scope, so
    // it has ended before the final save below: the two never write the library together.
    let every = save_every_from(std::env::var("LEONIDA_PRELOAD_SAVE_EVERY").ok().as_deref());
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        // Sets the flag however the scope is left, a panic included, so the saver cannot outlive it.
        let _stop = StopOnDrop(&stop);
        if let Some(every) = every {
            let stop = &stop;
            s.spawn(move || {
                save_in_chunks(stop, every, || {
                    let began = Instant::now();
                    let (how, pipelines) = known::save_library_report();
                    let what = match how {
                        known::LibrarySave::Nothing => "nothing to write".to_owned(),
                        known::LibrarySave::Written(bytes) => format!("{bytes} bytes"),
                        known::LibrarySave::Failed => "write failed".to_owned(),
                    };
                    // On stdout, as the progress lines are: the parent takes a line that does not begin
                    // with `made` as a sign of life (it resets its silence limit) and ignores the rest.
                    let mut out = std::io::stdout().lock();
                    let _ = writeln!(
                        out,
                        "periodic library save: {what}, {pipelines} pipelines made or loaded, {:.1} s",
                        began.elapsed().as_secs_f64()
                    )
                    .and_then(|()| out.flush());
                });
            });
        }
        known::store(dir, &these, threads, |n, came| {
            let told = match came {
                None => writeln!(out, "at {n}"),
                Some((ms, there)) => writeln!(out, "made {n} {ms:.2} {}", u8::from(there)),
            };
            if told.and_then(|()| out.flush()).is_err() {
                std::process::exit(1);
            }
        });
    });
    // (A line before the write, which takes a while: whoever waits hears from us.)
    let _ = writeln!(out, "saving").and_then(|()| out.flush());
    known::save_library();
    let _ = out.flush();
    // Only a process that wrote the library ends well.
    std::process::exit(0)
}

/// `LEONIDA_PRELOAD_SAVE_EVERY=<seconds>` (off by default; unset, `0` or anything that is not a
/// whole number of seconds is off, and the library is written once, at the end): the warm's
/// process also saves the pipeline library every that many seconds while it works, so a warm that
/// is stopped keeps what it made. A save writes the whole file however few pipelines were added
/// (a library is 1 to 2 GB once warm), so a time bounds the writing; less than 30 is read as 30.
/// A save goes to a temporary file that is renamed over the library, never onto it, and the last
/// one waits for the saver to end first.
///
/// Idea from Darner PR #147 (GPL-3.0-or-later).
fn save_every_from(value: Option<&str>) -> Option<Duration> {
    const LEAST_S: u64 = 30;
    let s: u64 = value?.trim().parse().ok()?;
    (s > 0).then(|| Duration::from_secs(s.max(LEAST_S)))
}

/// Sets the flag when dropped.
struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Calls `save` every `every` until `stop` is set. The flag is looked at twice a second, and again
/// right before a save, so that none starts after the work has ended.
fn save_in_chunks(stop: &AtomicBool, every: Duration, mut save: impl FnMut()) {
    let tick = Duration::from_millis(500).min(every);
    let mut last = Instant::now();
    while !stop.load(Ordering::Acquire) {
        std::thread::sleep(tick);
        if !stop.load(Ordering::Acquire) && last.elapsed() >= every {
            save();
            last = Instant::now();
        }
    }
}

/// Whether a pipeline that got no host pipeline in the warm's process is written to
/// `warm-done.txt` all the same: `LEONIDA_WARM_DONE_ALL=1`, as before; unset or `0` (the
/// default): only those that have one are done.
///
/// One left out by the warm's switches (a skip list, the ray-tracing resolves without the
/// structure builder) or refused was written down as done, so a later warm under other
/// switches passed it over for good and the run made it in play, with the driver's
/// background compile behind it. Asking again costs no compile where it is refused again.
///
/// From trustno1-coder/VIctory-NVIDIA 5ed66db (Yorivel; there a cherry-pick of 4f2be38),
/// GPL-3.0. Its numbers, on an RTX 4090 with ray tracing: about 670 pipelines "being made"
/// in a run's first minutes and frames of 3 to 10 s while the D3D background threads
/// compiled. Not measured here.
fn done_all() -> bool {
    std::env::var("LEONIDA_WARM_DONE_ALL").is_ok_and(|v| v.trim() == "1")
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Has a process make `these`; how many it made, and how it ended if not well.
fn child(
    these: &[usize],
    store: Option<&Path>,
    each: impl FnMut(usize, f64, bool),
) -> (usize, Option<String>) {
    // (The store's list is in a file: thousands of numbers do not fit a command line.)
    let list = match store {
        Some(file) => format!("@{}", file.display()),
        None => these.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
    };
    let spawned = std::env::current_exe().and_then(|exe| {
        use std::os::windows::process::CommandExt;
        const IDLE_PRIORITY_CLASS: u32 = 0x40;
        let mut command = Command::new(exe);
        command.args(["warm", "--these", &list]);
        if store.is_some() {
            command.arg("--store");
        } else {
            // (The store is one process the launcher waits for: not idle.)
            command.creation_flags(IDLE_PRIORITY_CLASS);
        }
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
    });
    let Ok(process) = spawned else {
        return (these.len(), None);
    };
    collect_child(process, these.len(), LONGEST, each)
}

fn collect_child(
    process: Child,
    total: usize,
    quiet_limit: Duration,
    mut each: impl FnMut(usize, f64, bool),
) -> (usize, Option<String>) {
    let (progress, reports) = mpsc::channel();
    std::thread::scope(|scope| {
        // Keep the watchdog running while a progress callback is writing a receipt or waiting for the log.
        let watcher = scope.spawn(move || {
            watch_child(process, total, quiet_limit, |n, ms, there| {
                let _ = progress.send((n, ms, there));
            })
        });
        for (n, ms, there) in reports {
            each(n, ms, there);
        }
        watcher.join().unwrap()
    })
}

fn watch_child(
    mut process: Child,
    total: usize,
    quiet_limit: Duration,
    mut report: impl FnMut(usize, f64, bool),
) -> (usize, Option<String>) {
    const STACK_OVERFLOW: &str = "compiler process stack overflow";
    let (Some(out), Some(err)) = (process.stdout.take(), process.stderr.take()) else {
        return (total, None);
    };
    let mut stdout = PipeLines::new(out);
    let mut stderr = PipeLines::new(err);
    let heard = Cell::new(Instant::now());
    let mut made = 0;
    let mut report_progress = |line: &[u8]| {
        if let Ok(line) = std::str::from_utf8(line) {
            heard.set(Instant::now());
            let mut words = line.trim_end_matches('\r').split(' ');
            if words.next() == Some("made")
                && let (Some(n), Some(ms), Some(there)) = (words.next(), words.next(), words.next())
                && let (Ok(n), Ok(ms)) = (n.parse(), ms.parse())
            {
                made += 1;
                report(n, ms, there == "1");
            }
        }
        false
    };
    let why = loop {
        let status = process.try_wait();
        let stopped = !matches!(status, Ok(None));
        stdout.poll(stopped, &mut report_progress);
        // A helper can share stderr. The direct child's successful exit takes precedence.
        if matches!(&status, Ok(Some(status)) if status.success()) {
            return (total, None);
        }
        if stderr.poll(stopped, &mut is_stack_overflow) {
            // Wine can leave the process alive after the Rust thread reports this diagnostic.
            break STACK_OVERFLOW.into();
        }
        match status {
            Ok(Some(status)) => return (made, Some(status.to_string())),
            Err(error) => break error.to_string(),
            Ok(None) => {}
        }
        if heard.get().elapsed() > quiet_limit {
            break format!("hung for {} s", quiet_limit.as_secs());
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let _ = process.kill();
    let status = process.wait();
    stdout.poll(true, &mut report_progress);
    if status.is_ok_and(|status| status.success()) {
        return (total, None);
    }
    let why = if stderr.poll(true, &mut is_stack_overflow) {
        STACK_OVERFLOW.into()
    } else {
        why
    };
    (made, Some(why))
}

fn is_stack_overflow(line: &[u8]) -> bool {
    let line = line.trim_ascii();
    line.starts_with(b"thread '") && line.ends_with(b" has overflowed its stack")
}

/// Line-by-line access to the bytes already in the pipe. A helper can inherit a write
/// handle and outlive the warm child, so exit is determined by the process handle.
struct PipeLines<R> {
    reader: Option<R>,
    line: Vec<u8>,
    discarded: bool,
}

impl<R: Read + AsRawHandle> PipeLines<R> {
    fn new(reader: R) -> Self {
        Self {
            reader: Some(reader),
            line: Vec::new(),
            discarded: false,
        }
    }

    fn poll(&mut self, stopped: bool, on_line: &mut impl FnMut(&[u8]) -> bool) -> bool {
        match self.read_available(on_line) {
            Ok(true) => return true,
            Ok(false) if !stopped => return false,
            _ => {}
        }
        self.reader = None;
        let found = !self.discarded && !self.line.is_empty() && on_line(&self.line);
        self.line.clear();
        found
    }

    fn read_available(&mut self, on_line: &mut impl FnMut(&[u8]) -> bool) -> io::Result<bool> {
        const MAX_LINE: usize = 4096;
        let Some(reader) = self.reader.as_mut() else {
            return Ok(false);
        };
        let mut bytes = [0; MAX_LINE];
        let mut remaining = pipe_bytes_available(reader)?;
        while remaining != 0 {
            let count = reader.read(&mut bytes[..remaining.min(MAX_LINE)])?;
            if count == 0 {
                break;
            }
            remaining -= count;
            for &byte in &bytes[..count] {
                if byte == b'\n' {
                    let found = !self.discarded && on_line(&self.line);
                    self.line.clear();
                    self.discarded = false;
                    if found {
                        return Ok(true);
                    }
                } else if self.line.len() < MAX_LINE {
                    self.line.push(byte);
                } else {
                    self.discarded = true;
                }
            }
        }
        Ok(false)
    }
}

fn pipe_bytes_available(pipe: &impl AsRawHandle) -> io::Result<usize> {
    use std::{ffi::c_void, ptr::null_mut};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn PeekNamedPipe(
            pipe: *mut c_void,
            buffer: *mut c_void,
            size: u32,
            read: *mut u32,
            available: *mut u32,
            left: *mut u32,
        ) -> i32;
    }
    let mut available = 0;
    // SAFETY: the reader owns the pipe for this call. Only `available` requests an output.
    let ok = unsafe {
        PeekNamedPipe(pipe.as_raw_handle(), null_mut(), 0, null_mut(), &mut available, null_mut())
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(available as usize)
}

/// What such a process does.
fn make(dir: &Path, these: &str) -> Result<()> {
    let these: Vec<usize> = these.split(',').map(|n| n.parse().context("--these")).collect::<Result<_>>()?;
    let cfg = leonida_core::Config::load()?;
    leonida_hle::known_pipelines::use_translations(cfg.cache_subdir("shaders")?);
    let mut out = std::io::stdout();
    known::make(dir, &these, |n, came| {
        let told = match came {
            None => writeln!(out, "at {n}"),
            Some((ms, there)) => writeln!(out, "made {n} {ms:.2} {}", u8::from(there)),
        };
        if told.and_then(|()| out.flush()).is_err() {
            // Whoever asked is gone.
            std::process::exit(1);
        }
    });
    // Without what a run's end does (nothing to save, the host's threads).
    let _ = out.flush();
    std::process::exit(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_every_is_off_unless_seconds() {
        let f = save_every_from;
        assert_eq!(f(None), None);
        assert_eq!(f(Some("")), None);
        assert_eq!(f(Some("0")), None);
        assert_eq!(f(Some("soon")), None);
        assert_eq!(f(Some("-5")), None);
        assert_eq!(f(Some(" 120 ")), Some(Duration::from_secs(120)));
        assert_eq!(f(Some("5")), Some(Duration::from_secs(30)));
    }

    #[test]
    fn chunk_saver_saves_until_stopped_and_not_after() {
        let stop = AtomicBool::new(false);
        let saves = AtomicUsize::new(0);
        std::thread::scope(|s| {
            s.spawn(|| {
                save_in_chunks(&stop, Duration::from_millis(20), || {
                    saves.fetch_add(1, Ordering::Relaxed);
                });
            });
            std::thread::sleep(Duration::from_millis(1500));
            stop.store(true, Ordering::Release);
        });
        assert!(saves.load(Ordering::Relaxed) >= 2);
        let stopped = AtomicBool::new(true);
        save_in_chunks(&stopped, Duration::from_millis(1), || panic!("stopped, no save"));
    }

    #[test]
    fn only_pipelines_drawn_with_go_into_the_library() {
        // Made here, drawn with in an earlier run: stored.
        assert!(into_library(true, false, false, false, true));
        // Made here by -PrecompileAll, never drawn with: the driver's cache only.
        assert!(!into_library(true, false, false, false, false));
        assert!(!into_library(true, false, true, false, false));
        // Already in the library and made here: nothing to do unless the driver's cache was emptied.
        assert!(!into_library(true, true, false, false, true));
        assert!(into_library(true, true, true, false, true));
        // One that failed before is left out.
        assert!(!into_library(true, false, false, true, true));
        // Neither made nor kept: nothing to store.
        assert!(!into_library(false, false, true, false, true));
    }

    #[test]
    fn warm_child_fixture() {
        let Ok(mode) = std::env::var("LEONIDA_TEST_WARM_CHILD") else {
            return;
        };
        if mode == "hold" {
            std::thread::sleep(Duration::from_secs(8));
            return;
        }
        println!("\nmade 7 2.00 1");
        println!("at 8");
        std::io::stdout().flush().unwrap();
        match mode.as_str() {
            "overflow" => {
                io::stderr().write_all(&[b'x'; 8192]).unwrap();
                eprintln!();
                eprintln!("thread 'main' (36) has overflowed its stack");
            }
            "overflow-exit" => {
                eprint!("thread 'main' (36) has overflowed its stack");
                io::stderr().flush().unwrap();
                std::process::exit(7);
            }
            "overflow-partial" => {
                eprint!("thread 'main' (36) has overflowed its stack");
                io::stderr().flush().unwrap();
            }
            "overflow-success" => {
                eprintln!("thread 'main' (36) has overflowed its stack");
                return;
            }
            "success" => {
                eprintln!("compiler status: thread 'main' has overflowed its stack counter");
                return;
            }
            "exit" => std::process::exit(7),
            "inherited" => {
                #[expect(
                    clippy::zombie_processes,
                    reason = "the fixture must exit while the short-lived helper still owns stderr"
                )]
                let _helper = fixture_command("hold")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::inherit())
                    .spawn()
                    .unwrap();
                return;
            }
            _ => {}
        }
        // Simulate a process whose remaining threads stay alive after the diagnostic.
        loop {
            std::thread::park();
        }
    }

    fn fixture_command(mode: &str) -> Command {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", "warm::tests::warm_child_fixture", "--nocapture"])
            .env("LEONIDA_TEST_WARM_CHILD", mode);
        command
    }

    fn run_fixture(mode: &str, quiet_limit: Duration) -> (usize, Option<String>) {
        let process = fixture_command(mode)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut reported = Vec::new();
        let result = collect_child(process, 2, quiet_limit, |n, ms, there| {
            reported.push((n, ms, there));
        });
        assert_eq!(reported, [(7, 2.0, true)]);
        result
    }

    #[test]
    fn reports_stack_overflow_before_waiting_for_the_timeout() {
        let quiet_limit = Duration::from_secs(8);
        let started = Instant::now();
        assert_eq!(
            run_fixture("overflow", quiet_limit),
            (1, Some("compiler process stack overflow".into()))
        );
        assert!(started.elapsed() < quiet_limit, "the watchdog had to stop the child");
    }

    #[test]
    fn reads_the_final_diagnostic_when_the_child_exits() {
        assert_eq!(
            run_fixture("overflow-exit", Duration::from_secs(8)),
            (1, Some("compiler process stack overflow".into()))
        );
    }

    #[test]
    fn reads_the_final_diagnostic_after_stopping_a_child() {
        assert_eq!(
            run_fixture("overflow-partial", Duration::from_secs(2)),
            (1, Some("compiler process stack overflow".into()))
        );
    }

    #[test]
    fn keeps_a_successful_exit_with_a_matching_stderr_line() {
        let mut process = fixture_command("overflow-success")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        assert!(process.wait().unwrap().success());
        let mut reported = Vec::new();
        let result = collect_child(process, 2, Duration::from_secs(8), |n, ms, there| {
            reported.push((n, ms, there));
        });
        assert_eq!(reported, [(7, 2.0, true)]);
        assert_eq!(result, (2, None));
    }

    #[test]
    fn silent_child_still_times_out() {
        assert_eq!(
            run_fixture("quiet", Duration::from_secs(2)),
            (1, Some("hung for 2 s".into()))
        );
    }

    #[test]
    fn times_out_while_the_progress_callback_is_waiting() {
        use std::{ffi::c_void, os::windows::io::AsHandle};

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
        }
        let process = fixture_command("quiet")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let handle = process.as_handle().try_clone_to_owned().unwrap();
        let result = collect_child(process, 2, Duration::from_secs(2), |_, _, _| {
            // SAFETY: the owned process handle remains valid throughout the wait.
            assert_eq!(unsafe { WaitForSingleObject(handle.as_raw_handle(), 5000) }, 0);
        });
        assert_eq!(result, (1, Some("hung for 2 s".into())));
    }

    #[test]
    fn keeps_status_for_ordinary_child_exits() {
        use std::os::windows::process::ExitStatusExt;

        let quiet_limit = Duration::from_secs(8);
        assert_eq!(run_fixture("success", quiet_limit), (2, None));
        let expected = std::process::ExitStatus::from_raw(7).to_string();
        assert_eq!(run_fixture("exit", quiet_limit), (1, Some(expected)));
    }

    #[test]
    fn returns_before_an_inherited_stderr_handle_closes() {
        let started = Instant::now();
        assert_eq!(run_fixture("inherited", Duration::from_secs(8)), (2, None));
        assert!(started.elapsed() < Duration::from_secs(6));
    }
}

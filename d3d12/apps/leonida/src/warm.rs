//! `leonida warm`: host pipelines made ahead of a run (`known_pipelines`), in
//! processes of their own: a compiler that crashes or hangs costs one pipeline.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use leonida_hle::known_pipelines as known;

/// Pipelines a process makes before another takes its place: the compiler's
/// and the translations' memory goes with it.
const AT_ONCE: usize = 40;
/// A pipeline that takes longer is taken for one the compiler hangs on.
const LONGEST: Duration = Duration::from_secs(180);

/// An I/O failure can succeed on a later launch, independent of the driver.
const SAVE_FAILED: i32 = 3;

/// As the runs count one that takes long.
const SLOW_MS: f64 = 1000.0;

fn folder() -> Result<PathBuf> {
    let cfg = leonida_core::Config::load()?;
    Ok(cfg.cache_subdir("shaders")?.with_file_name("pipelines"))
}

pub fn run(jobs: Option<usize>, limit: Option<usize>, again: bool, used: bool, these: Option<String>, store: bool) -> Result<()> {
    let dir = folder()?;
    if let Some(these) = these {
        return if store { store_these(&dir, &these, jobs) } else { make(&dir, &these) };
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
    println!(
        "{} pipelines known, {} made before ({mark}), {} bad; {} to make, {jobs} processes",
        keys.len(),
        done.len(),
        bad.len(),
        all.len()
    );
    // The launcher warms the previously drawn set. Build it where the game
    // will load it from, since the driver's separate cache can discard work
    // between processes. Keep the two-pass order for explicit retry/limit
    // requests and for warming never-drawn pipelines into the driver's cache.
    let library_first = used && !again && limit.is_none() && library_store_on();
    let stored = if library_first {
        let mut todo: Vec<_> = (0..keys.len())
            .filter(|&n| {
                let key = keys[n].as_str();
                early.contains(key) && !bad.contains(key) && !(done.contains(key) && in_library.contains(key))
            })
            .collect();
        todo.sort_by_key(|&n| &keys[n]);
        store_in_library(&dir, &fingerprint, &mark, &keys, &todo, jobs.min(cores))
    } else {
        HashMap::new()
    };
    // A refusal, crash, or save failure leaves the still-unwarmed entries
    // for the isolated driver workers. Prior driver-cache hits stay done.
    let mut times = Vec::new();
    let mut slow = String::new();
    all.retain(|n| {
        let Some(&ms) = stored.get(n) else { return true };
        times.push(ms);
        if ms >= SLOW_MS {
            slow.push_str(&format!("\n{} {ms:.0}\n", keys[*n]));
        }
        false
    });
    let chunks: Vec<&[usize]> = all.chunks(AT_ONCE).collect();
    let next = AtomicUsize::new(0);
    let total = times.len() + all.len();
    let state = Mutex::new((times, 0usize, 0usize));
    let done_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&done_file)?);
    // (Read back by the runs: these are made beside the others, not before.)
    let slow_out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("slow-pipelines.txt"))
        .and_then(|mut file| {
            file.write_all(slow.as_bytes())?;
            Ok(file)
        });
    let slow_out = Mutex::new(match slow_out {
        Ok(file) => Some(file),
        Err(e) => {
            eprintln!("slow pipeline times could not be recorded: {e}");
            None
        }
    });
    let bad_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&bad_file)?);
    let done_all = done_all();
    std::thread::scope(|s| {
        for _ in 0..jobs.min(chunks.len()) {
            s.spawn(|| {
                while let Some(&chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let mut rest = chunk;
                    while !rest.is_empty() {
                        let (made, ended) = child(rest, None, |n, ms, there| {
                            if ms >= SLOW_MS && let Some(file) = lock(&slow_out).as_mut() {
                                let _ = writeln!(file, "\n{} {ms:.0}", keys[n]);
                            }
                            let mut state = lock(&state);
                            state.0.push(ms);
                            state.1 += usize::from(!there);
                            let count = state.0.len();
                            if count.is_multiple_of(1000) {
                                println!("{count} of {total}, {:.0} s", began.elapsed().as_secs_f64());
                            }
                            drop(state);
                            if there || done_all {
                                let _ = writeln!(lock(&done_out), "{mark} {}", keys[n]);
                            }
                        });
                        rest = &rest[made.min(rest.len())..];
                        match (ended, rest.split_first()) {
                            (Some(ChildFailure::Worker(why)), Some((&n, after))) => {
                                // The one it was at.
                                println!("pipeline {n} {}: {why}", keys[n]);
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
    println!(
        "{} made in {:.0} s ({refused} have no host pipeline, {crashed} ended their process); ms each: median {:.1}, p90 {:.1}, p99 {:.1}, most {:.0}, sum {:.0} s",
        times.len(),
        began.elapsed().as_secs_f64(),
        at(0.5),
        at(0.9),
        at(0.99),
        times.last().copied().unwrap_or(0.0),
        times.iter().sum::<f64>() / 1e3
    );
    if library_first {
        return Ok(());
    }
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
    store_in_library(&dir, &fingerprint, &mark, &keys, &todo, jobs.min(cores));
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
fn store_in_library(
    dir: &Path,
    fingerprint: &str,
    mark: &str,
    keys: &[String],
    todo: &[usize],
    jobs: usize,
) -> HashMap<usize, f64> {
    if !library_store_on() || todo.is_empty() {
        return HashMap::new();
    }
    let done_file = dir.join("library-done.txt");
    // A store that ended badly twice for this translation (a driver that fails on one of them) is not tried
    // again for it: every start would lose that time.
    let failed_file = dir.join("library-failed.txt");
    let failed = std::fs::read_to_string(&failed_file).unwrap_or_default();
    if failed.lines().filter(|l| *l == fingerprint).count() >= 2 {
        println!("the pipeline library is not written for this translation (its store failed twice)");
        return HashMap::new();
    }
    println!("{} pipelines through the pipeline library (put there, or loaded for this name's driver cache)", todo.len());
    let began = Instant::now();
    let mut there = HashMap::new();
    let mut count = 0;
    let listed = dir.join("library-todo.txt");
    let list: Vec<String> = todo.iter().map(usize::to_string).collect();
    if let Err(e) = std::fs::write(&listed, list.join(",")) {
        println!("the pipeline library was not written (its list: {e})");
        return HashMap::new();
    }
    let (_, ended) = child(todo, Some((&listed, jobs)), |n, ms, kept| {
        if kept {
            there.insert(n, ms);
        }
        count += 1;
        if count % 1000 == 0 {
            println!("{count} of {} into the pipeline library, {:.0} s", todo.len(), began.elapsed().as_secs_f64());
        }
    });
    let _ = std::fs::remove_file(&listed);
    match ended {
        None => {
            // In the library for the translation, and seen by this name's driver cache.
            for (file, of) in [(done_file, fingerprint), (dir.join("warm-done.txt"), mark)] {
                let lines: String = todo.iter().filter(|n| there.contains_key(n)).map(|&n| format!("{of} {}\n", keys[n])).collect();
                let noted = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&file)
                    .and_then(|mut f| f.write_all(lines.as_bytes()));
                if let Err(e) = noted {
                    println!("the pipeline library's lists could not be written: {e}");
                }
            }
            println!(
                "{} of {} in the pipeline library, written in {:.0} s",
                there.len(),
                todo.len(),
                began.elapsed().as_secs_f64()
            );
            there
        }
        Some(ChildFailure::Save) => {
            println!("the pipeline library could not be saved to disk");
            HashMap::new()
        }
        Some(ChildFailure::Worker(why)) => {
            let _ = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&failed_file)
                .and_then(|mut f| writeln!(f, "{fingerprint}"));
            println!("the pipeline library was not written ({why})");
            HashMap::new()
        }
    }
}

/// Leonida: what the process that puts pipelines into the library does ([`store_in_library`]).
fn store_these(dir: &Path, these: &str, jobs: Option<usize>) -> Result<()> {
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
    let threads = jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()) * 2 / 3);
    let mut any_kept = false;
    known::store(dir, &these, threads, |n, came| {
        let told = match came {
            None => writeln!(out, "at {n}"),
            Some((ms, there)) => {
                any_kept |= there;
                writeln!(out, "made {n} {ms:.2} {}", u8::from(there))
            }
        };
        if told.and_then(|()| out.flush()).is_err() {
            std::process::exit(1);
        }
    });
    // (A line before the write, which takes a while: whoever waits hears from us.)
    if any_kept {
        writeln!(out, "saving").and_then(|()| out.flush())?;
        if !known::save_library() {
            std::process::exit(SAVE_FAILED);
        }
    }
    // A successful exit confirms that any reported hits can be loaded again.
    std::process::exit(0)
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

enum ChildFailure {
    Save,
    Worker(String),
}

/// Has a process make `these`; how many it made, and how it ended if not well.
fn child(
    these: &[usize],
    store: Option<(&Path, usize)>,
    mut each: impl FnMut(usize, f64, bool),
) -> (usize, Option<ChildFailure>) {
    // (The store's list is in a file: thousands of numbers do not fit a command line.)
    let list = match store {
        Some((file, _)) => format!("@{}", file.display()),
        None => these.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
    };
    let spawned = std::env::current_exe().and_then(|exe| {
        use std::os::windows::process::CommandExt;
        const IDLE_PRIORITY_CLASS: u32 = 0x40;
        let mut command = Command::new(exe);
        command.args(["warm", "--these", &list]);
        if let Some((_, jobs)) = store {
            command.args(["--store", "--jobs", &jobs.to_string()]);
        } else {
            // (The store is one process the launcher waits for: not idle.)
            command.creation_flags(IDLE_PRIORITY_CLASS);
        }
        command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()
    });
    let Ok(mut process) = spawned else { return (these.len(), None) };
    let Some(out) = process.stdout.take() else { return (these.len(), None) };
    let process = Mutex::new(process);
    let (heard, over) = (Mutex::new(Instant::now()), AtomicBool::new(false));
    let hung = AtomicBool::new(false);
    let mut made = 0;
    std::thread::scope(|s| {
        s.spawn(|| {
            while !over.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                if lock(&heard).elapsed() > LONGEST {
                    hung.store(true, Ordering::Relaxed);
                    let _ = lock(&process).kill();
                    return;
                }
            }
        });
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            *lock(&heard) = Instant::now();
            let mut words = line.split(' ');
            if words.next() == Some("made")
                && let (Some(n), Some(ms), Some(there)) = (words.next(), words.next(), words.next())
                && let (Ok(n), Ok(ms)) = (n.parse(), ms.parse())
            {
                made += 1;
                each(n, ms, there == "1");
            }
        }
        over.store(true, Ordering::Relaxed);
    });
    let status = lock(&process).wait();
    if status.as_ref().is_ok_and(|s| s.success()) {
        return (these.len(), None);
    }
    if store.is_some() && status.as_ref().is_ok_and(|s| s.code() == Some(SAVE_FAILED)) {
        return (made, Some(ChildFailure::Save));
    }
    let why = if hung.load(Ordering::Relaxed) {
        format!("hung for {} s", LONGEST.as_secs())
    } else {
        status.map_or_else(|e| e.to_string(), |s| format!("{s}"))
    };
    (made, Some(ChildFailure::Worker(why)))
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
    use super::into_library;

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
}

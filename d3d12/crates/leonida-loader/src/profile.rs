//! Where the process's time goes: `LEONIDA_PROFILE=<from>,<to>,<ms>,<file>`
//! samples the stacks of the busiest threads every `<ms>` milliseconds
//! between two times (seconds, as `LEONIDA_STACKS`), and writes them counted
//! to `<file>` at the end (several of them, one after another, with `;`
//! between). A thread that waits is sampled like one that
//! runs: its top frame says which (`ntdll`'s system calls).
//!
//! The file: `thread <id> <start> <cpu ms> <samples> <name>`, then
//! `stack <thread> <phase> <count> <frame>;<frame>;...` (innermost first, as
//! `module+rva`), where the phase is what the caller's function says of the
//! frame at that moment. `LEONIDA_PROFILE_ONLY=<name>[,<name>..]` samples only
//! the threads whose name or start (`module+rva`) holds one of them, which makes the rounds short.

use std::collections::HashMap;
use std::io::Write;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE};
use windows_sys::Win32::System::Threading::{
    GetThreadTimes, OpenThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};

use crate::crash::locate;
use crate::stacks::{frames_of, name_of, other_threads, start_of};

/// The threads sampled: those that ran most since they were last chosen.
const BUSIEST: usize = 28;
/// How often they are chosen anew.
const CHOOSE: Duration = Duration::from_secs(1);

/// What `LEONIDA_PROFILE` says: from, to, every, the file.
fn asked(list: &str) -> Option<(Duration, Duration, Duration, String)> {
    let mut parts = list.splitn(4, ',');
    let mut seconds = || parts.next()?.trim().parse::<f64>().ok();
    let (from, to, ms) = (seconds()?, seconds()?, seconds()?);
    let of = |s: f64| Duration::try_from_secs_f64(s).ok();
    let file = parts.next()?.trim().to_string();
    Some((of(from)?, of(to)?, of(ms / 1000.0)?, file)).filter(|(a, b, ms, f)| a < b && !ms.is_zero() && !f.is_empty())
}

struct Thread {
    handle: HANDLE,
    start: String,
    name: String,
    /// Its processor time, 100 ns: at first successful sample (`None` until
    /// `cpu()` succeeds so a failed initial query does not turn the next
    /// sample into a lifetime total), when last chosen, and now.
    first: Option<u64>,
    last: u64,
    now: u64,
    samples: u64,
}

impl Drop for Thread {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: opened by `choose` (or a test); closed once on drop so
            // failed `write` calls or unwinds never leak thread handles.
            unsafe { CloseHandle(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

fn cpu(thread: HANDLE) -> Option<u64> {
    // SAFETY: zeroed is a valid FILETIME, and the calls write them.
    let mut t: [FILETIME; 4] = unsafe { std::mem::zeroed() };
    let [a, b, c, d] = &mut t;
    // SAFETY: an open thread; the pointers are to the structures above.
    if unsafe { GetThreadTimes(thread, a, b, c, d) } == 0 {
        return None;
    }
    let of = |f: &FILETIME| u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime);
    Some(of(&t[2]).saturating_add(of(&t[3])))
}

/// Reads `LEONIDA_PROFILE` and, if set, starts the thread that samples.
/// `phase` is asked at each round.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub fn profile_on_schedule(phase: fn() -> u32) {
    let Ok(list) = std::env::var("LEONIDA_PROFILE") else {
        return;
    };
    let start = Instant::now();
    let all: Vec<_> = list.split(';').filter_map(asked).collect();
    std::thread::spawn(move || {
        for one in all {
            profile(one, start, phase);
        }
    });
}

fn profile((from, to, every, file): (Duration, Duration, Duration, String), start: Instant, phase: fn() -> u32) {
    std::thread::sleep(from.saturating_sub(start.elapsed()));
    let _ = writeln!(std::io::stderr(), "Leonida: the profile begins");
    let mut threads: HashMap<u32, Thread> = HashMap::new();
    let mut chosen: Vec<u32> = Vec::new();
    let mut counts: HashMap<(u32, u32, Vec<u64>), u64> = HashMap::new();
    let mut phases: HashMap<u32, u64> = HashMap::new();
    let mut choose_at = Instant::now();
    let mut rounds = 0u64;
    while start.elapsed() < to {
        let round = Instant::now();
        if round >= choose_at {
            choose_at = round + CHOOSE;
            choose(&mut threads, &mut chosen);
        }
        let phase = phase();
        *phases.entry(phase).or_default() += 1;
        for id in &chosen {
            if let Some(t) = threads.get_mut(id) {
                let (frames, _) = frames_of(t.handle);
                t.samples += 1;
                if !frames.is_empty() {
                    *counts.entry((*id, phase, frames)).or_default() += 1;
                }
            }
        }
        rounds += 1;
        std::thread::sleep(every.saturating_sub(round.elapsed()));
    }
    choose(&mut threads, &mut chosen);
    if let Err(e) = write(&file, &threads, &counts, &phases, rounds) {
        let _ = writeln!(std::io::stderr(), "Leonida: the profile was not written: {e}");
    } else {
        let _ = writeln!(std::io::stderr(), "Leonida: the profile is in {file}");
    }
}

/// Opens the threads that are new, and chooses the ones to sample.
fn choose(threads: &mut HashMap<u32, Thread>, chosen: &mut Vec<u32>) {
    for id in other_threads() {
        threads.entry(id).or_insert_with(|| {
            // SAFETY: opens a thread of our own process; kept open for the
            // profile's life, so the id stays its own.
            let handle =
                unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id) };
            let first = if handle.is_null() { None } else { cpu(handle) };
            let baseline = first.unwrap_or(0);
            Thread {
                handle,
                start: if handle.is_null() { String::new() } else { locate(start_of(handle)) },
                name: if handle.is_null() { String::new() } else { name_of(handle) },
                first,
                last: baseline,
                now: baseline,
                samples: 0,
            }
        });
    }
    let mut ran: Vec<(u64, u32)> = Vec::new();
    for (&id, t) in threads.iter_mut().filter(|(_, t)| !t.handle.is_null()) {
        if let Some(now) = cpu(t.handle) {
            if t.first.is_none() {
                t.first = Some(now);
                t.last = now;
            }
            t.now = now.max(t.now);
        }
        ran.push((t.now.saturating_sub(t.last), id));
        t.last = t.now;
    }
    ran.sort_unstable_by(|a, b| b.cmp(a));
    // `LEONIDA_PROFILE_ONLY=<name>[,<name>..]`: only the threads whose name holds one of these are sampled.
    // A round over the 28 busiest takes some 160 ms of stack walks (a 20 s profile at "4 ms" came to 125
    // rounds, 2026-11-27); one or two threads are walked a few hundred times a second.
    static ONLY: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    let only = ONLY.get_or_init(|| {
        std::env::var("LEONIDA_PROFILE_ONLY")
            .map(|v| v.split(',').map(|n| n.trim().to_owned()).filter(|n| !n.is_empty()).collect())
            .unwrap_or_default()
    });
    *chosen = ran
        .into_iter()
        .map(|(_, id)| id)
        .filter(|id| only.is_empty() || threads.get(id).is_some_and(|t| only.iter().any(|n| t.name.contains(n.as_str()) || t.start.contains(n.as_str()))))
        .take(BUSIEST)
        .collect();
}

fn write(
    file: &str,
    threads: &HashMap<u32, Thread>,
    counts: &HashMap<(u32, u32, Vec<u64>), u64>,
    phases: &HashMap<u32, u64>,
    rounds: u64,
) -> std::io::Result<()> {
    let mut out = std::io::BufWriter::new(std::fs::File::create(file)?);
    writeln!(out, "rounds {rounds}")?;
    for (phase, n) in phases {
        writeln!(out, "phase {phase} {n}")?;
    }
    let mut names: HashMap<u64, String> = HashMap::new();
    for (id, t) in threads {
        let cpu_ms = t.first.map_or(0, |first| t.now.saturating_sub(first) / 10_000);
        writeln!(out, "thread {id} {} {} {} {}", t.start, cpu_ms, t.samples, t.name)?;
    }
    for ((id, phase, frames), n) in counts {
        write!(out, "stack {id} {phase} {n} ")?;
        for f in frames {
            let name = names.entry(*f).or_insert_with(|| locate(*f as usize));
            write!(out, "{name};")?;
        }
        writeln!(out)?;
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_asked_is_read_whole_or_not_at_all() {
        assert_eq!(
            asked("150, 160.5,5,D:\\a b,c.txt"),
            Some((
                Duration::from_secs(150),
                Duration::from_millis(160_500),
                Duration::from_millis(5),
                "D:\\a b,c.txt".to_string()
            ))
        );
        assert_eq!(asked("150,160,5"), None);
        assert_eq!(asked("160,150,5,x"), None);
        assert_eq!(asked("a,160,5,x"), None);
        assert_eq!(asked("-1,160,5,x"), None);
        assert_eq!(asked("1,160,0,x"), None);
    }

    #[test]
    fn cpu_handles_invalid_handle_and_write_saturates_underflow() {
        assert_eq!(cpu(std::ptr::null_mut()), None);
        let mut threads = HashMap::new();
        threads.insert(
            7,
            Thread {
                handle: std::ptr::null_mut(),
                start: "mod+0x10".to_string(),
                name: "worker".to_string(),
                first: Some(50_000),
                last: 50_000,
                now: 10_000,
                samples: 2,
            },
        );
        threads.insert(
            8,
            Thread {
                handle: std::ptr::null_mut(),
                start: "mod+0x20".to_string(),
                name: "no-first".to_string(),
                first: None,
                last: 0,
                now: 90_000,
                samples: 1,
            },
        );
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "leonida-profile-saturate-{}-{nanos}.txt",
            std::process::id(),
        ));
        write(
            path.to_str().expect("utf8 path"),
            &threads,
            &HashMap::new(),
            &HashMap::new(),
            1,
        )
        .expect("write profile");
        let text = std::fs::read_to_string(&path).expect("read profile");
        let _ = std::fs::remove_file(&path);
        assert!(text.contains("thread 7 mod+0x10 0 2 worker"), "{text:?}");
        assert!(text.contains("thread 8 mod+0x20 0 1 no-first"), "{text:?}");
    }

    #[test]
    fn profile_writes_file_and_closes_handles_when_stderr_pipe_is_closed() {
        use std::path::PathBuf;
        use windows_sys::Win32::Foundation::GetHandleInformation;
        use windows_sys::Win32::System::Threading::GetCurrentThreadId;
        const CHILD_DIR_ENV: &str = "PROFILE_CLOSED_STDERR_DIR";
        if let Some(dir) = std::env::var_os(CHILD_DIR_ENV) {
            let mut buf = [0u8; 1];
            let _ = std::io::Read::read(&mut std::io::stdin(), &mut buf);
            assert!(
                writeln!(std::io::stderr(), "probe").is_err(),
                "expected writing to a closed stderr pipe to fail"
            );
            let dir = PathBuf::from(dir);
            let out_file = dir.join("profile.txt");
            profile(
                (
                    Duration::ZERO,
                    Duration::from_millis(20),
                    Duration::from_millis(5),
                    out_file.to_string_lossy().into_owned(),
                ),
                Instant::now(),
                || 0,
            );
            // Verify Drop closes thread handles even when write() fails early.
            // SAFETY: opens a real handle to the current thread.
            let raw = unsafe { OpenThread(THREAD_QUERY_INFORMATION, 0, GetCurrentThreadId()) };
            assert!(!raw.is_null());
            {
                let mut threads = HashMap::new();
                threads.insert(
                    1,
                    Thread {
                        handle: raw,
                        start: String::new(),
                        name: String::new(),
                        first: Some(0),
                        last: 0,
                        now: 0,
                        samples: 0,
                    },
                );
                let missing = dir.join("nonexistent-dir").join("profile.txt");
                assert!(write(
                    missing.to_str().expect("utf8"),
                    &threads,
                    &HashMap::new(),
                    &HashMap::new(),
                    0,
                )
                .is_err());
            }
            let mut flags = 0u32;
            // SAFETY: single-threaded child process; querying whether `raw` was closed by Drop.
            assert_eq!(unsafe { GetHandleInformation(raw, &mut flags) }, 0);
            return;
        }
        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = TempDir(std::env::temp_dir().join(format!(
            "leonida-profile-closed-stderr-{}-{nanos}",
            std::process::id(),
        )));
        std::fs::create_dir_all(&dir.0).expect("create temp dir");
        let exe = std::env::current_exe().expect("current test executable");
        let mut child = std::process::Command::new(exe)
            .env(CHILD_DIR_ENV, &dir.0)
            .args([
                "--exact",
                "profile::tests::profile_writes_file_and_closes_handles_when_stderr_pipe_is_closed",
                "--nocapture",
            ])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn closed-stderr child");
        drop(child.stderr.take());
        drop(child.stdin.take());
        let output = child.wait_with_output().expect("wait for child");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "profile failed on closed stderr (status={:?}, stdout={stdout})",
            output.status,
        );
        let written = std::fs::read_to_string(dir.0.join("profile.txt")).expect("profile.txt");
        assert!(written.contains("rounds "), "{written:?}");
    }
}

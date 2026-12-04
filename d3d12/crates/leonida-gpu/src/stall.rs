//! A freeze report for release builds (on unless `LEONIDA_STALL_REPORT=0`: a sleeping thread and one store a frame).
//! When frames had been shown and none has come for [`STALL_SECS`] seconds, it logs once which of the process's
//! threads used the CPU over [`SAMPLE_MS`] milliseconds, by name: a thread spinning names itself, and none busy says
//! every thread waits on another (a deadlock or a wait on the card). A picture that froze for good left no line in
//! the log after it but the timers', and nothing told the two apart. The diagnostics build's timeline
//! (its stall mode) says more.
//!
//! Ported from the Darner fork (tyr0nsur/Darner, GPL-3.0-or-later as this tree): `stall.rs` of `98412e7`, on by
//! default since `1e521f0`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Seconds without a frame shown before the report.
const STALL_SECS: u64 = 15;
/// How long threads' CPU time is sampled over.
const SAMPLE_MS: u64 = 3000;

/// Milliseconds since [`START`] at the last frame shown; 0 before the first.
static LAST: AtomicU64 = AtomicU64::new(0);
/// A report was made for the stall going on now.
static REPORTED: AtomicBool = AtomicBool::new(false);
static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_STALL_REPORT").is_none_or(|v| v != "0"))
}

/// A frame was shown: the clock starts again, and the first one starts the watch.
pub(crate) fn presented() {
    if !on() {
        return;
    }
    let start = *START.get_or_init(|| {
        // The clock is read before the watcher starts and handed to it: `OnceLock::get` does not wait for an
        // initialisation under way, so a watcher that asked for `START` itself could find it empty and end.
        let start = Instant::now();
        let _ = std::thread::Builder::new()
            .name("leonida stall report".into())
            .spawn(move || watch(start));
        start
    });
    LAST.store((start.elapsed().as_millis() as u64).max(1), Relaxed);
    if REPORTED.swap(false, Relaxed) {
        tracing::info!("frames shown again after the stall reported above");
    }
}

/// Whether `now_ms` is a stall after a last frame at `last_ms` (0: none yet).
fn stalled(last_ms: u64, now_ms: u64) -> bool {
    last_ms != 0 && now_ms.saturating_sub(last_ms) >= STALL_SECS * 1000
}

fn watch(start: Instant) {
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let last = LAST.load(Relaxed);
        if REPORTED.load(Relaxed) || !stalled(last, start.elapsed().as_millis() as u64) {
            continue;
        }
        let before = threads();
        std::thread::sleep(Duration::from_millis(SAMPLE_MS));
        // Frames came back while sampling: no stall to tell of.
        if LAST.load(Relaxed) != last {
            continue;
        }
        let after = threads();
        // (And again: a frame that came while the threads were looked at is no stall.)
        if LAST.load(Relaxed) != last {
            continue;
        }
        REPORTED.store(true, Relaxed);
        report(start.elapsed().as_millis() as u64 - last, &before, &after);
    }
}

/// One thread: its id, its name (the description it was given, or none) and its CPU time
/// (kernel plus user) in 100 ns units.
struct Thread {
    id: u32,
    name: String,
    cpu: u64,
}

/// The CPU time each thread used between `before` and `after`, busiest first: `(id, name, ms)`.
fn busy(before: &[Thread], after: &[Thread]) -> Vec<(u32, String, u64)> {
    let mut out: Vec<(u32, String, u64)> = after
        .iter()
        .filter_map(|t| {
            let was = before.iter().find(|b| b.id == t.id).map_or(0, |b| b.cpu);
            let ms = t.cpu.saturating_sub(was) / 10_000;
            (ms > 0).then(|| (t.id, t.name.clone(), ms))
        })
        .collect();
    out.sort_by_key(|&(_, _, ms)| std::cmp::Reverse(ms));
    out
}

fn report(since_ms: u64, before: &[Thread], after: &[Thread]) {
    let busy = busy(before, after);
    let total: u64 = busy.iter().map(|b| b.2).sum();
    let named: Vec<String> = busy
        .iter()
        .take(8)
        .map(|(id, name, ms)| {
            format!(
                "{} ({id}) {ms} ms",
                if name.is_empty() { "unnamed" } else { name }
            )
        })
        .collect();
    tracing::warn!(
        "no frame shown for {:.1} s: over {:.1} s the process's {} threads used {} ms of CPU; the busiest: [{}] \
         (one thread near {} ms spins; none busy: every thread waits; LEONIDA_STALL_REPORT=0 turns this off)",
        since_ms as f64 / 1000.0,
        SAMPLE_MS as f64 / 1000.0,
        after.len(),
        total,
        named.join(", "),
        SAMPLE_MS
    );
}

fn threads() -> Vec<Thread> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, INVALID_HANDLE_VALUE, LocalFree};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, GetThreadDescription, GetThreadTimes, OpenThread,
        THREAD_QUERY_LIMITED_INFORMATION,
    };
    let mut out = Vec::new();
    // SAFETY: a snapshot of our own, walked with a sized entry; handles opened here are closed,
    // names freed as asked.
    unsafe {
        let own = GetCurrentProcessId();
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return out;
        }
        let mut entry = THREADENTRY32 {
            dwSize: size_of::<THREADENTRY32>() as u32,
            ..Default::default()
        };
        let mut more = Thread32First(snapshot, &mut entry) != 0;
        while more {
            if entry.th32OwnerProcessID == own {
                let thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, entry.th32ThreadID);
                if !thread.is_null() {
                    let mut name = String::new();
                    let mut text = std::ptr::null_mut();
                    if GetThreadDescription(thread, &mut text) >= 0 && !text.is_null() {
                        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
                        name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
                        LocalFree(text.cast());
                    }
                    let zero = FILETIME {
                        dwLowDateTime: 0,
                        dwHighDateTime: 0,
                    };
                    let (mut made, mut ended, mut kernel, mut user) = (zero, zero, zero, zero);
                    let ft = |f: FILETIME| {
                        (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime)
                    };
                    if GetThreadTimes(thread, &mut made, &mut ended, &mut kernel, &mut user) != 0 {
                        out.push(Thread {
                            id: entry.th32ThreadID,
                            name,
                            cpu: ft(kernel) + ft(user),
                        });
                    }
                    CloseHandle(thread);
                }
            }
            more = Thread32Next(snapshot, &mut entry) != 0;
        }
        CloseHandle(snapshot);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stall_needs_a_frame_before_it() {
        assert!(!stalled(0, 60_000));
        assert!(!stalled(10_000, 24_999));
        assert!(stalled(10_000, 25_000));
    }

    #[test]
    fn the_busiest_thread_comes_first() {
        let t = |id, cpu| Thread {
            id,
            name: format!("t{id}"),
            cpu,
        };
        let before = [t(1, 0), t(2, 10_000_000), t(3, 5)];
        let after = [t(1, 30_000_000), t(2, 10_000_000), t(3, 5), t(4, 20_000)];
        let b = busy(&before, &after);
        assert_eq!(
            b.iter().map(|x| (x.0, x.2)).collect::<Vec<_>>(),
            [(1, 3000), (4, 2)]
        );
    }
}

//! Upload and shared buffers made ([`super::Host::upload_buffer`],
//! [`super::Host::shared_buffer`]), by the line of the source that asked for
//! each, its size and the thread that made it, with the time the making took
//! (diagnostics). Every frame-rate line says how many were made a second and
//! the milliseconds that took, by size and by thread; every 30th the lines of
//! the source that asked for the most since the start.
//!
//! A buffer of its own is a committed resource, made resident and mapped (a
//! shared one also waited for until the card has it, [`super::mapped`]); one
//! from a block ([`crate::pool::small_buffer`]) is one placement and one
//! mapping. Both are counted, apart.

use std::cell::Cell;
use std::collections::HashMap;
use std::panic::Location;
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

/// Buffers in the upload heap (write-combined for the CPU).
pub(crate) const UPLOAD: usize = 0;
/// Buffers in the PC's memory that the CPU maps write-back and shaders write.
pub(crate) const SHARED: usize = 1;
const KINDS: [&str; 2] = ["upload", "shared"];

/// The size classes, by their largest size.
const CLASSES: [u64; 6] = [64 << 10, 256 << 10, 1 << 20, 4 << 20, 16 << 20, u64::MAX];

fn class(size: u64) -> usize {
    CLASSES.iter().position(|&c| size <= c).unwrap_or(CLASSES.len() - 1)
}

thread_local! {
    /// This thread's place in [`Stats::threads`] (plain data, no destructor).
    static WHO: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// One line of the source, since the start.
#[derive(Default)]
struct Site {
    made: u64,
    us: u64,
    smallest: u64,
    largest: u64,
    pooled: u64,
}

#[derive(Default)]
struct Stats {
    /// Thread names, by [`WHO`] (those the title made have none).
    threads: Vec<String>,
    /// Since the last line, by kind and by whether it came from a block:
    /// buffers and microseconds.
    made: [[[u64; 2]; 2]; 2],
    /// Since the last line, by kind and size class.
    classes: [[u64; CLASSES.len()]; 2],
    /// Since the last line, by thread and kind: buffers and microseconds.
    threads_made: HashMap<(usize, usize), [u64; 2]>,
    /// Since the start, by kind, file and line.
    sites: HashMap<(usize, &'static str, u32), Site>,
    since: Option<Instant>,
    lines: u64,
}

static STATS: LazyLock<Mutex<Stats>> = LazyLock::new(Default::default);

/// A thread's name as the lines group it: without a number at its end.
fn thread_name() -> String {
    match std::thread::current().name() {
        Some(name) => name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '-').to_owned(),
        None => "title threads".to_owned(),
    }
}

/// A buffer of `kind` and `size` bytes was made since `began`, for the line
/// of the source `at`; `pooled`: from a block.
pub(crate) fn made(kind: usize, size: u64, pooled: bool, began: Instant, at: &'static Location<'static>) {
    if super::compact_frame_log() {
        return;
    }
    let us = began.elapsed().as_micros() as u64;
    let who = WHO.with(Cell::get);
    let name = (who == usize::MAX).then(thread_name);
    let mut s = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let who = match name {
        None => who,
        Some(name) => {
            let i = s.threads.iter().position(|t| *t == name).unwrap_or_else(|| {
                s.threads.push(name);
                s.threads.len() - 1
            });
            WHO.with(|w| w.set(i));
            i
        }
    };
    let made = &mut s.made[kind][usize::from(pooled)];
    made[0] += 1;
    made[1] += us;
    s.classes[kind][class(size)] += 1;
    let t = s.threads_made.entry((who, kind)).or_default();
    t[0] += 1;
    t[1] += us;
    let site = s.sites.entry((kind, at.file(), at.line())).or_default();
    if site.made == 0 || size < site.smallest {
        site.smallest = size;
    }
    site.largest = site.largest.max(size);
    site.made += 1;
    site.us += us;
    site.pooled += u64::from(pooled);
}

/// A file of the source as the lines name it: from `src` on, with `/`.
fn short(file: &str) -> String {
    let file = file.replace('\\', "/");
    match file.rfind("/src/") {
        Some(at) => file[at + 5..].to_owned(),
        None => file,
    }
}

fn size(bytes: u64) -> String {
    if bytes >= 1 << 20 {
        format!("{:.1} MiB", bytes as f64 / (1 << 20) as f64)
    } else if bytes >= 1 << 10 {
        format!("{:.0} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

/// The frame-rate lines' part: a second's worth since the last one, and every
/// 30th time the lines of the source that asked for the most.
pub(crate) fn line() {
    let mut s = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let Some(since) = s.since.replace(now) else { return };
    let secs = now.duration_since(since).as_secs_f64().max(1e-3);
    let made = std::mem::take(&mut s.made);
    let classes = std::mem::take(&mut s.classes);
    let threads_made = std::mem::take(&mut s.threads_made);
    s.lines += 1;
    if made.iter().flatten().any(|m| m[0] > 0) {
        let rate = |n: u64| n as f64 / secs;
        let kinds: Vec<String> = (0..2)
            .map(|k| {
                let [own, pooled] = made[k];
                format!(
                    "{} {:.1} in {:.2} ms (of them {:.1} from blocks in {:.2} ms)",
                    KINDS[k],
                    rate(own[0] + pooled[0]),
                    rate(own[1] + pooled[1]) / 1000.0,
                    rate(pooled[0]),
                    rate(pooled[1]) / 1000.0
                )
            })
            .collect();
        let sizes: Vec<String> = (0..2)
            .map(|k| format!("{} {}", KINDS[k], classes[k].iter().map(|&n| format!("{:.1}", rate(n))).collect::<Vec<_>>().join("/")))
            .collect();
        let mut by_thread: Vec<((usize, usize), [u64; 2])> = threads_made.into_iter().collect();
        by_thread.sort_by_key(|t| std::cmp::Reverse(t.1[1]));
        let threads: Vec<String> = by_thread
            .iter()
            .take(6)
            .map(|&((who, kind), [n, us])| {
                format!(
                    "{} {} {:.1} in {:.2} ms",
                    s.threads.get(who).map_or("?", String::as_str),
                    KINDS[kind],
                    rate(n),
                    rate(us) / 1000.0
                )
            })
            .collect();
        tracing::info!(
            "upload and shared buffers made a second: {}; by size (to 64 KiB/256 KiB/1 MiB/4 MiB/16 MiB/more): {}; by thread: {} \
             (LEONIDA_SMALL_BUFFER_POOL, now {}: those of up to 4 MiB from blocks)",
            kinds.join(", "),
            sizes.join(", "),
            threads.join(", "),
            if crate::pool::small::on() { "on" } else { "off" }
        );
    }
    if s.lines.is_multiple_of(30) && !s.sites.is_empty() {
        let mut sites: Vec<(&(usize, &'static str, u32), &Site)> = s.sites.iter().collect();
        sites.sort_by_key(|(_, site)| std::cmp::Reverse(site.us));
        let total: u64 = s.sites.values().map(|site| site.made).sum();
        let total_us: u64 = s.sites.values().map(|site| site.us).sum();
        let named: Vec<String> = sites
            .iter()
            .take(16)
            .map(|((kind, file, line), site)| {
                let (kind, line) = (*kind, *line);
                format!(
                    "{}:{line} {} {} in {:.0} ms, {}..{}, {} from blocks",
                    short(file),
                    KINDS[kind],
                    site.made,
                    site.us as f64 / 1000.0,
                    size(site.smallest),
                    size(site.largest),
                    site.pooled
                )
            })
            .collect();
        tracing::info!(
            "upload and shared buffers made since the start: {total} in {:.0} ms; by the line of the source that asked, the {} that took longest of {}: {}",
            total_us as f64 / 1000.0,
            named.len(),
            s.sites.len(),
            named.join("; ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_sizes_fall_in_their_classes() {
        assert_eq!(class(1), 0);
        assert_eq!(class(64 << 10), 0);
        assert_eq!(class((64 << 10) + 1), 1);
        assert_eq!(class(4 << 20), 3);
        assert_eq!(class((16 << 20) + 1), 5);
        assert_eq!(size(256), "256 B");
        assert_eq!(size(4 << 20), "4.0 MiB");
    }
}

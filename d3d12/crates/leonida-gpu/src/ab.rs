//! Diagnostics: switches that change while the title runs, so that one run
//! measures both sides in the same scene. `LEONIDA_AB=<seconds>,<switch>[,<switch>..]`:
//! every so many seconds, at a present, the next phase begins; switch number
//! n is on in the phases whose number has bit n, so that all combinations
//! come one after another, again and again. Each phase's frame times are
//! logged at its end (the frames of its first second left out). A switch
//! named here does not go by its own variable any more.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

struct Asked {
    seconds: f64,
    switches: Vec<String>,
}

fn parse(text: &str) -> Option<Asked> {
    let mut parts = text.split(',').map(str::trim);
    let seconds = parts.next()?.parse::<f64>().ok().filter(|s| s.is_finite() && *s > 1.0)?;
    let switches: Vec<String> = parts.filter(|s| !s.is_empty()).map(str::to_string).collect();
    (!switches.is_empty() && switches.len() <= 8).then_some(Asked { seconds, switches })
}

fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED.get_or_init(|| parse(&std::env::var("LEONIDA_AB").ok()?)).as_ref()
}

/// The switches that are on now, a bit each.
static BITS: AtomicU32 = AtomicU32::new(0);

/// Whether `switch` is on now, if it is one of those that change.
pub(crate) fn pick(switch: &str) -> Option<bool> {
    bit(switch).map(on)
}

/// The number of `switch` among those that change.
pub(crate) fn bit(switch: &str) -> Option<u32> {
    Some(asked()?.switches.iter().position(|s| s == switch)? as u32)
}

/// Whether `LEONIDA_AB` is on (the CPU counters only add up then).
pub(crate) fn active() -> bool {
    asked().is_some()
}

/// The CPU counters a phase reports, as they are now: list calls (ns), tables asked, searching
/// (ns), submitting threads' user and kernel time (us). Reuses `copystat`'s counters.
fn cpu_totals() -> [u64; 5] {
    use crate::copystat::{C, submit_cpu_us, total};
    let [user, kernel] = submit_cpu_us();
    [total(C::RecordNs), total(C::DynamicAsked), total(C::DynamicNs), user, kernel]
}

/// The phase's CPU block per frame of `frames`: `cpu: list_calls=..ms tables=.. search=..ms
/// submit_user=..ms submit_kernel=..ms` (`scripts/ab_cpu.py` reads it).
fn cpu_line(from: &[u64; 5], to: &[u64; 5], frames: usize) -> String {
    let n = frames.max(1) as f64;
    let d = |i: usize| to[i].saturating_sub(from[i]) as f64 / n;
    format!(
        "cpu: list_calls={:.3}ms tables={:.2} search={:.3}ms submit_user={:.3}ms submit_kernel={:.3}ms",
        d(0) / 1e6,
        d(1),
        d(2) / 1e6,
        d(3) / 1e3,
        d(4) / 1e3
    )
}

/// The phase's tail, `frames` sorted: `tail: p99=..ms max=..ms over100=N` (the frames over 100 ms),
/// for the spikes the mean hides (`scripts/ab_cpu.py` reads it).
fn tail_line(frames: &[f32]) -> String {
    let Some(&max) = frames.last() else {
        return "tail: p99=0.0ms max=0.0ms over100=0".to_owned();
    };
    let p99 = frames[(frames.len() * 99 / 100).min(frames.len() - 1)];
    let over = frames.iter().filter(|f| **f > 100.0).count();
    format!("tail: p99={p99:.1}ms max={max:.1}ms over100={over}")
}

/// Whether the switch of that number is on now.
pub(crate) fn on(bit: u32) -> bool {
    BITS.load(Relaxed) >> bit & 1 != 0
}

/// What the run has seen of the phase under way.
struct Phase {
    started: std::time::Instant,
    number: u64,
    began: std::time::Instant,
    last: std::time::Instant,
    drawn: u64,
    frames: Vec<f32>,
    draws: u64,
    /// When the host last handed a frame over to be shown ([`shown`]), and the intervals between
    /// those of the phase, in order (ms).
    shown_last: Option<std::time::Instant>,
    shown: Vec<f32>,
    /// Leonida: the card's idle microseconds so far (`crate::host::CARD_IDLE_TOTAL_US`) when the
    /// phase's frames began to count (its second second), for its card idle and busy time a frame;
    /// and the submitting thread's worked microseconds then (`crate::host::worked`).
    idle_from: Option<u64>,
    worked_from: Option<u64>,
    /// The frame lines' counters ([`snapshot`]) when the phase's frames began to count.
    counters_from: Option<Vec<u64>>,
    /// [`cpu_totals`] then.
    cpu_from: Option<[u64; 5]>,
}

static PHASE: Mutex<Option<Phase>> = Mutex::new(None);

/// What of the running totals `total` came since the last take of `taken` (the frame lines'). The
/// totals are never reset, so that a phase reads them too ([`snapshot`]); two takers at once never
/// count the same amount twice.
pub(crate) fn take<const N: usize>(total: &[AtomicU64; N], taken: &[AtomicU64; N]) -> [u64; N] {
    std::array::from_fn(|i| {
        let now = total[i].load(Relaxed);
        now.saturating_sub(taken[i].fetch_max(now, Relaxed))
    })
}

/// The running totals as they are now.
pub(crate) fn load<const N: usize>(total: &[AtomicU64; N]) -> [u64; N] {
    std::array::from_fn(|i| total[i].load(Relaxed))
}

/// The frame lines' counters a phase reports, in the order of [`names`]: asking about title memory
/// (`crate::watch::ask_totals`), the title's faults (`crate::watch::fault_totals`) and the
/// submitting thread's preparing (`crate::host::split_totals`).
fn snapshot() -> Vec<u64> {
    let mut all = Vec::new();
    all.extend(crate::watch::ask_totals());
    all.extend(crate::watch::fault_totals());
    all.extend(crate::host::split_totals());
    all
}

/// Their names: those ending in `_ns` are nanoseconds.
fn names() -> Vec<&'static str> {
    crate::watch::ASK_NAMES.iter().chain(&crate::watch::FAULT_NAMES).chain(&crate::host::SPLIT_NAMES).copied().collect()
}

/// A phase's counters line: each counter that moved between the snapshots `from` and `to`, per
/// frame of `frames`, nanoseconds as ms.
fn counters_line(names: &[&str], from: &[u64], to: &[u64], frames: usize) -> String {
    let frames = frames.max(1) as f64;
    let moved: Vec<String> = names
        .iter()
        .zip(from.iter().zip(to))
        .filter_map(|(name, (a, b))| {
            let n = b.saturating_sub(*a) as f64 / frames;
            (n > 0.0).then(|| match name.strip_suffix("_ns") {
                Some(stem) => format!("{stem}_ms={:.3}", n / 1e6),
                None => format!("{name}={n:.2}"),
            })
        })
        .collect();
    if moved.is_empty() { "none moved".to_owned() } else { moved.join(" ") }
}

/// The frames' mean, median and nine tenths.
fn summary(frames: &mut [f32]) -> (f32, f32, f32) {
    if frames.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = frames.iter().sum::<f32>() / frames.len() as f32;
    frames.sort_by(f32::total_cmp);
    (mean, frames[frames.len() / 2], frames[frames.len() * 9 / 10])
}

/// Intervals in order: the mean change from one to the next (jitter) and their spread (standard
/// deviation), ms.
fn jitter(intervals: &[f32]) -> (f32, f32) {
    if intervals.len() < 2 {
        return (0.0, 0.0);
    }
    let n = intervals.len() as f32;
    let jitter = intervals.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f32>() / (n - 1.0);
    let mean = intervals.iter().sum::<f32>() / n;
    let spread = (intervals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n).sqrt();
    (jitter, spread)
}

/// The host hands a frame over to be shown (right before its present, on the presenting
/// thread): the intervals between these are what the phase's line says of how evenly frames come.
pub(crate) fn shown() {
    if asked().is_none() {
        return;
    }
    let now = std::time::Instant::now();
    let mut phase = PHASE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(p) = phase.as_mut() else { return };
    if let Some(last) = p.shown_last
        && (now - p.began).as_secs_f64() > 1.0
    {
        p.shown.push((now - last).as_secs_f32() * 1000.0);
    }
    p.shown_last = Some(now);
}

/// The title's present ends on this thread. `change`: called when another
/// phase begins, before any switch changes, with what `switch` is and what it
/// will be.
pub(crate) fn presented(change: impl Fn(&str, bool, bool)) {
    let Some(asked) = asked() else {
        return;
    };
    let now = std::time::Instant::now();
    let drawn = crate::draw::drawn();
    let mut phase = PHASE.lock().unwrap_or_else(|e| e.into_inner());
    let p = phase.get_or_insert_with(|| Phase {
        started: now,
        number: 0,
        began: now,
        last: now,
        drawn,
        frames: Vec::new(),
        draws: 0,
        shown_last: None,
        shown: Vec::new(),
        idle_from: None,
        worked_from: None,
        counters_from: None,
        cpu_from: None,
    });
    if (now - p.began).as_secs_f64() > 1.0 {
        p.frames.push((now - p.last).as_secs_f32() * 1000.0);
        p.draws += drawn.saturating_sub(p.drawn);
        // (From the end of the frame before the first counted one: the counted frames' span.)
        p.idle_from.get_or_insert(crate::host::CARD_IDLE_TOTAL_US.load(Relaxed));
        p.worked_from.get_or_insert_with(crate::host::worked);
        p.counters_from.get_or_insert_with(snapshot);
        p.cpu_from.get_or_insert_with(cpu_totals);
    }
    (p.last, p.drawn) = (now, drawn);
    let number = ((now - p.started).as_secs_f64() / asked.seconds) as u64;
    if number == p.number {
        return;
    }
    let bits = |number: u64| (number % (1 << asked.switches.len())) as u32;
    let (was, will) = (bits(p.number), bits(number));
    let (title_jitter, title_spread) = jitter(&p.frames);
    let (shown_jitter, shown_spread) = jitter(&p.shown);
    let shown_mean = p.shown.iter().sum::<f32>() / p.shown.len().max(1) as f32;
    let (mean, median, most) = summary(&mut p.frames);
    // The card's idle time a frame over the counted frames, and what is left of their mean.
    let idle = p.idle_from.map_or(0.0, |from| {
        crate::host::CARD_IDLE_TOTAL_US.load(Relaxed).saturating_sub(from) as f32 / 1e3 / p.frames.len().max(1) as f32
    });
    let worked = p.worked_from.map_or(0.0, |from| {
        crate::host::worked().saturating_sub(from) as f32 / 1e3 / p.frames.len().max(1) as f32
    });
    let cpu = p.cpu_from.take().map_or_else(String::new, |from| format!("; {}", cpu_line(&from, &cpu_totals(), p.frames.len())));
    let tail = tail_line(&p.frames);
    let on: Vec<&str> = asked.switches.iter().enumerate().filter(|(n, _)| was >> n & 1 != 0).map(|(_, s)| s.as_str()).collect();
    tracing::info!(
        "A/B phase {} bits {was} on [{}]: {} frames, mean {mean:.1} ms, median {median:.1}, p90 {most:.1}, {:.0} draws a frame; \
         title presents jitter {title_jitter:.1} ms spread {title_spread:.1}; host presents {} mean {shown_mean:.1} ms jitter {shown_jitter:.1} spread {shown_spread:.1}; \
         card idle {idle:.1} ms a frame, busy {:.1}; submitting thread worked {worked:.1}; {tail}{cpu}",
        p.number,
        on.join(" "),
        p.frames.len(),
        p.draws as f64 / p.frames.len().max(1) as f64,
        p.shown.len(),
        (mean - idle).max(0.0)
    );
    // Leonida: the frame lines' counters per frame over the same frames, so that what a switch
    // changes in them (protections changed, refreshes, waits) is told by arm.
    if let Some(from) = p.counters_from.take() {
        tracing::info!(
            "A/B counters phase {} bits {was}: {}",
            p.number,
            counters_line(&names(), &from, &snapshot(), p.frames.len())
        );
    }
    for (n, switch) in asked.switches.iter().enumerate() {
        change(switch, was >> n & 1 != 0, will >> n & 1 != 0);
    }
    BITS.store(will, Relaxed);
    (p.number, p.began, p.draws) = (number, now, 0);
    p.frames.clear();
    p.shown.clear();
    p.idle_from = None;
    p.worked_from = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_and_seconds_are_read_and_frames_summed_up() {
        let a = parse("10, LEONIDA_A,LEONIDA_B").unwrap();
        assert_eq!((a.seconds, a.switches), (10.0, vec!["LEONIDA_A".to_string(), "LEONIDA_B".to_string()]));
        assert!(parse("10").is_none());
        assert!(parse("x,LEONIDA_A").is_none());
        assert!(parse("0,LEONIDA_A").is_none());
        assert!(parse("inf,LEONIDA_A").is_none());
        assert!(parse("-inf,LEONIDA_A").is_none());
        assert!(parse("nan,LEONIDA_A").is_none());
        assert_eq!(summary(&mut [30.0, 10.0, 20.0]), (20.0, 20.0, 30.0));
        assert_eq!(summary(&mut []), (0.0, 0.0, 0.0));
        assert_eq!(jitter(&[70.0]), (0.0, 0.0));
        assert_eq!(jitter(&[60.0, 80.0, 60.0, 80.0]), (20.0, 10.0));
        assert_eq!(pick("LEONIDA_NONE_SUCH"), None);
    }

    #[test]
    fn the_cpu_block_has_one_exact_format_per_frame() {
        let from = [1_000_000, 10, 500_000, 2_000, 100];
        let to = [9_000_000, 50, 2_500_000, 10_000, 1_700];
        assert_eq!(
            cpu_line(&from, &to, 4),
            "cpu: list_calls=2.000ms tables=10.00 search=0.500ms submit_user=2.000ms submit_kernel=0.400ms"
        );
        assert_eq!(
            cpu_line(&to, &from, 0),
            "cpu: list_calls=0.000ms tables=0.00 search=0.000ms submit_user=0.000ms submit_kernel=0.000ms"
        );
    }

    #[test]
    fn the_tail_block_has_p99_max_and_the_frames_over_100_ms() {
        let mut frames: Vec<f32> = (1..=100).map(|n| n as f32).collect();
        assert_eq!(tail_line(&frames), "tail: p99=100.0ms max=100.0ms over100=0");
        frames.extend([130.5, 250.0]);
        assert_eq!(tail_line(&frames), "tail: p99=130.5ms max=250.0ms over100=2");
        assert_eq!(tail_line(&[]), "tail: p99=0.0ms max=0.0ms over100=0");
    }

    #[test]
    fn a_take_counts_what_came_since_the_last_one_and_the_totals_stay() {
        let total = [AtomicU64::new(0), AtomicU64::new(0)];
        let taken = [AtomicU64::new(0), AtomicU64::new(0)];
        total[0].fetch_add(5, Relaxed);
        assert_eq!(take(&total, &taken), [5, 0]);
        total[0].fetch_add(3, Relaxed);
        total[1].fetch_add(7, Relaxed);
        assert_eq!(take(&total, &taken), [3, 7]);
        assert_eq!(take(&total, &taken), [0, 0]);
        assert_eq!(load(&total), [8, 7]);
    }

    #[test]
    fn takers_at_once_count_everything_once() {
        static TOTAL: [AtomicU64; 1] = [const { AtomicU64::new(0) }; 1];
        static TAKEN: [AtomicU64; 1] = [const { AtomicU64::new(0) }; 1];
        let sum = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..10_000 {
                        TOTAL[0].fetch_add(1, Relaxed);
                        sum.fetch_add(take(&TOTAL, &TAKEN)[0], Relaxed);
                    }
                });
            }
        });
        sum.fetch_add(take(&TOTAL, &TAKEN)[0], Relaxed);
        assert_eq!(sum.load(Relaxed), 40_000);
    }

    #[test]
    fn a_phase_tells_what_moved_per_frame() {
        let listed = ["protect_ns", "blocks_read_only", "kernel_asks"];
        assert_eq!(
            counters_line(&listed, &[0, 10, 5], &[4_000_000, 30, 5], 4),
            "protect_ms=1.000 blocks_read_only=5.00"
        );
        assert_eq!(counters_line(&listed, &[1, 1, 1], &[1, 1, 1], 4), "none moved");
        assert_eq!(names().len(), snapshot().len(), "a name for each counter");
    }
}

//! Diagnostics: switches that change while the title runs, so that one run
//! measures both sides in the same scene. `LEONIDA_AB=<seconds>,<switch>[,<switch>..]`:
//! every so many seconds, at a present, the next phase begins; switch number
//! n is on in the phases whose number has bit n, so that all combinations
//! come one after another, again and again. Each phase's frame times are
//! logged at its end (the frames of its first second left out). A switch
//! named here does not go by its own variable any more.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

struct Asked {
    seconds: f64,
    switches: Vec<String>,
}

fn parse(text: &str) -> Option<Asked> {
    let mut parts = text.split(',').map(str::trim);
    let seconds = parts.next()?.parse::<f64>().ok().filter(|s| *s > 1.0)?;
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
}

static PHASE: Mutex<Option<Phase>> = Mutex::new(None);

/// The frames' mean, median and nine tenths.
fn summary(frames: &mut [f32]) -> (f32, f32, f32) {
    if frames.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mean = frames.iter().sum::<f32>() / frames.len() as f32;
    frames.sort_by(f32::total_cmp);
    (mean, frames[frames.len() / 2], frames[frames.len() * 9 / 10])
}

/// Counts real title presents within the target intervals, plus the slow tail.
/// `summary` already ordered these frame times.
fn budget(sorted: &[f32]) -> (usize, usize, f32, f32) {
    let on_time = sorted.partition_point(|&ms| ms <= 1000.0 / 30.0);
    let within_40 = sorted.partition_point(|&ms| ms <= 40.0);
    (on_time, within_40, sorted.get(sorted.len() * 99 / 100).copied().unwrap_or_default(), sorted.last().copied().unwrap_or_default())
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
    });
    if (now - p.began).as_secs_f64() > 1.0 {
        p.frames.push((now - p.last).as_secs_f32() * 1000.0);
        p.draws += drawn.saturating_sub(p.drawn);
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
    if crate::toggled!("LEONIDA_FRAME_BUDGET", default = false) {
        let (on_time, within_40, p99, worst) = budget(&p.frames);
        tracing::info!("A/B frame budget phase {} bits {was}: {on_time}/{} at 30 fps or faster, {within_40} within 40 ms, p99 {p99:.1} ms, longest {worst:.1} ms", p.number, p.frames.len());
    }
    let on: Vec<&str> = asked.switches.iter().enumerate().filter(|(n, _)| was >> n & 1 != 0).map(|(_, s)| s.as_str()).collect();
    tracing::info!(
        "A/B phase {} bits {was} on [{}]: {} frames, mean {mean:.1} ms, median {median:.1}, p90 {most:.1}, {:.0} draws a frame; \
         title presents jitter {title_jitter:.1} ms spread {title_spread:.1}; host presents {} mean {shown_mean:.1} ms jitter {shown_jitter:.1} spread {shown_spread:.1}",
        p.number,
        on.join(" "),
        p.frames.len(),
        p.draws as f64 / p.frames.len().max(1) as f64,
        p.shown.len()
    );
    for (n, switch) in asked.switches.iter().enumerate() {
        change(switch, was >> n & 1 != 0, will >> n & 1 != 0);
    }
    BITS.store(will, Relaxed);
    (p.number, p.began, p.draws) = (number, now, 0);
    p.frames.clear();
    p.shown.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_budget_counts_real_presents_at_each_limit() {
        assert_eq!(budget(&[]), (0, 0, 0.0, 0.0));
        assert_eq!(budget(&[16.0, 33.333, 33.34, 40.0, 65.0]), (2, 4, 65.0, 65.0));
    }

    #[test]
    fn switches_and_seconds_are_read_and_frames_summed_up() {
        let a = parse("10, LEONIDA_A,LEONIDA_B").unwrap();
        assert_eq!((a.seconds, a.switches), (10.0, vec!["LEONIDA_A".to_string(), "LEONIDA_B".to_string()]));
        assert!(parse("10").is_none());
        assert!(parse("x,LEONIDA_A").is_none());
        assert!(parse("0,LEONIDA_A").is_none());
        assert_eq!(summary(&mut [30.0, 10.0, 20.0]), (20.0, 20.0, 30.0));
        assert_eq!(summary(&mut []), (0.0, 0.0, 0.0));
        assert_eq!(jitter(&[70.0]), (0.0, 0.0));
        assert_eq!(jitter(&[60.0, 80.0, 60.0, 80.0]), (20.0, 10.0));
        assert_eq!(pick("LEONIDA_NONE_SUCH"), None);
    }
}

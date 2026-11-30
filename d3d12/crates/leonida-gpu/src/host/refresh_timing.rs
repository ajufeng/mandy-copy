//! Samples the front and ordinary refresh batches in a diagnostics run.
//! Work across helpers can overlap. Only the first and last task timestamps
//! divide the time actually observed by the submitting thread.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

const LOOKUP: usize = 0;
const UPDATE: usize = 1;
const TEXTURE: usize = 2;

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Front,
    Ordinary,
}

pub(super) struct Sample(Option<(Instant, Kind)>);

pub(super) struct Task<'a>(Option<&'a [AtomicU64; 3]>);

impl Task<'_> {
    fn time<T>(&self, kind: usize, work: impl FnOnce() -> T) -> T {
        let Some(totals) = self.0 else { return work() };
        let start = Instant::now();
        let result = work();
        totals[kind].fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        result
    }

    pub(super) fn lookup(&self, work: impl FnOnce() -> bool) -> bool {
        self.time(LOOKUP, work)
    }

    pub(super) fn update(&self, work: impl FnOnce()) {
        self.time(UPDATE, work);
    }

    pub(super) fn texture(&self, work: impl FnOnce()) {
        self.time(TEXTURE, work);
    }
}

struct PoolTimes {
    first: AtomicU64,
    last: AtomicU64,
    work: [AtomicU64; 3],
}

static TOTALS: std::sync::Mutex<[[u64; 8]; 2]> = std::sync::Mutex::new([[0; 8]; 2]);

impl Sample {
    pub(super) fn begin(kind: Kind) -> Self {
        #[cfg(not(feature = "diagnostics"))]
        let _ = kind;
        #[cfg(feature = "diagnostics")]
        if crate::toggled!("LEONIDA_REFRESH_TIMING", default = false) {
            // Choose independently of a flush's position within the frame.
            thread_local! { static SEED: std::cell::Cell<u32> = const { std::cell::Cell::new(0x4253) }; }
            let picked = SEED.with(|s| {
                let mut n = s.get();
                n ^= n << 13;
                n ^= n >> 17;
                n ^= n << 5;
                s.set(n);
                n & 15 == 0
            });
            if picked { return Sample(Some((Instant::now(), kind))) }
        }
        Sample(None)
    }

    pub(super) fn run(self, n: usize, work: impl Fn(usize, &Task<'_>) + Send + Sync + 'static) {
        let Some((start, kind)) = self.0 else {
            return crate::shadow::wide_each(n, move |i| work(i, &Task(None)));
        };
        let dispatched = Instant::now();
        let pool = Arc::new(PoolTimes {
            first: AtomicU64::new(u64::MAX),
            last: AtomicU64::new(0),
            work: Default::default(),
        });
        let shared = pool.clone();
        crate::shadow::wide_each(n, move |i| {
            shared.first.fetch_min(dispatched.elapsed().as_nanos() as u64, Relaxed);
            work(i, &Task(Some(&shared.work)));
            shared.last.fetch_max(dispatched.elapsed().as_nanos() as u64, Relaxed);
        });
        let returned = dispatched.elapsed().as_nanos() as u64;
        let [before, active, after] = intervals(returned, pool.first.load(Relaxed), pool.last.load(Relaxed));
        let [lookup, update, texture] = pool.work.each_ref().map(|t| t.load(Relaxed));
        let setup = (dispatched - start).as_nanos() as u64;
        let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
        for (total, value) in totals[kind as usize].iter_mut().zip([1, setup, before, active, after, lookup, update, texture]) {
            *total += value;
        }
    }
}

fn intervals(returned: u64, first: u64, last: u64) -> [u64; 3] {
    if first == u64::MAX { [returned, 0, 0] } else { [first, last - first, returned - last] }
}

#[cfg(feature = "diagnostics")]
pub(super) fn line() {
    let totals = std::mem::take(&mut *TOTALS.lock().unwrap_or_else(|e| e.into_inner()));
    for (kind, [count, setup, before, active, after, lookup, update, texture]) in ["front", "ordinary"].into_iter().zip(totals) {
        if count == 0 { continue }
        let us = |ns: u64| ns as f64 / 1e3 / count as f64;
        tracing::info!("LEONIDA_REFRESH_TIMING: {count} sampled batches, us per batch: serial setup {:.1}, dispatch to first task {:.1}, first to last {:.1}, last to return {:.1}; summed task time: dirty lookup {:.1}, update {:.1}, texture {:.1}; kind={kind}",
            us(setup), us(before), us(active), us(after), us(lookup), us(update), us(texture));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refresh_timing_partitions_elapsed_time_even_for_empty_batches() {
        assert_eq!(intervals(22, 5, 18), [5, 13, 4]);
        assert_eq!(intervals(7, u64::MAX, 0), [7, 0, 0]);
    }
}

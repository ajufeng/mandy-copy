//! Count descriptor-table constant fills that read the same bytes in a list.
//! A possible write ends a group. No title bytes or descriptors are inspected.

use super::{Step, card_steps::FillTo};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn counts(steps: &[Step]) -> [u64; 4] {
    let mut seen = HashSet::new();
    let mut result = [0; 4];
    for step in steps {
        match step {
            Step::Fill(_, src, len, Some(FillTo::Slot(heap, _, _))) => {
                result[0] += 1;
                result[1] += *len as u64;
                if !seen.insert((*heap, *src, *len)) {
                    result[2] += 1;
                    result[3] += *len as u64;
                }
            }
            Step::Fill(..) | Step::Refresh(..) | Step::Texture(..) => {}
            _ => seen.clear(),
        }
    }
    result
}

pub(super) fn record(steps: &[Step]) {
    if crate::toggled!("LEONIDA_CBV_CENSUS", default = false) {
        for (total, n) in COUNTS.iter().zip(counts(steps)) {
            total.fetch_add(n, Relaxed);
        }
    }
}

pub(super) fn line(frames: f64) {
    let [fills, bytes, repeats, repeated_bytes] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    if fills > 0.0 {
        tracing::info!("LEONIDA_CBV_CENSUS: per frame {fills:.0} descriptor fills of {bytes:.0} bytes, {repeats:.0} repeat the same range ({repeated_bytes:.0} bytes) before any possible write in their list");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_census_distinguishes_heaps_sizes_and_intervening_writes() {
        let fill = |h, i, size| Step::Fill(0, 16, size, Some(FillTo::Slot(h, i, None)));
        let steps = [fill(1, 2, 4), fill(1, 3, 4), fill(2, 4, 4), fill(1, 5, 8),
            Step::Copy(16, 32, 4), fill(1, 6, 4)];
        assert_eq!(counts(&steps), [5, 24, 1, 4]);
    }
}

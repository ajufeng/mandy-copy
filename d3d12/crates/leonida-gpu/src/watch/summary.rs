//! Upper bounds on each page's last journal write, for short refreshes.
//! A hash collision can force the ordinary journal lookup, never a clean
//! result for a newer write. The submission's coverage and copy history
//! are still checked by the caller.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

struct UpperBounds<const N: usize>([AtomicU64; N]);

impl<const N: usize> UpperBounds<N> {
    const fn new() -> Self {
        Self([const { AtomicU64::new(0) }; N])
    }

    fn note(&self, page: usize, latest: u64) {
        let bound = &self.0[page % N];
        if bound.load(Ordering::Relaxed) < latest {
            bound.fetch_max(latest, Ordering::Release);
        }
    }

    fn covered(&self, first: usize, taken: &[u64], ranged: u64) -> bool {
        taken.iter().enumerate().all(|(offset, &at)| {
            let copied = at.max(ranged);
            copied != 0 && self.0[(first + offset) % N].load(Ordering::Acquire) <= copied
        })
    }
}

static BOUNDS: UpperBounds<65536> = UpperBounds::new();

/// Keep the bounds current during both halves of a timing run.
pub(super) fn note(page: usize, latest: u64) {
    static TRACK: OnceLock<bool> = OnceLock::new();
    if *TRACK.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::ab::bit("LEONIDA_NOTE_SUMMARY").is_some() {
            return true;
        }
        crate::switch::on("LEONIDA_NOTE_SUMMARY")
    }) {
        BOUNDS.note(page, latest);
    }
}

pub(super) fn covered(first: usize, taken: &[u64], ranged: u64) -> bool {
    // For a large span, the original per-shard walk can take less time.
    if taken.len() > 64 || !crate::toggled!("LEONIDA_NOTE_SUMMARY", default = false) {
        return false;
    }
    let clean = BOUNDS.covered(first, taken, ranged);
    #[cfg(feature = "diagnostics")]
    CHECKS[usize::from(clean)].fetch_add(1, Ordering::Relaxed);
    clean
}

#[cfg(feature = "diagnostics")]
static CHECKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    let [slow, clean] = CHECKS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if slow + clean > 0.0 {
        tracing::info!("LEONIDA_NOTE_SUMMARY: per frame {clean:.0} refreshes covered by page bounds, {slow:.0} needed journal lookups");
    }
}

#[cfg(test)]
mod tests {
    use super::UpperBounds;

    #[test]
    fn note_summary_only_proves_pages_already_copied() {
        let bounds = UpperBounds::<4>::new();
        bounds.note(3, 6);
        bounds.note(4, 8);
        assert!(bounds.covered(3, &[6, 8], 0));
        assert!(!bounds.covered(3, &[7, 7], 0));
        assert!(!bounds.covered(3, &[6, 8, 0], 0));
        assert!(bounds.covered(3, &[0, 0, 0], 8));
        bounds.note(0, 10); // aliases page 4
        bounds.note(4, 7);  // an old note cannot hide a newer one
        assert!(!bounds.covered(3, &[6, 8], 0));
        assert!(!bounds.covered(0, &[9], 0));
    }
}

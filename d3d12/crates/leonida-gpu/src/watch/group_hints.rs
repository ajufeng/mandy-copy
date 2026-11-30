//! A query across reservations often fails in the same place each submission.
//! Split a recently refused group as the caller already does after a failure.
//! Only successful real queries can publish an answer. Each piece left over
//! is still asked about by the submission's ask_rest or the refresh's writes.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy, Default)]
struct Entry {
    first: usize,
    last: usize,
    splits_left: u8,
}

const SLOTS: usize = 128;
thread_local! {
    static REFUSED: [Cell<Entry>; SLOTS] = const {
        [const { Cell::new(Entry { first: 0, last: 0, splits_left: 0 }) }; SLOTS]
    };
}

impl Entry {
    fn split(&mut self, first: usize, last: usize) -> bool {
        if self.splits_left == 0 || self.first != first || self.last != last {
            return false;
        }
        self.splits_left -= 1;
        true
    }
}

static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) struct Queries {
    on: bool,
    split: u64,
    refused: u64,
}

impl Queries {
    pub(super) fn new() -> Self {
        Self { on: crate::toggled!("LEONIDA_WATCH_GROUP_HINTS", default = false), split: 0, refused: 0 }
    }

    pub(super) fn group<T>(&mut self, first: usize, last: usize, ask: impl FnOnce() -> Option<T>) -> Option<T> {
        if !self.on {
            return ask();
        }
        let index = first.wrapping_mul(31).wrapping_add(last ^ (last >> 7)) & (SLOTS - 1);
        REFUSED.with(|slots| {
            let slot = &slots[index];
            let mut entry = slot.get();
            if entry.split(first, last) {
                slot.set(entry);
                self.split += 1;
                return None;
            }
            let result = ask();
            if result.is_none() {
                slot.set(Entry { first, last, splits_left: 7 });
                self.refused += 1;
            }
            result
        })
    }
}

impl Drop for Queries {
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        for (total, n) in COUNTS.iter().zip([self.split, self.refused]) {
            if n != 0 {
                total.fetch_add(n, Relaxed);
            }
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) {
    let [split, refused] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    if split != 0 || refused != 0 {
        tracing::info!("LEONIDA_WATCH_GROUP_HINTS: {:.1} recently refused groups split without the extra kernel call per frame, {:.1} real grouped calls refused", split as f64 / frames, refused as f64 / frames);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_hint_only_splits_the_exact_refusal_and_periodically_retries() {
        let mut hints = Queries { on: true, split: 0, refused: 0 };
        assert_eq!(hints.group(13, 41, || None::<u32>), None);
        assert_eq!(hints.group(14, 41, || Some(2)), Some(2));
        assert_eq!(hints.group(13, 42, || Some(3)), Some(3));
        for _ in 0..7 {
            assert_eq!(hints.group(13, 41, || Some(4)), None);
        }
        assert_eq!(hints.group(13, 41, || Some(4)), Some(4));
        assert_eq!(hints.group(13, 41, || Some(5)), Some(5));
        assert_eq!((hints.split, hints.refused), (7, 1));
    }
}

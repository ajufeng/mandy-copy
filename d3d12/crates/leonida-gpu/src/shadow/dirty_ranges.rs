//! The CPU-side changes waiting to go to a card buffer, in their original
//! order. A completed block never changes again until the buffer is sent.

type Range = (usize, usize);
const BLOCK: usize = 128;

struct Bounds {
    first: usize,
    end: usize,
    ordered: bool,
}

impl Bounds {
    fn of(block: &[Range]) -> Self {
        let mut bounds = Self { first: usize::MAX, end: 0, ordered: true };
        for &(from, to) in block {
            bounds.ordered &= bounds.end <= from;
            bounds.first = bounds.first.min(from);
            bounds.end = bounds.end.max(to);
        }
        bounds
    }
}

#[derive(Default)]
pub(super) struct DirtyRanges {
    ranges: Vec<Range>,
    blocks: Vec<Bounds>,
}

impl DirtyRanges {
    #[cfg(test)]
    pub(super) fn from_ranges(ranges: Vec<Range>) -> Self {
        Self { ranges, blocks: Vec::new() }
    }

    pub(super) fn put(&mut self, from: usize, to: usize) {
        match self.ranges.last_mut() {
            Some(last) if from <= last.1 && to >= last.0 => {
                *last = (last.0.min(from), last.1.max(to));
            }
            _ => self.ranges.push((from, to)),
        }
    }

    pub(super) fn take(&mut self) -> Vec<Range> {
        self.blocks.clear();
        std::mem::take(&mut self.ranges)
    }

    pub(super) fn all(&self) -> &[Range] {
        &self.ranges
    }

    /// A landing must preserve bytes the CPU has changed since its fetch.
    /// Return the same complete intersecting ranges in the same order.
    pub(super) fn near(&mut self, from: usize, to: usize, indexed: bool) -> Vec<Range> {
        let overlaps = |&(a, b): &Range| a < to && b > from;
        if !indexed || self.ranges.len() <= BLOCK {
            return self.ranges.iter().copied().filter(overlaps).collect();
        }
        // A later put can extend the last range in either direction. A
        // block is immutable only once another range follows it.
        let complete = (self.ranges.len() - 1) / BLOCK;
        for i in self.blocks.len()..complete {
            self.blocks.push(Bounds::of(&self.ranges[i * BLOCK..(i + 1) * BLOCK]));
        }
        let mut out = Vec::new();
        let mut examined = 0;
        for (bounds, block) in self.blocks.iter().zip(self.ranges.chunks_exact(BLOCK)) {
            if bounds.end <= from || bounds.first >= to {
                continue;
            }
            if bounds.ordered {
                let begin = block.partition_point(|&(_, end)| end <= from);
                let count = block[begin..].partition_point(|&(start, _)| start < to);
                out.extend_from_slice(&block[begin..begin + count]);
                examined += count;
            } else {
                out.extend(block.iter().copied().filter(overlaps));
                examined += block.len();
            }
        }
        let tail = &self.ranges[complete * BLOCK..];
        out.extend(tail.iter().copied().filter(overlaps));
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            for (counter, n) in QUERIES.iter().zip([1, self.ranges.len(), examined + tail.len()]) {
                counter.fetch_add(n as u64, Relaxed);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = examined;
        out
    }
}

#[cfg(feature = "diagnostics")]
static QUERIES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
pub(super) fn line(frames: f64) {
    let [calls, total, selected] = QUERIES.each_ref().map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed));
    if calls != 0 {
        tracing::info!("dirty range index per frame: {:.1} landing queries, {:.0} ranges present, {:.0} selected for copying or individual checks",
            calls as f64 / frames, total as f64 / frames, selected as f64 / frames);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_landings_match_full_scans_while_ranges_are_added_and_drained() {
        let mut dirty = DirtyRanges::default();
        let mut original = Vec::new();
        // Three full blocks, ascending then descending then interleaved.
        for i in 0..3 * BLOCK + 1 {
            let at = match i / BLOCK {
                0 => i * 8,
                1 => (2 * BLOCK - i) * 8,
                _ => (i * 73 % BLOCK) * 8,
            };
            dirty.put(at, at + 2);
            match original.last_mut() {
                Some((a, b)) if at <= *b && at + 2 >= *a => {
                    (*a, *b) = (at.min(*a), (at + 2).max(*b));
                }
                _ => original.push((at, at + 2)),
            }
            for (from, to) in [(0, 1), (81, 91), (512, 800), (1021, 1101)] {
                let expected: Vec<_> = original.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
                assert_eq!(dirty.near(from, to, true), expected);
                assert_eq!(dirty.near(from, to, false), expected);
            }
        }
        assert_eq!(dirty.take(), original);
        assert!(dirty.near(0, usize::MAX, true).is_empty());
        for i in 0..(2 * BLOCK) {
            dirty.put(5000 + 4 * i, 5001 + 4 * i);
        }
        let end = dirty.all().last().unwrap().1;
        dirty.near(0, 4, true);
        // The final full block can still grow backwards after the first query.
        dirty.put(4, end);
        assert_eq!(dirty.near(9, 11, true), vec![(4, end)]);
    }
}

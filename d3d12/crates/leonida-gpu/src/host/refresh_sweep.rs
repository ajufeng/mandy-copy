//! Synthetic descriptor observations for the combined refresh benchmark.

use crate::draw::HeapSweepProbe;
use crate::shadow::Shadow;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

type SmallRange = (Arc<Shadow>, usize, usize);
type Update = (u32, Option<crate::host::aside::Refresh>);

const SLOTS: usize = 236_000;
const DOMAIN: usize = 975_000;
// The same sixteen interleaved parts the descriptor sweep revisits.
const PARTS: usize = 16;
const CHANGE_STRIDE: usize = 49;

struct Slot {
    number: u32,
    copy: usize,
    offset: usize,
    len: usize,
}

impl Slot {
    fn update(&self, small: &[SmallRange]) -> Update {
        let (copy, at, _) = &small[self.copy];
        let from = (*at + self.offset) as u64;
        (
            self.number,
            Some((copy.clone(), from, from + self.len as u64)),
        )
    }
}

pub(super) struct SweepFixture {
    mode: &'static str,
    native_order: bool,
    sweep: HeapSweepProbe,
    slots: Vec<Slot>,
    order: HashMap<usize, usize>,
}

impl SweepFixture {
    pub(super) fn from_env(small: &[SmallRange]) -> Option<Self> {
        let (mode, indexed) = match std::env::var("LEONIDA_BENCH_HEAP_SWEEP").as_deref() {
            Err(std::env::VarError::NotPresent) => return None,
            Ok("legacy") => ("legacy", false),
            Ok("indexed") => ("indexed", true),
            _ => panic!("LEONIDA_BENCH_HEAP_SWEEP must be legacy or indexed"),
        };
        let native_order = match std::env::var("LEONIDA_BENCH_SWEEP_ORDER").as_deref() {
            Err(std::env::VarError::NotPresent) => false,
            Ok("native") => true,
            _ => panic!("LEONIDA_BENCH_SWEEP_ORDER must be native or unset"),
        };
        assert_eq!(small.len(), 4_400);
        let copies = small.len();
        let slots: Vec<_> = (0..SLOTS)
            .map(|i| {
                let number = (i * DOMAIN / SLOTS) as u32;
                // Each copy keeps the endpoints of the original refresh
                // range through two stable anchors. The other records can
                // be rewritten or moved between copies.
                let (copy, offset, len) = if i < 2 * copies {
                    let copy = i % copies;
                    let len = small[copy].2;
                    let half = len / 2;
                    if i < copies {
                        (copy, 0, half)
                    } else {
                        (copy, half, len - half)
                    }
                } else {
                    let copy = (i * 31337 ^ (i >> 4)) % copies;
                    let (offset, len) = interior(small[copy].2, i, 0);
                    (copy, offset, len)
                };
                Slot {
                    number,
                    copy,
                    offset,
                    len,
                }
            })
            .collect();
        let order: HashMap<_, _> = small
            .iter()
            .enumerate()
            .map(|(n, (copy, _, _))| (Arc::as_ptr(copy) as usize, n))
            .collect();
        assert_eq!(order.len(), copies);
        let mut fixture = Self {
            mode,
            native_order,
            sweep: HeapSweepProbe::new(indexed),
            slots,
            order,
        };
        let seeded = fixture
            .sweep
            .pass(None, fixture.slots.iter().map(|slot| slot.update(small)));
        fixture.check_and_order(seeded, small);
        Some(fixture)
    }

    pub(super) fn mode(&self) -> &'static str {
        self.mode
    }

    pub(super) fn order_name(&self) -> &'static str {
        if self.native_order {
            "native"
        } else {
            "canonical"
        }
    }

    pub(super) fn frame(
        &mut self,
        frame: usize,
        small: &[SmallRange],
    ) -> (Vec<SmallRange>, f64, usize) {
        let part = frame % PARTS;
        let mut updates = Vec::with_capacity(SLOTS / PARTS + SLOTS / CHANGE_STRIDE);
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let due = slot.number as usize % PARTS == part;
            let written = (i + frame).is_multiple_of(CHANGE_STRIDE);
            if !due && !written {
                continue;
            }
            if written && i >= 2 * small.len() {
                if (i / CHANGE_STRIDE + frame).is_multiple_of(8) {
                    slot.copy = (slot.copy + i % 17 + 1) % small.len();
                }
                (slot.offset, slot.len) = interior(small[slot.copy].2, i, frame + 1);
            }
            updates.push(slot.update(small));
        }
        let visits = updates.len();
        let started = Instant::now();
        let refreshes = self.sweep.pass(Some(part as u32), updates);
        let sweep_ms = started.elapsed().as_secs_f64() * 1e3;
        (self.check_and_order(refreshes, small), sweep_ms, visits)
    }

    fn check_and_order(
        &self,
        refreshes: Vec<crate::host::aside::Refresh>,
        small: &[SmallRange],
    ) -> Vec<SmallRange> {
        assert_eq!(refreshes.len(), small.len());
        let checked = refreshes.into_iter().map(|(copy, from, to)| {
            let index = self.order[&(Arc::as_ptr(&copy) as usize)];
            let (original, at, len) = &small[index];
            assert!(Arc::ptr_eq(original, &copy));
            assert_eq!(
                (from, to),
                (*at as u64, (*at + *len) as u64),
                "copy {index}"
            );
            (index, (copy, from as usize, (to - from) as usize))
        });
        if self.native_order {
            let mut seen = vec![false; small.len()];
            return checked
                .map(|(index, range)| {
                    assert!(
                        !std::mem::replace(&mut seen[index], true),
                        "duplicate copy {index}"
                    );
                    range
                })
                .collect();
        }

        // Preserve the original submission's three flush groups in
        // canonical mode. Native mode retains the backend's emitted order.
        let mut ordered = vec![None; small.len()];
        for (index, range) in checked {
            assert!(
                ordered[index].replace(range).is_none(),
                "duplicate copy {index}"
            );
        }
        ordered.into_iter().map(Option::unwrap).collect()
    }
}

fn interior(len: usize, slot: usize, frame: usize) -> (usize, usize) {
    let offset = 4096 + (slot * 31 + frame * 17) % (len / 2 - 4096);
    let length = 1 + (slot * 7 + frame * 73) % (len - offset - 1);
    (offset, length)
}

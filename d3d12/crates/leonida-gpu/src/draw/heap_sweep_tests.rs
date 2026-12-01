use super::{PARTS, Span, SweepState, copy_key};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::mem::{size_of, size_of_val};
use std::sync::Arc;
use std::time::{Duration, Instant};

type Update = (u32, Option<Span<u32>>);

fn pass(
    sweep: &mut SweepState<u32>,
    operations: impl IntoIterator<Item = Update>,
) -> (u32, Vec<Span<u32>>) {
    for (slot, range) in operations {
        sweep.set(slot, range);
    }
    let snapshot = sweep.snapshot();
    let (copies, views) = snapshot.counts();
    let mut refreshes = Vec::with_capacity(copies);
    snapshot.for_each(|span| refreshes.push(span.clone()));
    assert_eq!(refreshes.len(), copies);
    (views, refreshes)
}

fn ordered(sweep: (u32, Vec<Span<u32>>)) -> (u32, Vec<(usize, u64, u64)>) {
    let mut spans: Vec<_> = sweep
        .1
        .iter()
        .map(|(copy, low, high)| (copy_key(copy), *low, *high))
        .collect();
    spans.sort_unstable();
    (sweep.0, spans)
}

fn oracle(slots: &BTreeMap<u32, Span<u32>>) -> (u32, Vec<(usize, u64, u64)>) {
    let mut joined = BTreeMap::new();
    for (copy, low, high) in slots.values() {
        let span = joined.entry(copy_key(copy)).or_insert((*low, *high));
        (span.0, span.1) = (span.0.min(*low), span.1.max(*high));
    }
    (
        slots.len() as u32,
        joined
            .into_iter()
            .map(|(key, (low, high))| (key, low, high))
            .collect(),
    )
}

#[test]
fn index_turns_preserve_changed_revisited_and_absent_slots() {
    let a = std::sync::Arc::new(1);
    let b = std::sync::Arc::new(2);
    let mut sweep = SweepState::new(false);
    let mut expected = BTreeMap::new();
    for slot in 0..130u32 {
        let span = (if slot % 3 == 0 { b.clone() } else { a.clone() }, u64::from(slot), u64::from(slot + 30));
        sweep.set(slot, Some(span.clone()));
        expected.insert(slot, span);
    }
    for indexed in [true, false, true, false] {
        let part = if indexed { 0 } else { 7 };
        sweep.forget_part(part);
        expected.retain(|slot, _| slot % super::PARTS as u32 != part);
        let new = (b.clone(), 2048, 4096);
        sweep.set(part, Some(new.clone()));
        expected.insert(part, new);
        sweep.change_backend(indexed);
        assert_eq!(ordered(pass(&mut sweep, std::iter::empty())), oracle(&expected));
    }
}

#[test]
fn indexed_sweep_selector_preserves_legacy_overrides() {
    use super::indexed_sweep_allowed;

    let should_not_check = || panic!("disabled index must skip compatibility checks");
    // An A/B script does not request the distinct fixed index scalar.
    assert!(!indexed_sweep_allowed(
        false,
        should_not_check,
        should_not_check
    ));
    assert!(indexed_sweep_allowed(true, || false, || true));
    assert!(!indexed_sweep_allowed(true, || false, || false));

    // Do not inspect the sampled phase of a legacy A/B experiment.
    assert!(!indexed_sweep_allowed(true, || true, should_not_check));
}

#[test]
#[ignore = "run in a fresh process with the sweep flags and expected backend"]
fn indexed_sweep_production_default() {
    let expected = std::env::var("LEONIDA_BENCH_EXPECT_HEAP_SWEEP")
        .expect("set LEONIDA_BENCH_EXPECT_HEAP_SWEEP to legacy or indexed");
    assert!(
        matches!(expected.as_str(), "legacy" | "indexed"),
        "unknown expected heap sweep backend {expected}"
    );
    let actual = match super::BufferSweep::default().ranges {
        SweepState::Legacy(_) => "legacy",
        SweepState::Indexed(_) => "indexed",
    };
    assert_eq!(actual, expected.as_str());
    println!("production heap sweep backend={actual}");
}

#[test]
fn indexed_sweep_matches_all_slots_during_rotations_and_recovery() {
    let copies: Vec<_> = (0..32).map(Arc::new).collect();
    let mut sweeps = [SweepState::new(false), SweepState::new(true)];
    let mut slots: BTreeMap<u32, Span<u32>> = BTreeMap::new();
    let mut state = 142u64;
    let mut random = |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 32) as usize) % n
    };
    for frame in 0..192 {
        if frame % 53 == 0 {
            slots.clear();
            for sweep in &mut sweeps {
                sweep.clear();
            }
        }
        // Some passes rotate twice before the result is taken, including
        // rereading a part whose previous reads have not been published.
        let part = frame % PARTS;
        let rotations = if frame % 7 == 0 { 2 } else { 1 };
        for _ in 0..rotations {
            slots.retain(|&slot, _| slot as usize % PARTS != part);
            for sweep in &mut sweeps {
                sweep.forget_part(part as u32);
            }
            for turn in 0..160 {
                let slot = if turn < 100 {
                    (random(120) * PARTS + part) as u32
                } else {
                    random(9000) as u32
                };
                let range = match random(5) {
                    0 => None,
                    1 => slots.get(&slot).cloned(),
                    2 => slots
                        .get(&slot)
                        .map(|(copy, low, high)| (copy.clone(), low.saturating_sub(2), high + 1)),
                    _ => {
                        let low = random(140) as u64;
                        Some((
                            copies[random(copies.len())].clone(),
                            low,
                            low + random(500) as u64,
                        ))
                    }
                };
                match &range {
                    Some(range) => {
                        slots.insert(slot, range.clone());
                    }
                    None => {
                        slots.remove(&slot);
                    }
                }
                for sweep in &mut sweeps {
                    sweep.set(slot, range.clone());
                }
            }
        }
        let expected = oracle(&slots);
        for sweep in &mut sweeps {
            assert_eq!(ordered(pass(sweep, [])), expected, "frame={frame}");
            assert_eq!(
                ordered(pass(sweep, [])),
                expected,
                "frame={frame}, unchanged"
            );
        }
    }
    slots.clear();
    for sweep in &mut sweeps {
        sweep.clear();
        assert_eq!(ordered(pass(sweep, [])), (0, Vec::new()));
    }
    assert!(copies.iter().all(|copy| Arc::strong_count(copy) == 1));
}

#[test]
fn indexed_sweep_repairs_tied_extrema_and_drops_the_last_owner() {
    let a = Arc::new(8);
    let b = Arc::new(8); // Equal data is not descriptor copy identity.
    let mut sweep = SweepState::new(true);
    let inspect =
        |s: &mut SweepState<u32>, views, spans| assert_eq!(ordered(pass(s, [])), (views, spans));
    for (slot, low, high) in [(0, 10, 67), (16, 10, 55), (32, 13, 67), (7, 11, 51)] {
        sweep.set(slot, Some((a.clone(), low, high)));
    }
    inspect(&mut sweep, 4, vec![(copy_key(&a), 10, 67)]);
    sweep.set(0, None);
    inspect(&mut sweep, 3, vec![(copy_key(&a), 10, 67)]);

    sweep.set(16, Some((a.clone(), 12, 60)));
    sweep.set(32, None);
    inspect(&mut sweep, 2, vec![(copy_key(&a), 11, 60)]);

    sweep.forget_part(0);
    sweep.set(16, Some((b.clone(), u64::MAX, u64::MAX)));
    let mut spans = vec![(copy_key(&a), 11, 51), (copy_key(&b), u64::MAX, u64::MAX)];
    spans.sort_unstable();
    inspect(&mut sweep, 2, spans);
    sweep.set(7, None);
    inspect(&mut sweep, 1, vec![(copy_key(&b), u64::MAX, u64::MAX)]);
    assert_eq!(Arc::strong_count(&a), 1);

    // A write can reuse the retired membership indices in a different part.
    sweep.set(999_999, Some((a.clone(), 0, 0)));
    sweep.forget_part(0);
    inspect(&mut sweep, 1, vec![(copy_key(&a), 0, 0)]);
    assert_eq!(Arc::strong_count(&b), 1);
    sweep.clear();
    assert_eq!(Arc::strong_count(&a), 1);
}

struct Fixture {
    name: &'static str,
    domain: usize,
    occupied: usize,
    copies: usize,
    dirty_stride: usize,
    churn: bool,
}

fn timed_frame(
    sweep: &mut SweepState<u32>,
    part: u32,
    updates: &[Update],
) -> (Duration, (u32, Vec<Span<u32>>)) {
    let started = Instant::now();
    sweep.forget_part(part);
    let output = pass(sweep, updates.iter().cloned());
    (started.elapsed(), black_box(output))
}

fn print_storage(fixture: &Fixture, legacy: &SweepState<u32>, indexed: &SweepState<u32>) {
    let SweepState::Legacy(legacy) = legacy else {
        unreachable!()
    };
    let SweepState::Indexed(indexed) = indexed else {
        unreachable!()
    };
    let (index_bytes, hash_capacity) = indexed.storage();
    let legacy_bytes =
        size_of_val(legacy) + legacy.ranges.0.capacity() * size_of::<Option<Span<u32>>>();
    let legacy_hash_capacity: usize = legacy.spans.iter().map(|h| h.capacity()).sum();
    println!(
        "{} memory: legacy arrays={legacy_bytes} B, part hash capacity={legacy_hash_capacity} entries; indexed arrays={index_bytes} B, copy hash capacity={hash_capacity} entries",
        fixture.name,
    );
}

fn time_fixture(fixture: Fixture) {
    let owners: Vec<_> = (0..fixture.copies as u32).map(Arc::new).collect();
    let mut records: Vec<Update> = (0..fixture.occupied)
        .map(|i| {
            let slot = (i * fixture.domain / fixture.occupied) as u32;
            let owner = if i < fixture.copies {
                i
            } else {
                ((i * 31337) ^ (i >> 4)) % fixture.copies
            };
            let base = (owner as u64) << 20;
            let (low, high) = if i < fixture.copies {
                (base, base + 900_000)
            } else {
                let low = base + 64 + ((i * 373) % 32_000) as u64;
                (low, low + (i % 2048) as u64)
            };
            (slot, Some((owners[owner].clone(), low, high)))
        })
        .collect();

    let mut modes = [SweepState::new(false), SweepState::new(true)];
    let [legacy, indexed] = modes.each_mut();
    let original = pass(legacy, records.iter().cloned());
    let revised = pass(indexed, records.iter().cloned());
    assert_eq!(ordered(original), ordered(revised));
    println!(
        "{}: {} addressable slots, {} live slot records, {} distinct copies",
        fixture.name, fixture.domain, fixture.occupied, fixture.copies,
    );

    // Round zero warms both modes. One measured round per partition gives a
    // full sweep rotation, with each implementation first eight times.
    for frame in 0..=PARTS {
        let part = frame % PARTS;
        let mut updates = Vec::new();
        for (i, (slot, range)) in records.iter_mut().enumerate() {
            let rotated = *slot as usize % PARTS == part;
            let anchor = fixture.churn && i < fixture.copies && (i + frame) % 4 == 0;
            if !rotated && !anchor && (i + frame) % fixture.dirty_stride != 0 {
                continue;
            }
            if anchor {
                let next = (i + frame) / 4;
                let base = (i as u64) << 20;
                *range = match next % 3 {
                    0 => None,
                    1 => Some((owners[i].clone(), base + 15_000, base + 32_000)),
                    _ => Some((owners[i].clone(), base, base + 900_000)),
                };
            }
            if rotated && range.is_none() && !anchor {
                continue; // No longer a buffer slot in the rotated part.
            }
            updates.push((*slot, range.clone()));
        }
        let mut times = [Duration::ZERO; 2];
        let mut outputs = [None, None];
        for mode in [frame % 2, 1 - frame % 2] {
            let (took, output) = timed_frame(&mut modes[mode], part as u32, black_box(&updates));
            times[mode] = took;
            outputs[mode] = Some(ordered(output));
        }
        assert_eq!(outputs[0], outputs[1], "{} frame={frame}", fixture.name);
        let (views, spans) = outputs[0].as_ref().unwrap();
        if frame != 0 {
            let bytes: u64 = spans.iter().map(|&(_, from, to)| to - from).sum();
            println!(
                "{} frame={frame:02} updates={} covered_views={views} refreshes={} bytes={bytes} legacy={:.3} ms indexed={:.3} ms",
                fixture.name,
                updates.len(),
                spans.len(),
                times[0].as_secs_f64() * 1e3,
                times[1].as_secs_f64() * 1e3,
            );
        }
    }
    print_storage(&fixture, &modes[0], &modes[1]);
}

#[test]
#[ignore = "synthetic CPU paired timings; run optimized with --ignored --nocapture"]
fn indexed_sweep_paired_bench() {
    assert!(
        super::sweep_spans(),
        "use the default legacy partition sweep"
    );
    for fixture in [
        Fixture {
            name: "sparse-high",
            domain: 975_000,
            occupied: 236_000,
            copies: 4_697,
            dirty_stride: 49,
            churn: false,
        },
        Fixture {
            name: "dense-smaller",
            domain: 78_000,
            occupied: 72_000,
            copies: 4_400,
            dirty_stride: 25,
            churn: false,
        },
        Fixture {
            name: "endpoint-churn",
            domain: 975_000,
            occupied: 236_000,
            copies: 4_697,
            dirty_stride: 47,
            churn: true,
        },
    ] {
        time_fixture(fixture);
    }
}

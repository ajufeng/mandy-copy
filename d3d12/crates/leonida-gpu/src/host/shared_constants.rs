//! Several descriptor slots may read the same constant bytes before any step
//! can write them. Each slot keeps its own GPU redirection in the step list.

use super::{AddressHash, Deferred, HostList, ID3D12Resource, Step, card_steps::FillTo};
use std::collections::{HashMap, hash_map::Entry};
use std::hash::BuildHasherDefault;
use std::num::NonZeroU32;

type Key = (usize, usize, usize); // descriptor heap, title address, byte count

pub(super) struct Upload {
    buffer: ID3D12Resource,
    gpu: u64,
    mapped: usize,
}

pub(super) struct Book<T> {
    ranges: HashMap<Key, (NonZeroU32, T), BuildHasherDefault<AddressHash>>,
    checked: usize,
    groups: u32,
    #[cfg(feature = "diagnostics")]
    reused: u64,
}

impl<T> Default for Book<T> {
    fn default() -> Self {
        Self {
            ranges: HashMap::default(),
            checked: 0,
            groups: 0,
            #[cfg(feature = "diagnostics")]
            reused: 0,
        }
    }
}

impl<T> Book<T> {
    /// Only fills and read-only refresh steps may separate two reads.
    /// A new group gets a fresh number even after a write or a splice.
    fn observe(&mut self, steps: &[Step]) {
        if steps[self.checked..]
            .iter()
            .any(|step| !matches!(step, Step::Fill(..) | Step::Refresh(..) | Step::Texture(..)))
        {
            self.ranges.clear();
        }
        self.checked = steps.len();
    }

    pub(super) fn invalidate(&mut self, end: usize) {
        self.ranges.clear();
        self.checked = end;
    }

    fn piece(&mut self, key: Key, fresh: Option<T>) -> Option<&(NonZeroU32, T)> {
        match self.ranges.entry(key) {
            Entry::Occupied(entry) => {
                #[cfg(feature = "diagnostics")]
                {
                    self.reused += 1;
                }
                Some(entry.into_mut())
            }
            Entry::Vacant(entry) => {
                let fresh = fresh?;
                let group = NonZeroU32::new(self.groups.checked_add(1)?)?;
                self.groups = group.get();
                Some(entry.insert((group, fresh)))
            }
        }
    }
}

impl Deferred {
    fn constant_piece(
        &mut self,
        key: Key,
        slot: u32,
        fresh: Option<Upload>,
    ) -> Option<(ID3D12Resource, u64)> {
        self.shared_constants.observe(&self.copies);
        let (group, upload) = self.shared_constants.piece(key, fresh)?;
        let to = FillTo::Slot(key.0, slot, Some(*group));
        self.copies
            .push(Step::Fill(upload.mapped, key.1, key.2, Some(to)));
        Some((upload.buffer.clone(), upload.gpu))
    }
}

impl HostList {
    /// Reserve the upload and record this descriptor's fill. A card-side fill
    /// may still redirect this slot independently of every other slot.
    pub(crate) fn constant_upload(
        &self,
        src: usize,
        len: u32,
        slot: (usize, u32),
    ) -> Option<(ID3D12Resource, u64)> {
        let key = (slot.0, src, len as usize);
        let share = crate::toggled!("LEONIDA_SHARED_CONSTANTS", default = false);
        if share && let Some(found) = self.deferred().constant_piece(key, slot.1, None) {
            return Some(found);
        }
        // scratch_piece can acquire the deferred lock. Allocate outside it.
        let (buffer, gpu, mapped) = self.scratch_held(u64::from(len))?;
        if share {
            let upload = Upload {
                buffer: buffer.clone(),
                gpu,
                mapped: mapped as usize,
            };
            if let Some(found) = self.deferred().constant_piece(key, slot.1, Some(upload)) {
                return Some(found);
            }
        }
        self.defer_constants(mapped, src as *const u8, len as usize, slot);
        Some((buffer, gpu))
    }
}

/// Per execution, after the card planner has taken its steps. The first
/// remaining CPU fill writes the common upload, even if a preceding slot
/// got its bytes from the card. Workers never write the same upload twice.
pub(super) struct Filled {
    bits: Vec<u64>,
    #[cfg(feature = "diagnostics")]
    skipped: u64,
}

impl Filled {
    pub(super) fn new<T>(book: &Book<T>) -> Self {
        Self {
            bits: vec![0; (book.groups as usize).div_ceil(64)],
            #[cfg(feature = "diagnostics")]
            skipped: 0,
        }
    }

    pub(super) fn already(&mut self, group: NonZeroU32) -> bool {
        let index = group.get() as usize - 1;
        let word = &mut self.bits[index / 64];
        let mask = 1u64 << (index % 64);
        let seen = *word & mask != 0;
        *word |= mask;
        #[cfg(feature = "diagnostics")]
        if seen {
            self.skipped += 1;
        }
        seen
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn report<T>(&self, book: &Book<T>) {
        use std::sync::atomic::Ordering::Relaxed;
        if book.reused != 0 {
            COUNTS[0].fetch_add(book.reused, Relaxed);
            COUNTS[1].fetch_add(self.skipped, Relaxed);
        }
    }
}

#[cfg(feature = "diagnostics")]
static COUNTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
pub(super) fn line(frames: f64) {
    let [uploads, reads] = COUNTS
        .each_ref()
        .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if uploads > 0.0 {
        tracing::info!(
            "LEONIDA_SHARED_CONSTANTS: per frame {uploads:.0} repeated descriptor uploads shared, {reads:.0} repeated CPU fills avoided"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_constants_replay_keeps_each_slots_card_choice_and_fills_the_mapped_upload() {
        let Some(host) = super::super::host() else {
            eprintln!("SKIP: a D3D12 adapter is required");
            return;
        };
        let list = host.new_list().expect("test command list");
        let (buffer, mapped) = host.upload_buffer(256).expect("mapped upload");
        // SAFETY: a live, 256-byte D3D12 upload buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut source = Box::new(0u64);
        let key = (1, std::ptr::from_mut(source.as_mut()) as usize, 8);
        {
            let mut deferred = list.deferred();
            let upload = Upload {
                buffer,
                gpu,
                mapped: mapped as usize,
            };
            for (slot, fresh) in [(8, Some(upload)), (11, None), (14, None)] {
                assert_eq!(deferred.constant_piece(key, slot, fresh).unwrap().1, gpu);
            }
            let slots: Vec<_> = deferred
                .copies
                .iter()
                .map(|step| match step {
                    Step::Fill(dst, src, 8, Some(FillTo::Slot(heap, slot, Some(group)))) => {
                        assert_eq!(
                            (*dst, *src, *heap, group.get()),
                            (mapped as usize, key.1, 1, 1)
                        );
                        *slot
                    }
                    _ => panic!("each slot needs a separate card-planner step"),
                })
                .collect();
            assert_eq!(slots, [8, 11, 14]);
        }
        for (taken, value, expected) in [
            (0b111, 19, 0),
            (0b001, 22, 22),
            (0b110, 37, 37),
            (0b000, 49, 49),
        ] {
            *source = value;
            // SAFETY: the list's book holds the upload. No GPU work uses it.
            unsafe { mapped.cast::<u64>().write_volatile(0) };
            let mut batch = super::super::Batch::default();
            list.run_deferred(&mut batch, &[], |i| taken >> i & 1 != 0);
            batch.fill();
            // SAFETY: all CPU fills joined, and the mapping remains live.
            assert_eq!(unsafe { mapped.cast::<u64>().read_volatile() }, expected);
        }
    }

    #[test]
    fn shared_constants_keep_heap_size_and_write_boundaries() {
        let mut book = Book::default();
        let key = (1, 100, 12);
        let first = *book.piece(key, Some(1000)).unwrap();
        let read = Step::Fill(55, 100, 12, None);
        let mut steps = vec![read];
        book.observe(&steps);
        assert_eq!(*book.piece(key, None).unwrap(), first);
        assert!(book.piece((2, 100, 12), None).is_none());
        assert!(book.piece((1, 100, 13), None).is_none());
        steps.push(Step::Copy(101, 211, 2));
        book.observe(&steps);
        assert!(book.piece(key, None).is_none());
        let later = *book.piece(key, Some(2000)).unwrap();
        assert_ne!(first.0, later.0);
        book.invalidate(steps.len());
        assert!(book.piece(key, None).is_none());
    }

    #[test]
    fn shared_constants_only_the_first_cpu_reader_fills_each_submission() {
        let mut book = Book::default();
        let group = book.piece((1, 4, 8), Some(10)).unwrap().0;
        for n in 1..66 {
            book.piece((2, n, 8), Some(11)).unwrap();
        }
        let last = book.piece((2, 65, 8), None).unwrap().0;
        for _ in 0..2 {
            let mut filled = Filled::new(&book);
            let taken = [true, false, true, false];
            let cpu: Vec<_> = taken
                .into_iter()
                .filter(|t| !*t)
                .map(|_| filled.already(group))
                .collect();
            assert_eq!(cpu, [false, true]);
            assert!(!filled.already(last));
            assert!(filled.already(last));
        }
    }
}

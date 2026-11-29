//! Workgroup (LDS) shared memory region with barrier-epoch race detection (RAW, WAW, WAR, and
//! atomic-vs-non-atomic).

use crate::InterpError;
use crate::memory::FlatBuffer;

/// Tracks which workgroup invocation(s) have read a 32-bit LDS word since the last barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReaderSet {
    None,
    One(u32),
    Multiple(u32),
}

/// Workgroup (LDS) shared memory region with barrier-epoch race detection.
#[derive(Clone, Debug)]
pub struct WorkgroupVarMem {
    pub buffer: FlatBuffer,
    written_by: Vec<Option<u32>>,
    read_by: Vec<ReaderSet>,
    atomic_by: Vec<Option<u32>>,
}

impl WorkgroupVarMem {
    pub fn new(size_bytes: usize) -> Self {
        let words = size_bytes.div_ceil(4).max(1);
        Self {
            buffer: FlatBuffer::zeroed(0, size_bytes),
            written_by: vec![None; words],
            read_by: vec![ReaderSet::None; words],
            atomic_by: vec![None; words],
        }
    }

    fn word_range(&self, addr: u64, size: usize) -> Option<(usize, usize)> {
        if size == 0 || self.written_by.is_empty() {
            return None;
        }
        let end_byte = addr.checked_add(size as u64 - 1)?;
        let first = usize::try_from(addr / 4).ok()?;
        let last = usize::try_from(end_byte / 4)
            .ok()?
            .min(self.written_by.len() - 1);
        (first <= last).then_some((first, last))
    }

    pub fn record_read(
        &mut self,
        addr: u64,
        size: usize,
        local_idx: u32,
        check: bool,
    ) -> Result<(), InterpError> {
        if !check {
            return Ok(());
        }
        let Some((first, last)) = self.word_range(addr, size) else {
            return Ok(());
        };
        for w in first..=last {
            if let Some(writer) = self.written_by[w]
                && writer != local_idx
            {
                return Err(InterpError::WorkgroupRace {
                    addr: (w as u64) * 4,
                    writer_lane: writer,
                    reader_lane: local_idx,
                });
            }
            if let Some(atom) = self.atomic_by[w]
                && atom != local_idx
            {
                return Err(InterpError::WorkgroupRace {
                    addr: (w as u64) * 4,
                    writer_lane: atom,
                    reader_lane: local_idx,
                });
            }
            self.read_by[w] = match self.read_by[w] {
                ReaderSet::None => ReaderSet::One(local_idx),
                ReaderSet::One(prev) if prev == local_idx => ReaderSet::One(local_idx),
                ReaderSet::One(prev) => ReaderSet::Multiple(prev),
                ReaderSet::Multiple(first_reader) => ReaderSet::Multiple(first_reader),
            };
        }
        Ok(())
    }

    pub fn record_write(
        &mut self,
        addr: u64,
        size: usize,
        local_idx: u32,
        check: bool,
    ) -> Result<(), InterpError> {
        if !check {
            return Ok(());
        }
        let Some((first, last)) = self.word_range(addr, size) else {
            return Ok(());
        };
        for w in first..=last {
            if let Some(writer) = self.written_by[w]
                && writer != local_idx
            {
                return Err(InterpError::WorkgroupRace {
                    addr: (w as u64) * 4,
                    writer_lane: writer,
                    reader_lane: local_idx,
                });
            }
            if let Some(atom) = self.atomic_by[w]
                && atom != local_idx
            {
                return Err(InterpError::WorkgroupRace {
                    addr: (w as u64) * 4,
                    writer_lane: local_idx,
                    reader_lane: atom,
                });
            }
            match self.read_by[w] {
                ReaderSet::One(reader) if reader != local_idx => {
                    return Err(InterpError::WorkgroupRace {
                        addr: (w as u64) * 4,
                        writer_lane: local_idx,
                        reader_lane: reader,
                    });
                }
                ReaderSet::Multiple(first_reader) => {
                    let other = if first_reader != local_idx {
                        first_reader
                    } else {
                        u32::MAX
                    };
                    return Err(InterpError::WorkgroupRace {
                        addr: (w as u64) * 4,
                        writer_lane: local_idx,
                        reader_lane: other,
                    });
                }
                _ => {}
            }
            self.written_by[w] = Some(local_idx);
        }
        Ok(())
    }

    pub fn record_atomic(
        &mut self,
        addr: u64,
        size: usize,
        local_idx: u32,
        check: bool,
    ) -> Result<(), InterpError> {
        if !check {
            return Ok(());
        }
        let Some((first, last)) = self.word_range(addr, size) else {
            return Ok(());
        };
        for w in first..=last {
            if let Some(writer) = self.written_by[w]
                && writer != local_idx
            {
                return Err(InterpError::WorkgroupRace {
                    addr: (w as u64) * 4,
                    writer_lane: writer,
                    reader_lane: local_idx,
                });
            }
            match self.read_by[w] {
                ReaderSet::One(reader) if reader != local_idx => {
                    return Err(InterpError::WorkgroupRace {
                        addr: (w as u64) * 4,
                        writer_lane: local_idx,
                        reader_lane: reader,
                    });
                }
                ReaderSet::Multiple(first_reader) => {
                    return Err(InterpError::WorkgroupRace {
                        addr: (w as u64) * 4,
                        writer_lane: local_idx,
                        reader_lane: first_reader,
                    });
                }
                _ => {}
            }
            self.atomic_by[w] = Some(local_idx);
        }
        Ok(())
    }

    pub fn clear_barrier_epoch(&mut self) {
        self.written_by.fill(None);
        self.read_by.fill(ReaderSet::None);
        self.atomic_by.fill(None);
    }
}

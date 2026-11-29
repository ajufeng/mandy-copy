//! Lock-free, zero-allocation fixed-capacity API & submission trace ring (`ApiTraceRing`).
//!
//! Uses a power-of-two array of seqlock-protected atomic slots so `push()` performs zero heap
//! allocations and zero mutex acquisitions on hot submission paths, while `snapshot()` performs
//! bounded-retry lock-free reads that can never deadlock during a crash or hang dump.

use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vk_backend::QueueRole;

/// Default number of events retained in [`ApiTraceRing`] (power of two).
pub const DEFAULT_API_RING_CAPACITY: usize = 4096;
/// Maximum allowed capacity for [`ApiTraceRing::with_capacity`].
const MAX_API_RING_CAPACITY: usize = 1 << 20;
/// Bounded seqlock read retries in `snapshot()` so crash dumps never spin indefinitely.
const MAX_SEQLOCK_READ_RETRIES: u32 = 4;

/// Sentinel stored in the packed slot metadata when an event is not bound to a specific queue.
const QUEUE_ROLE_NONE_TAG: u8 = 0xFF;

/// Runtime API or scheduler event recorded in [`ApiTraceRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ApiEventKind {
    ExecuteCommandLists = 1,
    WaitValue = 2,
    WriteValue = 3,
    SignalFence = 4,
    Present = 5,
    PsoCompile = 6,
    SparseRebind = 7,
    DeviceLost = 8,
    WatchdogRelease = 9,
}

impl ApiEventKind {
    #[inline]
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::ExecuteCommandLists),
            2 => Some(Self::WaitValue),
            3 => Some(Self::WriteValue),
            4 => Some(Self::SignalFence),
            5 => Some(Self::Present),
            6 => Some(Self::PsoCompile),
            7 => Some(Self::SparseRebind),
            8 => Some(Self::DeviceLost),
            9 => Some(Self::WatchdogRelease),
            _ => None,
        }
    }
}

/// Serializable queue role tag mirroring [`vk_backend::QueueRole`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiagQueueRole {
    Direct,
    AsyncCompute,
    AsyncCopy,
    SparseBind,
    Present,
}

impl From<QueueRole> for DiagQueueRole {
    #[inline]
    fn from(role: QueueRole) -> Self {
        match role {
            QueueRole::Direct => Self::Direct,
            QueueRole::AsyncCompute => Self::AsyncCompute,
            QueueRole::AsyncCopy => Self::AsyncCopy,
            QueueRole::SparseBind => Self::SparseBind,
            QueueRole::Present => Self::Present,
        }
    }
}

impl From<DiagQueueRole> for QueueRole {
    #[inline]
    fn from(role: DiagQueueRole) -> Self {
        match role {
            DiagQueueRole::Direct => Self::Direct,
            DiagQueueRole::AsyncCompute => Self::AsyncCompute,
            DiagQueueRole::AsyncCopy => Self::AsyncCopy,
            DiagQueueRole::SparseBind => Self::SparseBind,
            DiagQueueRole::Present => Self::Present,
        }
    }
}

impl DiagQueueRole {
    #[inline]
    fn to_u8(self) -> u8 {
        match self {
            Self::Direct => 0,
            Self::AsyncCompute => 1,
            Self::AsyncCopy => 2,
            Self::SparseBind => 3,
            Self::Present => 4,
        }
    }

    #[inline]
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Direct),
            1 => Some(Self::AsyncCompute),
            2 => Some(Self::AsyncCopy),
            3 => Some(Self::SparseBind),
            4 => Some(Self::Present),
            _ => None,
        }
    }
}

/// Single event entry snapshotted from [`ApiTraceRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiEvent {
    /// Monotonic 1-based sequence number assigned on push.
    pub seq: u64,
    /// Monotonic timestamp in nanoseconds since ring initialization.
    pub timestamp_ns: u64,
    /// Kind of runtime API or scheduler event.
    pub kind: ApiEventKind,
    /// Logical queue associated with the event (if applicable).
    pub queue_role: Option<DiagQueueRole>,
    /// Associated timeline ticket, fence value, or submission sequence number.
    pub fence_or_seq: u64,
    /// Short opaque payload words (e.g., GPU VA, command list count, PSO hash).
    pub payload: [u64; 2],
}

/// Per-slot seqlock record (`version` odd = write in progress, even = quiescent).
struct AtomicApiSlot {
    version: AtomicU64,
    seq: AtomicU64,
    timestamp_ns: AtomicU64,
    /// Packed `(queue_role_tag << 8) | kind_u8`.
    meta: AtomicU64,
    fence_or_seq: AtomicU64,
    payload0: AtomicU64,
    payload1: AtomicU64,
}

impl AtomicApiSlot {
    const fn new() -> Self {
        Self {
            version: AtomicU64::new(0),
            seq: AtomicU64::new(0),
            timestamp_ns: AtomicU64::new(0),
            meta: AtomicU64::new(0),
            fence_or_seq: AtomicU64::new(0),
            payload0: AtomicU64::new(0),
            payload1: AtomicU64::new(0),
        }
    }
}

/// Lock-free fixed-capacity power-of-two trace ring of recent runtime API / submission events.
pub struct ApiTraceRing {
    epoch: Instant,
    next_seq: AtomicU64,
    mask: usize,
    slots: Box<[AtomicApiSlot]>,
}

impl Default for ApiTraceRing {
    fn default() -> Self {
        Self::new()
    }
}

impl ApiTraceRing {
    /// Creates an empty trace ring with [`DEFAULT_API_RING_CAPACITY`] (4096) slots.
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_API_RING_CAPACITY)
    }

    /// Creates an empty trace ring rounded up to the next power of two (minimum 2).
    pub fn with_capacity(min_capacity: usize) -> Self {
        let cap = min_capacity
            .clamp(2, MAX_API_RING_CAPACITY)
            .next_power_of_two();
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(AtomicApiSlot::new());
        }
        Self {
            epoch: Instant::now(),
            next_seq: AtomicU64::new(1),
            mask: cap - 1,
            slots: slots.into_boxed_slice(),
        }
    }

    /// Returns the fixed ring capacity (always a power of two).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Returns the latest sequence number issued (`0` if no events have been recorded).
    #[inline]
    pub fn latest_seq(&self) -> u64 {
        self.next_seq.load(Ordering::Acquire).saturating_sub(1)
    }

    /// Records an event with the current monotonic timestamp (zero heap allocations).
    #[inline]
    pub fn push(
        &self,
        kind: ApiEventKind,
        queue_role: Option<QueueRole>,
        fence_or_seq: u64,
        payload: [u64; 2],
    ) -> u64 {
        let ts = self.epoch.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        self.push_with_timestamp_ns(ts, kind, queue_role, fence_or_seq, payload)
    }

    /// Records an event with an explicit nanosecond timestamp (zero heap allocations).
    pub fn push_with_timestamp_ns(
        &self,
        timestamp_ns: u64,
        kind: ApiEventKind,
        queue_role: Option<QueueRole>,
        fence_or_seq: u64,
        payload: [u64; 2],
    ) -> u64 {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let idx = (seq as usize) & self.mask;
        let slot = &self.slots[idx];

        let role_tag = queue_role
            .map(|r| DiagQueueRole::from(r).to_u8())
            .unwrap_or(QUEUE_ROLE_NONE_TAG);
        let meta = (u64::from(role_tag) << 8) | u64::from(kind as u8);

        // Acquire the per-slot seqlock by advancing an even version to odd.
        let v = loop {
            let cur = slot.version.load(Ordering::Acquire);
            if (cur & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            if slot
                .version
                .compare_exchange_weak(cur, cur.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                break cur;
            }
        };
        fence(Ordering::Release);
        slot.seq.store(seq, Ordering::Relaxed);
        slot.timestamp_ns.store(timestamp_ns, Ordering::Relaxed);
        slot.meta.store(meta, Ordering::Relaxed);
        slot.fence_or_seq.store(fence_or_seq, Ordering::Relaxed);
        slot.payload0.store(payload[0], Ordering::Relaxed);
        slot.payload1.store(payload[1], Ordering::Relaxed);
        // Publish completed write by advancing version to the next even number.
        slot.version.store(v.wrapping_add(2), Ordering::Release);
        seq
    }

    /// Reads a single event by sequence number via bounded seqlock validation.
    ///
    /// Returns `None` if the slot was overwritten or is mid-update (crash-safe, never hangs).
    pub fn get(&self, seq: u64) -> Option<ApiEvent> {
        if seq == 0 {
            return None;
        }
        let idx = (seq as usize) & self.mask;
        let slot = &self.slots[idx];

        for _ in 0..MAX_SEQLOCK_READ_RETRIES {
            let v1 = slot.version.load(Ordering::Acquire);
            if (v1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let stored_seq = slot.seq.load(Ordering::Relaxed);
            let timestamp_ns = slot.timestamp_ns.load(Ordering::Relaxed);
            let meta = slot.meta.load(Ordering::Relaxed);
            let fence_or_seq = slot.fence_or_seq.load(Ordering::Relaxed);
            let payload0 = slot.payload0.load(Ordering::Relaxed);
            let payload1 = slot.payload1.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let v2 = slot.version.load(Ordering::Relaxed);

            if v1 != v2 {
                std::hint::spin_loop();
                continue;
            }
            if stored_seq != seq {
                return None;
            }
            let kind = ApiEventKind::from_u8((meta & 0xFF) as u8)?;
            let role_tag = ((meta >> 8) & 0xFF) as u8;
            let queue_role = if role_tag == QUEUE_ROLE_NONE_TAG {
                None
            } else {
                DiagQueueRole::from_u8(role_tag)
            };
            return Some(ApiEvent {
                seq,
                timestamp_ns,
                kind,
                queue_role,
                fence_or_seq,
                payload: [payload0, payload1],
            });
        }
        None
    }

    /// Returns all currently retained events in chronological (ascending `seq`) order.
    pub fn snapshot(&self) -> Vec<ApiEvent> {
        self.snapshot_recent(self.capacity())
    }

    /// Returns up to `max_events` most recent events in chronological (ascending `seq`) order.
    pub fn snapshot_recent(&self, max_events: usize) -> Vec<ApiEvent> {
        let latest = self.latest_seq();
        if latest == 0 || max_events == 0 {
            return Vec::new();
        }
        let cap = self.capacity() as u64;
        let count = (max_events as u64).min(cap).min(latest);
        let start_seq = latest - count + 1;
        let mut events = Vec::with_capacity(count as usize);
        for seq in start_seq..=latest {
            if let Some(ev) = self.get(seq) {
                events.push(ev);
            }
        }
        events
    }
}

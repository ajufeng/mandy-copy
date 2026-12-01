//! Guest/test atomic memory abstraction (`ValueMemory`), canonical physical keys,
//! `GateCompareOp`, `GatePredicate`, `WriteValueSpec`, and D3D12 `FenceId`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use parking_lot::RwLock;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use vk_cmd_ir::{
    Command, CompareOp, GpuVa, RecordedCommandList, Segment, ValueSize, WaitValueGate,
    WriteValueFlags,
};
use vk_memory::{PAGE_SHIFT, PAGE_SIZE, PhysFrameId};

/// Monotonic D3D12 guest fence identifier (decoupled from Vulkan timeline semaphores).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct FenceId(pub u64);

/// Independent logical command-queue lane identifier (`ID3D12CommandQueue` instance).
///
/// Distinct guest command queues of the same [`vk_backend::QueueRole`] (for example,
/// multiple concurrent async-compute queues) maintain separate FIFO gate lanes in
/// [`crate::GateEngine`] so a `WaitValue` stall on one compute queue never falsely blocks
/// independent sibling compute queues before dispatching onto the shared physical `VkQueue`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct LogicalQueueId(pub u32);

impl LogicalQueueId {
    /// Default legacy single-lane identifier per [`vk_backend::QueueRole`].
    pub const DEFAULT: Self = Self(0);
}

/// Device-removed sentinel value stored into every Console Fence Slot 12 word on
/// `VK_ERROR_DEVICE_LOST` or actor panic (`~0u64` / `u64::MAX`, matching Xbox D3D12-X).
pub const FENCE_DEVICE_LOST_VALUE: u64 = u64::MAX;

/// Shared registry of stable, addressable `Arc<AtomicU64>` fence value words for
/// Xbox Console Fence Slot 12 (`*const AtomicU64` direct guest dereference).
///
/// Once registered, a fence's `Arc<AtomicU64>` keeps a permanently stable address for
/// the fence's lifetime. On `DeviceLost` or actor panic, [`Self::poison_all_device_lost`]
/// stores [`FENCE_DEVICE_LOST_VALUE`] (`u64::MAX`) into every registered word (and any
/// word created thereafter).
#[derive(Default)]
pub struct FenceRegistry {
    words: RwLock<FxHashMap<FenceId, Arc<AtomicU64>>>,
    poisoned: AtomicBool,
}

impl FenceRegistry {
    /// Creates an empty [`FenceRegistry`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `fence_id` with `initial_value` (or returns its existing stable word if
    /// already registered). If the registry is poisoned, the word holds `u64::MAX`.
    pub fn register(&self, fence_id: FenceId, initial_value: u64) -> Arc<AtomicU64> {
        let mut map = self.words.write();
        let val = if self.poisoned.load(Ordering::Acquire) {
            FENCE_DEVICE_LOST_VALUE
        } else {
            initial_value
        };
        Arc::clone(map.entry(fence_id).or_insert_with(|| Arc::new(AtomicU64::new(val))))
    }

    /// Returns (creating with initial value `0` if absent) the stable addressable
    /// `Arc<AtomicU64>` word for `fence_id`.
    pub fn word(&self, fence_id: FenceId) -> Arc<AtomicU64> {
        if let Some(existing) = self.words.read().get(&fence_id) {
            return Arc::clone(existing);
        }
        self.register(fence_id, 0)
    }

    /// Stores `value` directly into `fence_id`'s live `AtomicU64` word (supporting D3D12
    /// CPU `Signal` virtual rewind without `.max()` clamping), unless poisoned.
    ///
    /// Holds `self.words` lock across the `poisoned` check and `word.store` while
    /// [`Self::poison_all_device_lost`] takes `self.words.write()`, closing any TOCTOU window
    /// between concurrent `signal_fence_cpu` and `DeviceLost`.
    pub fn store(&self, fence_id: FenceId, value: u64) {
        {
            let map = self.words.read();
            if let Some(word) = map.get(&fence_id) {
                if self.poisoned.load(Ordering::Acquire) {
                    word.store(FENCE_DEVICE_LOST_VALUE, Ordering::Release);
                } else {
                    word.store(value, Ordering::Release);
                }
                return;
            }
        }
        let mut map = self.words.write();
        let target = if self.poisoned.load(Ordering::Acquire) {
            FENCE_DEVICE_LOST_VALUE
        } else {
            value
        };
        let word = map
            .entry(fence_id)
            .or_insert_with(|| Arc::new(AtomicU64::new(target)));
        word.store(target, Ordering::Release);
    }

    /// Reads the current value of `fence_id` (`u64::MAX` if poisoned, `0` if unregistered).
    pub fn load(&self, fence_id: FenceId) -> u64 {
        if self.poisoned.load(Ordering::Acquire) {
            return FENCE_DEVICE_LOST_VALUE;
        }
        self.words
            .read()
            .get(&fence_id)
            .map(|w| w.load(Ordering::Acquire))
            .unwrap_or(0)
    }

    /// Poisons every registered fence word to [`FENCE_DEVICE_LOST_VALUE`] (`u64::MAX`)
    /// so any title thread polling Fence Slot 12 immediately observes device removal.
    pub fn poison_all_device_lost(&self) {
        let map = self.words.write();
        self.poisoned.store(true, Ordering::Release);
        for word in map.values() {
            word.store(FENCE_DEVICE_LOST_VALUE, Ordering::Release);
        }
    }

    /// Returns `true` if [`Self::poison_all_device_lost`] has been called.
    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }
}

/// Full comparison predicate set for `WaitValue32` / `WaitValue64` gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum GateCompareOp {
    /// Always satisfied (never blocks).
    Always = 0,
    /// Never satisfied by memory or writes (only releases via unmet release rules).
    Never = 1,
    /// `(observed & mask) == (expected & mask)`.
    Equal = 2,
    /// `(observed & mask) != (expected & mask)`.
    NotEqual = 3,
    /// `(observed & mask) < (expected & mask)`.
    Less = 4,
    /// `(observed & mask) <= (expected & mask)`.
    LessOrEqual = 5,
    /// `(observed & mask) > (expected & mask)`.
    Greater = 6,
    /// `(observed & mask) >= (expected & mask)`.
    GreaterOrEqual = 7,
}

impl GateCompareOp {
    /// Evaluates `(observed & mask) <op> (expected & mask)` respecting `size` (`U32` or `U64`).
    #[inline]
    pub const fn eval(self, observed: u64, expected: u64, mask: u64, size: ValueSize) -> bool {
        let width_mask = match size {
            ValueSize::U32 => 0xFFFF_FFFFu64,
            ValueSize::U64 => u64::MAX,
        };
        let eff_mask = mask & width_mask;
        let lhs = observed & eff_mask;
        let rhs = expected & eff_mask;
        match self {
            Self::Always => true,
            Self::Never => false,
            Self::Equal => lhs == rhs,
            Self::NotEqual => lhs != rhs,
            Self::Less => lhs < rhs,
            Self::LessOrEqual => lhs <= rhs,
            Self::Greater => lhs > rhs,
            Self::GreaterOrEqual => lhs >= rhs,
        }
    }
}

impl From<CompareOp> for GateCompareOp {
    #[inline]
    fn from(op: CompareOp) -> Self {
        match op {
            CompareOp::Eq => Self::Equal,
            CompareOp::Ne => Self::NotEqual,
            CompareOp::Lt => Self::Less,
            CompareOp::Le => Self::LessOrEqual,
            CompareOp::Gt => Self::Greater,
            CompareOp::Ge => Self::GreaterOrEqual,
        }
    }
}

/// Complete `WaitValue32` / `WaitValue64` gate predicate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GatePredicate {
    /// Guest virtual address polled / relayed on.
    pub va: GpuVa,
    /// Expected comparison reference value.
    pub value: u64,
    /// Bitwise mask applied to both observed and expected values.
    pub mask: u64,
    /// Comparison operator.
    pub op: GateCompareOp,
    /// Value width (32-bit or 64-bit).
    pub size: ValueSize,
}

impl GatePredicate {
    /// Creates a [`GatePredicate`] with full-width mask (`u64::MAX`).
    #[inline]
    pub const fn new(va: GpuVa, value: u64, op: GateCompareOp, size: ValueSize) -> Self {
        Self {
            va,
            value,
            mask: u64::MAX,
            op,
            size,
        }
    }

    /// Creates a [`GatePredicate`] with an explicit bitmask.
    #[inline]
    pub const fn with_mask(
        va: GpuVa,
        value: u64,
        mask: u64,
        op: GateCompareOp,
        size: ValueSize,
    ) -> Self {
        Self {
            va,
            value,
            mask,
            op,
            size,
        }
    }

    /// Evaluates whether `observed` satisfies this predicate.
    #[inline]
    pub const fn is_satisfied_by(self, observed: u64) -> bool {
        self.op.eval(observed, self.value, self.mask, self.size)
    }
}

impl From<WaitValueGate> for GatePredicate {
    #[inline]
    fn from(gate: WaitValueGate) -> Self {
        Self {
            va: gate.va,
            value: gate.value,
            mask: gate.mask,
            op: gate.op.into(),
            size: gate.size,
        }
    }
}

/// Description of an Xbox `WriteValue32` / `WriteValue64` operation inside a command segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WriteValueSpec {
    /// Guest virtual address written by the GPU (or host retirement mirror).
    pub va: GpuVa,
    /// Immediate payload value (valid when `flags == WriteValueFlags::Immediate`).
    pub value: u64,
    /// Write width (32-bit or 64-bit).
    pub size: ValueSize,
    /// Xbox `WriteValue` mode (`Immediate`, `GpuTimestamp`, or `QpcTimestamp`).
    pub flags: WriteValueFlags,
}

/// Extracts all [`WriteValueSpec`] commands belonging to `segment` inside `list`.
pub fn extract_segment_writes(
    list: &RecordedCommandList,
    segment: &Segment,
) -> SmallVec<[WriteValueSpec; 4]> {
    let mut out = SmallVec::new();
    for cmd in list.segment_commands(segment) {
        if let Command::WriteValue {
            va,
            value,
            size,
            flags,
        } = *cmd
        {
            out.push(WriteValueSpec {
                va,
                value,
                size,
                flags,
            });
        }
    }
    out
}

/// Canonical physical address key `(PhysFrameId, page_offset)` for alias-aware
/// `WriteValue` / `WaitValue` resolution (plan §3.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CanonicalValueKey {
    /// Underlying 64 KiB physical frame ID.
    pub frame_id: PhysFrameId,
    /// Byte offset inside the 64 KiB frame (`0..65536`).
    pub page_offset: u32,
}

/// Abstraction over guest memory backing `WriteValue` / `WaitValue` atomic words.
///
/// Unit tests use safe [`AtomicValueMemory`] while the runtime wires guest physical memory.
pub trait ValueMemory: Send + Sync {
    /// Resolves a guest VA to a canonical `(PhysFrameId, page_offset)` key for alias-safe
    /// GPU-to-GPU relay and cycle detection.
    fn canonical_key(&self, va: GpuVa) -> CanonicalValueKey {
        CanonicalValueKey {
            frame_id: PhysFrameId((va.0 >> PAGE_SHIFT) as u32),
            page_offset: (va.0 & (PAGE_SIZE - 1)) as u32,
        }
    }

    /// Atomically reads a 32-bit or 64-bit word from `va` (`Acquire` semantics).
    fn read_value(&self, va: GpuVa, size: ValueSize) -> Option<u64>;

    /// Atomically writes a 32-bit or 64-bit word to `va` (`Release` semantics).
    fn write_value(&self, va: GpuVa, value: u64, size: ValueSize) -> bool;
}

/// No-op [`ValueMemory`] for purely Vulkan-timeline schedulers without CPU `WaitValue` memory.
#[derive(Clone, Copy, Debug, Default)]
pub struct NullValueMemory;

impl ValueMemory for NullValueMemory {
    fn read_value(&self, _va: GpuVa, _size: ValueSize) -> Option<u64> {
        None
    }

    fn write_value(&self, _va: GpuVa, _value: u64, _size: ValueSize) -> bool {
        false
    }
}

/// Safe `AtomicU64`-backed [`ValueMemory`] with optional multi-VA alias mapping.
///
/// Designed for unit/concurrency tests and synthetic host fixtures.
///
/// Note: slots are keyed by exact [`CanonicalValueKey`] (`(frame_id, page_offset)`);
/// distinct offsets such as `va` and `va + 4` map to separate `AtomicU64` slots and do not
/// alias overlapping 32-bit half-words.
#[derive(Default)]
pub struct AtomicValueMemory {
    aliases: RwLock<FxHashMap<u64, CanonicalValueKey>>,
    slots: RwLock<FxHashMap<CanonicalValueKey, Arc<AtomicU64>>>,
}

impl AtomicValueMemory {
    /// Creates an empty [`AtomicValueMemory`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an explicit VA-to-canonical-key alias (allowing two distinct guest VAs to
    /// refer to the exact same physical word for alias relay testing).
    pub fn register_alias(&self, va: GpuVa, key: CanonicalValueKey) {
        self.aliases.write().insert(va.0, key);
    }

    /// Returns (creating if absent) the underlying `Arc<AtomicU64>` for `va`.
    pub fn slot_for(&self, va: GpuVa) -> Arc<AtomicU64> {
        let key = self.canonical_key(va);
        if let Some(existing) = self.slots.read().get(&key) {
            return Arc::clone(existing);
        }
        let mut map = self.slots.write();
        Arc::clone(map.entry(key).or_insert_with(|| Arc::new(AtomicU64::new(0))))
    }

    /// Convenience helper storing a 32-bit value (`Release`).
    pub fn store_u32(&self, va: GpuVa, value: u32) {
        let _ = self.write_value(va, value as u64, ValueSize::U32);
    }

    /// Convenience helper storing a 64-bit value (`Release`).
    pub fn store_u64(&self, va: GpuVa, value: u64) {
        let _ = self.write_value(va, value, ValueSize::U64);
    }

    /// Convenience helper loading a 64-bit value (`Acquire`, defaulting to `0`).
    pub fn load_u64(&self, va: GpuVa) -> u64 {
        self.read_value(va, ValueSize::U64).unwrap_or(0)
    }
}

impl ValueMemory for AtomicValueMemory {
    fn canonical_key(&self, va: GpuVa) -> CanonicalValueKey {
        if let Some(&key) = self.aliases.read().get(&va.0) {
            return key;
        }
        CanonicalValueKey {
            frame_id: PhysFrameId((va.0 >> PAGE_SHIFT) as u32),
            page_offset: (va.0 & (PAGE_SIZE - 1)) as u32,
        }
    }

    fn read_value(&self, va: GpuVa, size: ValueSize) -> Option<u64> {
        let key = self.canonical_key(va);
        let raw = self
            .slots
            .read()
            .get(&key)
            .map(|a| a.load(Ordering::Acquire))
            .unwrap_or(0);
        Some(match size {
            ValueSize::U32 => raw & 0xFFFF_FFFF,
            ValueSize::U64 => raw,
        })
    }

    fn write_value(&self, va: GpuVa, value: u64, size: ValueSize) -> bool {
        let slot = self.slot_for(va);
        match size {
            ValueSize::U64 => slot.store(value, Ordering::Release),
            ValueSize::U32 => {
                let mut cur = slot.load(Ordering::Relaxed);
                loop {
                    let next = (cur & 0xFFFF_FFFF_0000_0000) | (value & 0xFFFF_FFFF);
                    match slot.compare_exchange_weak(
                        cur,
                        next,
                        Ordering::Release,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => break,
                        Err(actual) => cur = actual,
                    }
                }
            }
        }
        true
    }
}

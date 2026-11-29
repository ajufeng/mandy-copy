//! Monotonic per-queue Vulkan timeline semaphore pool (`TimelinePool`),
//! [`QueueTicket`], and deduplicated [`WaitSet`] (plan §3.5 & §4.1).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ash::vk;
use smallvec::SmallVec;
use vk_backend::{QueueRole, VulkanDevice};
use vk_memory::MAX_QUEUES;

use crate::error::{SchedulerError, VkResultExt};

/// Number of logical queue roles managed by `vk-scheduler`.
pub const QUEUE_ROLE_COUNT: usize = 5;

/// Canonical ordered list of all 5 logical queue roles.
pub const ALL_QUEUE_ROLES: [QueueRole; QUEUE_ROLE_COUNT] = [
    QueueRole::Direct,
    QueueRole::AsyncCompute,
    QueueRole::AsyncCopy,
    QueueRole::SparseBind,
    QueueRole::Present,
];

const _: () = {
    assert!(QUEUE_ROLE_COUNT <= MAX_QUEUES);
};

/// Maps a [`QueueRole`] to its fixed `0..5` slot index.
#[inline]
pub const fn queue_role_index(role: QueueRole) -> usize {
    match role {
        QueueRole::Direct => 0,
        QueueRole::AsyncCompute => 1,
        QueueRole::AsyncCopy => 2,
        QueueRole::SparseBind => 3,
        QueueRole::Present => 4,
    }
}

/// Converts a `0..5` slot index back into its [`QueueRole`].
#[inline]
pub const fn queue_role_from_index(idx: usize) -> Option<QueueRole> {
    match idx {
        0 => Some(QueueRole::Direct),
        1 => Some(QueueRole::AsyncCompute),
        2 => Some(QueueRole::AsyncCopy),
        3 => Some(QueueRole::SparseBind),
        4 => Some(QueueRole::Present),
        _ => None,
    }
}

/// Exact monotonic timeline ticket on one logical [`QueueRole`].
///
/// Value `0` represents the initial (already-signaled) timeline state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QueueTicket {
    /// Logical queue whose timeline semaphore owns `value`.
    pub role: QueueRole,
    /// Monotonic Vulkan timeline semaphore counter value.
    pub value: u64,
}

impl QueueTicket {
    /// Creates a new [`QueueTicket`].
    #[inline]
    pub const fn new(role: QueueRole, value: u64) -> Self {
        Self { role, value }
    }

    /// Returns `true` if `value == 0` (trivially satisfied without waiting).
    #[inline]
    pub const fn is_trivially_signaled(self) -> bool {
        self.value == 0
    }
}

/// Single deduplicated timeline semaphore wait entry with its Vulkan `sync2` wait stage mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitEntry {
    /// Queue timeline ticket to wait on.
    pub ticket: QueueTicket,
    /// Pipeline stage mask at which the wait occurs (`VK_PIPELINE_STAGE_2_*`).
    pub stage_mask: vk::PipelineStageFlags2,
}

/// Per-[`QueueRole`] deduplicated set of timeline semaphore waits.
///
/// Merging multiple waits on the same [`QueueRole`] strictly takes `max(value)` and
/// combines `stage_mask` via bitwise OR, preventing duplicate semaphore entries in
/// `VkSubmitInfo2` / `VkBindSparseInfo` (which violate Vulkan spec VUIDs) while
/// preserving every required ordering edge.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WaitSet {
    entries: [Option<(u64, vk::PipelineStageFlags2)>; QUEUE_ROLE_COUNT],
}

impl WaitSet {
    /// Creates an empty [`WaitSet`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: [None; QUEUE_ROLE_COUNT],
        }
    }

    /// Inserts or merges a wait on `ticket` at `stage_mask`.
    ///
    /// Tickets with `value == 0` are ignored (timeline semaphores initialize to `0`).
    /// An empty `stage_mask` defaults to `VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT`.
    #[inline]
    pub fn add(&mut self, ticket: QueueTicket, stage_mask: vk::PipelineStageFlags2) {
        if ticket.value == 0 {
            return;
        }
        let stage = if stage_mask.is_empty() {
            vk::PipelineStageFlags2::ALL_COMMANDS
        } else {
            stage_mask
        };
        let slot = &mut self.entries[queue_role_index(ticket.role)];
        match slot {
            Some((cur_val, cur_stage)) => {
                *cur_val = (*cur_val).max(ticket.value);
                *cur_stage |= stage;
            }
            None => {
                *slot = Some((ticket.value, stage));
            }
        }
    }

    /// Inserts or merges a wait on `ticket` at `VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT`.
    #[inline]
    pub fn add_all_commands(&mut self, ticket: QueueTicket) {
        self.add(ticket, vk::PipelineStageFlags2::ALL_COMMANDS);
    }

    /// Merges all entries from `other` into `self` (`max(value)` per role).
    pub fn merge(&mut self, other: &Self) {
        for (idx, entry) in other.entries.iter().enumerate() {
            if let Some((val, stage)) = *entry
                && let Some(role) = queue_role_from_index(idx)
            {
                self.add(QueueTicket::new(role, val), stage);
            }
        }
    }

    /// Removes any wait entry for `role` (e.g., when filtering out already-ordered waits).
    #[inline]
    pub fn remove_role(&mut self, role: QueueRole) {
        self.entries[queue_role_index(role)] = None;
    }

    /// Removes any entries already satisfied by `completed`.
    pub fn prune_completed(&mut self, completed: &[u64; MAX_QUEUES]) {
        for (idx, slot) in self.entries.iter_mut().enumerate() {
            if let Some((val, _)) = *slot
                && val <= completed[idx]
            {
                *slot = None;
            }
        }
    }

    /// Clears all entries.
    #[inline]
    pub fn clear(&mut self) {
        self.entries = [None; QUEUE_ROLE_COUNT];
    }

    /// Returns `true` if no waits are present.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(Option::is_none)
    }

    /// Returns the number of distinct queues waited on (`0..=5`).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.iter().filter(|e| e.is_some()).count()
    }

    /// Returns the deduplicated wait entry for `role`, if any.
    #[inline]
    pub fn get(&self, role: QueueRole) -> Option<WaitEntry> {
        self.entries[queue_role_index(role)].map(|(value, stage_mask)| WaitEntry {
            ticket: QueueTicket::new(role, value),
            stage_mask,
        })
    }

    /// Iterates over all deduplicated [`WaitEntry`] items in canonical [`QueueRole`] order.
    pub fn iter(&self) -> impl Iterator<Item = WaitEntry> + '_ {
        self.entries.iter().enumerate().filter_map(|(idx, slot)| {
            let (value, stage_mask) = (*slot)?;
            let role = queue_role_from_index(idx)?;
            Some(WaitEntry {
                ticket: QueueTicket::new(role, value),
                stage_mask,
            })
        })
    }

    /// Builds `VkSemaphoreSubmitInfo` entries for `vkQueueSubmit2`.
    pub fn to_vk_submit_infos(
        &self,
        pool: &TimelinePool,
    ) -> SmallVec<[vk::SemaphoreSubmitInfo<'static>; QUEUE_ROLE_COUNT]> {
        let mut out = SmallVec::new();
        for entry in self.iter() {
            out.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(pool.semaphore(entry.ticket.role))
                    .value(entry.ticket.value)
                    .stage_mask(entry.stage_mask),
            );
        }
        out
    }

    /// Builds parallel `(VkSemaphore, value)` arrays for `vkQueueBindSparse` +
    /// `VkTimelineSemaphoreSubmitInfo`.
    pub fn to_vk_sparse_waits(
        &self,
        pool: &TimelinePool,
    ) -> (
        SmallVec<[vk::Semaphore; QUEUE_ROLE_COUNT]>,
        SmallVec<[u64; QUEUE_ROLE_COUNT]>,
    ) {
        let mut sems = SmallVec::new();
        let mut vals = SmallVec::new();
        for entry in self.iter() {
            sems.push(pool.semaphore(entry.ticket.role));
            vals.push(entry.ticket.value);
        }
        (sems, vals)
    }
}

/// Owns the 5 monotonic Vulkan 1.2/1.3 timeline semaphores (one per [`QueueRole`]),
/// atomic next-value allocation, and lock-free cached completed counter polling.
pub struct TimelinePool {
    device: Arc<VulkanDevice>,
    semaphores: [vk::Semaphore; QUEUE_ROLE_COUNT],
    next_values: [AtomicU64; QUEUE_ROLE_COUNT],
    last_submitted: [AtomicU64; QUEUE_ROLE_COUNT],
    cached_completed: [AtomicU64; QUEUE_ROLE_COUNT],
}

impl TimelinePool {
    /// Creates 5 monotonic `VK_SEMAPHORE_TYPE_TIMELINE` semaphores initialized to `0`.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, SchedulerError> {
        if !device.caps().timeline_semaphore {
            return Err(SchedulerError::InvalidArgument(
                "VulkanDevice does not have timelineSemaphore enabled".into(),
            ));
        }

        let mut semaphores = [vk::Semaphore::null(); QUEUE_ROLE_COUNT];
        let mut type_ci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_ci = vk::SemaphoreCreateInfo::default().push_next(&mut type_ci);

        for slot in &mut semaphores {
            // SAFETY: `device.raw()` is valid and `timelineSemaphore` feature was validated above.
            match unsafe { device.raw().create_semaphore(&sem_ci, None) } {
                Ok(sem) => *slot = sem,
                Err(res) => {
                    // Clean up any already-created semaphores so 0 handles leak on failure.
                    for &created in &semaphores {
                        if created != vk::Semaphore::null() {
                            // SAFETY: `created` was just created on `device` and never submitted.
                            unsafe { device.raw().destroy_semaphore(created, None) };
                        }
                    }
                    return Err(SchedulerError::vk("vkCreateSemaphore(TIMELINE)", res));
                }
            }
        }

        Ok(Self {
            device,
            semaphores,
            next_values: core::array::from_fn(|_| AtomicU64::new(1)),
            last_submitted: core::array::from_fn(|_| AtomicU64::new(0)),
            cached_completed: core::array::from_fn(|_| AtomicU64::new(0)),
        })
    }

    /// Returns the owning [`VulkanDevice`].
    #[inline]
    pub fn device(&self) -> &Arc<VulkanDevice> {
        &self.device
    }

    /// Returns the raw Vulkan timeline semaphore handle for `role`.
    #[inline]
    pub fn semaphore(&self, role: QueueRole) -> vk::Semaphore {
        self.semaphores[queue_role_index(role)]
    }

    /// Atomically allocates the next strictly monotonic timeline signal value (`>= 1`) for `role`.
    ///
    /// Note: callers MUST call [`Self::record_submitted`] only after the Vulkan submit returns
    /// `VK_SUCCESS`. Skipping an unused reserved value on a failed submission is valid for
    /// Vulkan timeline semaphores.
    #[inline]
    pub fn reserve_next(&self, role: QueueRole) -> u64 {
        self.next_values[queue_role_index(role)].fetch_add(1, Ordering::AcqRel)
    }

    /// Records that `value` was successfully submitted to `role`.
    #[inline]
    pub fn record_submitted(&self, role: QueueRole, value: u64) {
        self.last_submitted[queue_role_index(role)].fetch_max(value, Ordering::Release);
    }

    /// Returns the highest submitted timeline value for `role`.
    #[inline]
    pub fn last_submitted(&self, role: QueueRole) -> u64 {
        self.last_submitted[queue_role_index(role)].load(Ordering::Acquire)
    }

    /// Returns the lock-free cached completed value for `role` without issuing a Vulkan call.
    #[inline]
    pub fn cached_completed(&self, role: QueueRole) -> u64 {
        self.cached_completed[queue_role_index(role)].load(Ordering::Acquire)
    }

    /// Returns lock-free cached completed values for all queues in [`MAX_QUEUES`] layout.
    #[inline]
    pub fn cached_completed_all(&self) -> [u64; MAX_QUEUES] {
        let mut out = [0u64; MAX_QUEUES];
        for (idx, slot) in self.cached_completed.iter().enumerate() {
            out[idx] = slot.load(Ordering::Acquire);
        }
        out
    }

    /// Queries `vkGetSemaphoreCounterValue` for `role` and updates the lock-free cache.
    pub fn poll_completed(&self, role: QueueRole) -> Result<u64, SchedulerError> {
        let idx = queue_role_index(role);
        let sem = self.semaphores[idx];
        // SAFETY: `sem` is a live timeline semaphore owned by `self.device`.
        let val = unsafe {
            self.device
                .raw()
                .get_semaphore_counter_value(sem)
                .vk_ctx("vkGetSemaphoreCounterValue")?
        };
        let prev = self.cached_completed[idx].fetch_max(val, Ordering::Release);
        Ok(val.max(prev))
    }

    /// Polls `vkGetSemaphoreCounterValue` for every queue with outstanding submissions
    /// and returns a `[u64; MAX_QUEUES]` array directly consumable by `FrameQueueUseTable`.
    pub fn poll_all_completed(&self) -> Result<[u64; MAX_QUEUES], SchedulerError> {
        let mut out = [0u64; MAX_QUEUES];
        for role in ALL_QUEUE_ROLES {
            let idx = queue_role_index(role);
            let submitted = self.last_submitted[idx].load(Ordering::Acquire);
            let cached = self.cached_completed[idx].load(Ordering::Acquire);
            if cached >= submitted {
                out[idx] = cached;
            } else {
                out[idx] = self.poll_completed(role)?;
            }
        }
        Ok(out)
    }

    /// Returns `true` if `ticket` has already completed on the GPU.
    pub fn is_complete(&self, ticket: QueueTicket) -> Result<bool, SchedulerError> {
        if ticket.value == 0 {
            return Ok(true);
        }
        if self.cached_completed(ticket.role) >= ticket.value {
            return Ok(true);
        }
        Ok(self.poll_completed(ticket.role)? >= ticket.value)
    }

    /// Waits on a single [`QueueTicket`] with a bounded `timeout`.
    ///
    /// Returns `Ok(true)` when satisfied, `Ok(false)` on `VK_TIMEOUT`, or `Err` on failure
    /// (including [`SchedulerError::DeviceLost`]).
    pub fn wait_for(&self, ticket: QueueTicket, timeout: Duration) -> Result<bool, SchedulerError> {
        if ticket.value == 0 || self.cached_completed(ticket.role) >= ticket.value {
            return Ok(true);
        }
        let mut set = WaitSet::new();
        set.add_all_commands(ticket);
        self.wait_all(&set, timeout)
    }

    /// Waits for all entries in `wait_set` to reach their target values within `timeout`.
    pub fn wait_all(&self, wait_set: &WaitSet, timeout: Duration) -> Result<bool, SchedulerError> {
        let mut sems: SmallVec<[vk::Semaphore; QUEUE_ROLE_COUNT]> = SmallVec::new();
        let mut vals: SmallVec<[u64; QUEUE_ROLE_COUNT]> = SmallVec::new();
        let mut roles: SmallVec<[QueueRole; QUEUE_ROLE_COUNT]> = SmallVec::new();

        for entry in wait_set.iter() {
            if self.cached_completed(entry.ticket.role) < entry.ticket.value {
                sems.push(self.semaphore(entry.ticket.role));
                vals.push(entry.ticket.value);
                roles.push(entry.ticket.role);
            }
        }
        if sems.is_empty() {
            return Ok(true);
        }

        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        let timeout_ns = timeout.as_nanos().min(u64::MAX as u128) as u64;
        // SAFETY: All `sems` are live timeline semaphores owned by `self.device` with matching `vals`.
        match unsafe { self.device.raw().wait_semaphores(&wait_info, timeout_ns) } {
            Ok(()) => {
                for (&role, &val) in roles.iter().zip(vals.iter()) {
                    self.cached_completed[queue_role_index(role)]
                        .fetch_max(val, Ordering::Release);
                }
                Ok(true)
            }
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(res) => Err(SchedulerError::vk("vkWaitSemaphores", res)),
        }
    }

    /// Waits until every queue's highest submitted timeline ticket has completed.
    pub fn wait_idle(&self, timeout: Duration) -> Result<bool, SchedulerError> {
        let mut set = WaitSet::new();
        for role in ALL_QUEUE_ROLES {
            let val = self.last_submitted(role);
            if val > 0 {
                set.add_all_commands(QueueTicket::new(role, val));
            }
        }
        self.wait_all(&set, timeout)
    }
}

impl Drop for TimelinePool {
    fn drop(&mut self) {
        for sem in &mut self.semaphores {
            if *sem != vk::Semaphore::null() {
                // SAFETY: Caller (`QueueScheduler` shutdown) ensures GPU work referencing
                // these semaphores has completed (or device is lost) before dropping `TimelinePool`.
                unsafe {
                    self.device.raw().destroy_semaphore(*sem, None);
                }
                *sem = vk::Semaphore::null();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_set_deduplicates_per_role_taking_max_value_and_unioning_stages() {
        let mut set = WaitSet::new();
        assert!(set.is_empty());

        // Zero value is ignored.
        set.add_all_commands(QueueTicket::new(QueueRole::Direct, 0));
        assert!(set.is_empty());

        // Add two waits on Direct with different values and stage masks.
        set.add(
            QueueTicket::new(QueueRole::Direct, 5),
            vk::PipelineStageFlags2::COPY,
        );
        set.add(
            QueueTicket::new(QueueRole::Direct, 12),
            vk::PipelineStageFlags2::COMPUTE_SHADER,
        );
        set.add(
            QueueTicket::new(QueueRole::Direct, 3),
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
        );
        set.add(
            QueueTicket::new(QueueRole::AsyncCopy, 7),
            vk::PipelineStageFlags2::TRANSFER,
        );

        assert_eq!(set.len(), 2);
        let direct = set.get(QueueRole::Direct).expect("direct wait");
        assert_eq!(direct.ticket.value, 12);
        assert_eq!(
            direct.stage_mask,
            vk::PipelineStageFlags2::COPY
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
        );

        let copy = set.get(QueueRole::AsyncCopy).expect("copy wait");
        assert_eq!(copy.ticket.value, 7);
        assert_eq!(copy.stage_mask, vk::PipelineStageFlags2::TRANSFER);

        // Merge with another WaitSet.
        let mut other = WaitSet::new();
        other.add_all_commands(QueueTicket::new(QueueRole::Direct, 9));
        other.add_all_commands(QueueTicket::new(QueueRole::SparseBind, 4));
        set.merge(&other);
        assert_eq!(set.len(), 3);
        assert_eq!(set.get(QueueRole::Direct).unwrap().ticket.value, 12);
        assert_eq!(set.get(QueueRole::SparseBind).unwrap().ticket.value, 4);

        // Prune completed waits.
        let mut completed = [0u64; MAX_QUEUES];
        completed[queue_role_index(QueueRole::AsyncCopy)] = 7;
        completed[queue_role_index(QueueRole::Direct)] = 11;
        set.prune_completed(&completed);
        assert_eq!(set.len(), 2);
        assert!(set.get(QueueRole::AsyncCopy).is_none());
        assert_eq!(set.get(QueueRole::Direct).unwrap().ticket.value, 12);
    }

    #[test]
    fn queue_role_round_trip_indices() {
        for (i, &role) in ALL_QUEUE_ROLES.iter().enumerate() {
            assert_eq!(queue_role_index(role), i);
            assert_eq!(queue_role_from_index(i), Some(role));
        }
        assert_eq!(queue_role_from_index(QUEUE_ROLE_COUNT), None);
    }
}

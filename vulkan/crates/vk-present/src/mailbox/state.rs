//! 3-slot timeline mailbox compose ring and compose-slot drain recovery (`ComposeRing`).
//!
//! Enforces the exact 3-slot ownership partition (Plan v5 §3.8 & v4.1 Triage §1.9):
//! 1. At most 1 **Active** slot currently owned by `PresentWorker` (never touched by `QueueScheduler`).
//! 2. At most 1 **LatestReady** unpopped mailbox slot.
//! 3. At least 1 **Free** slot (when no compose is actively recording).
//!
//! Synchronization contract:
//! - Compose -> Present handoff strictly uses a **timeline semaphore (`compose_timeline`)** —
//!   NEVER a binary semaphore that could be orphaned on dropped/superseded mailbox frames
//!   (`VUID-vkQueueSubmit2-semaphore-03868`).
//! - Present -> Free reuse strictly uses a **timeline semaphore (`present_timeline`)** whose
//!   signal value is reserved ONLY when `PresentWorker` actually commits a blit or performs
//!   compose-slot drain recovery (preventing orphaned monotonic timeline values).
//! - **Non-blocking scheduler side:** when `PresentWorker` stalls in `vkAcquireNextImageKHR`
//!   (vsync, minimize, `OUT_OF_DATE`), `try_acquire_compose_slot` NEVER blocks: it supersedes
//!   `LatestReady` only after its `compose_done_val` has retired (preventing WAW hazards), or
//!   returns `AcquireComposeOutcome::BusySkip` if GPU-busy.
//! - **Compose-slot drain recovery (v4.1 §1.9):** if an `Active` slot cannot be presented
//!   (swapchain/surface loss mid-flight), [`ComposeRing::drain_active_slot_recovery`] submits
//!   an empty semaphore-waiting batch on `present_queue` so the slot is retired and returned
//!   to `Free` without leaking!


use ash::vk;

use crate::error::PresentError;

use crate::surface::SurfaceExtent;

/// Exact number of compose ring slots (plan §3.8).
pub const COMPOSE_SLOT_COUNT: usize = 3;

/// Fixed Vulkan format for intermediate compose slots (`VK_FORMAT_R16G16B16A16_SFLOAT`).
pub const COMPOSE_SLOT_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// Ownership state of one compose ring slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    /// Available for `QueueScheduler` to acquire once `compose_done_val` & `present_done_val` retire.
    Free,
    /// Currently checked out by `QueueScheduler` for recording/submitting a compose pass.
    Composing,
    /// Composed and sitting in the single-entry mailbox awaiting `PresentWorker`.
    LatestReady,
    /// Popped by `PresentWorker` for acquire/blit/present (never touched by `QueueScheduler`).
    Active,
}

/// Reason why compose-slot drain recovery was invoked for an `Active` slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrainRecoveryReason {
    /// Window minimized (`0x0` extent) before blit commit.
    Minimized,
    /// Swapchain reported `VK_ERROR_OUT_OF_DATE_KHR` before blit commit.
    SwapchainOutOfDate,
    /// Surface reported `VK_ERROR_SURFACE_LOST_KHR` before blit commit.
    SurfaceLost,
    /// Exclusive fullscreen ownership lost before blit commit.
    FullScreenExclusiveModeLost,
    /// Present recording or submission failed mid-flight.
    SubmitFailed,
}

/// Per-slot logical metadata tracked by the pure [`MailboxStateMachine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotMeta {
    /// Slot index in `0..COMPOSE_SLOT_COUNT`.
    pub index: usize,
    /// Current ownership state.
    pub state: SlotState,
    /// `compose_timeline` value signaled by the last compose submission targeting this slot.
    pub compose_done_val: u64,
    /// `present_timeline` value signaled by the last present/drain submission reading this slot.
    pub present_done_val: u64,
    /// Optional frame token carried by the composed frame.
    pub frame_token: u64,
    /// Extent of the frame composed into this slot.
    pub extent: SurfaceExtent,
    /// Whether this frame requested tearing (`ImmediateThresholdPercent`).
    pub tear: bool,
    /// Whether this frame requested HDR10 encoding.
    pub hdr10: bool,
    /// Monotonic frame sequence number published into this slot.
    pub frame_seq: u64,
}

impl SlotMeta {
    const fn new(index: usize) -> Self {
        Self {
            index,
            state: SlotState::Free,
            compose_done_val: 0,
            present_done_val: 0,
            frame_token: 0,
            extent: SurfaceExtent::new(0, 0),
            tear: false,
            hdr10: false,
            frame_seq: 0,
        }
    }

    #[inline]
    fn is_gpu_retired(&self, compose_completed: u64, present_completed: u64) -> bool {
        self.compose_done_val <= compose_completed && self.present_done_val <= present_completed
    }
}

/// Result of a non-blocking scheduler compose-slot acquisition attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcquireComposeOutcome {
    /// Acquired `slot_index` from the `Free` pool (ready for compose without WAW).
    AcquiredFree {
        /// Slot index in `0..COMPOSE_SLOT_COUNT`.
        slot_index: usize,
    },
    /// Superseded the retired unpopped `LatestReady` mailbox slot (frame dropped cleanly).
    AcquiredSuperseded {
        /// Slot index in `0..COMPOSE_SLOT_COUNT`.
        slot_index: usize,
        /// Frame sequence number of the superseded unpresented frame.
        dropped_frame_seq: u64,
    },
    /// All non-active slots are still GPU-busy (`compose_done_val` or `present_done_val`
    /// has not retired yet); caller skips composing this frame without blocking.
    BusySkip,
}

/// Snapshot of 3-slot mailbox telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MailboxStats {
    /// Total frames published to `LatestReady`.
    pub frames_published: u64,
    /// Total frames popped by `PresentWorker` (`LatestReady` -> `Active`).
    pub frames_popped: u64,
    /// Total unpopped `LatestReady` frames superseded cleanly without blocking.
    pub frames_superseded: u64,
    /// Total compose attempts skipped (`BusySkip`) because all non-active slots were GPU-busy.
    pub frames_busy_skipped: u64,
    /// Total compose-slot drain recoveries executed (v4.1 §1.9).
    pub drain_recoveries: u64,
}

/// Pure, Vulkan-free 3-slot mailbox ownership state machine (exhaustively testable in Layer 1).
#[derive(Clone, Debug)]
pub struct MailboxStateMachine {
    slots: [SlotMeta; COMPOSE_SLOT_COUNT],
    next_frame_seq: u64,
    stats: MailboxStats,
}

impl MailboxStateMachine {
    /// Creates a new 3-slot mailbox with all 3 slots in [`SlotState::Free`].
    pub fn new() -> Self {
        Self {
            slots: [SlotMeta::new(0), SlotMeta::new(1), SlotMeta::new(2)],
            next_frame_seq: 1,
            stats: MailboxStats::default(),
        }
    }

    /// Asserts the strict 3-slot ownership partition invariants.
    pub fn assert_invariants(&self) {
        let mut free = 0usize;
        let mut composing = 0usize;
        let mut latest_ready = 0usize;
        let mut active = 0usize;
        for s in &self.slots {
            match s.state {
                SlotState::Free => free += 1,
                SlotState::Composing => composing += 1,
                SlotState::LatestReady => latest_ready += 1,
                SlotState::Active => active += 1,
            }
        }
        assert!(active <= 1, "at most 1 Active slot allowed, found {active}");
        assert!(
            latest_ready <= 1,
            "at most 1 LatestReady slot allowed, found {latest_ready}"
        );
        assert!(
            composing <= 1,
            "at most 1 Composing slot allowed, found {composing}"
        );
        if composing == 0 {
            assert!(
                free >= 1,
                "at least 1 Free slot required when idle (free={free}, ready={latest_ready}, active={active})"
            );
        }
    }

    /// Non-blocking scheduler acquire.
    ///
    /// Never blocks: selects a GPU-retired `Free` slot first, or supersedes a GPU-retired
    /// `LatestReady` slot (preventing WAW), or returns [`AcquireComposeOutcome::BusySkip`].
    pub fn try_acquire_for_compose(
        &mut self,
        compose_completed: u64,
        present_completed: u64,
    ) -> AcquireComposeOutcome {
        self.assert_invariants();
        if self.slots.iter().any(|s| s.state == SlotState::Composing) {
            self.stats.frames_busy_skipped += 1;
            return AcquireComposeOutcome::BusySkip;
        }

        // 1. Prefer a retired Free slot (pick the oldest present_done_val for LRU reuse).
        let free_pick = self
            .slots
            .iter()
            .filter(|s| {
                s.state == SlotState::Free
                    && s.is_gpu_retired(compose_completed, present_completed)
            })
            .min_by_key(|s| (s.present_done_val, s.compose_done_val))
            .map(|s| s.index);

        if let Some(idx) = free_pick {
            self.slots[idx].state = SlotState::Composing;
            self.assert_invariants();
            return AcquireComposeOutcome::AcquiredFree { slot_index: idx };
        }

        // 2. Otherwise supersede LatestReady ONLY if its compose_done_val & present_done_val retired.
        let ready_pick = self
            .slots
            .iter()
            .find(|s| {
                s.state == SlotState::LatestReady
                    && s.is_gpu_retired(compose_completed, present_completed)
            })
            .map(|s| (s.index, s.frame_seq));

        if let Some((idx, dropped_frame_seq)) = ready_pick {
            self.slots[idx].state = SlotState::Composing;
            self.stats.frames_superseded += 1;
            self.assert_invariants();
            return AcquireComposeOutcome::AcquiredSuperseded {
                slot_index: idx,
                dropped_frame_seq,
            };
        }

        // 3. Every non-active slot is still GPU-busy -> skip without blocking.
        self.stats.frames_busy_skipped += 1;
        AcquireComposeOutcome::BusySkip
    }

    /// Publishes a composed slot into `LatestReady`, demoting any previous `LatestReady`
    /// slot cleanly to `Free` (its timeline value stays recorded so WAW cannot occur).
    pub fn publish_composed(
        &mut self,
        slot_index: usize,
        compose_done_val: u64,
        extent: SurfaceExtent,
        frame_token: u64,
        tear: bool,
        hdr10: bool,
    ) -> Result<(u64, Option<u64>), PresentError> {
        if slot_index >= COMPOSE_SLOT_COUNT
            || self.slots[slot_index].state != SlotState::Composing
        {
            return Err(PresentError::InvalidArgument(format!(
                "slot {slot_index} is not in Composing state"
            )));
        }
        let mut superseded_seq = None;
        for slot in &mut self.slots {
            if slot.state == SlotState::LatestReady {
                superseded_seq = Some(slot.frame_seq);
                slot.state = SlotState::Free;
                self.stats.frames_superseded += 1;
            }
        }
        let seq = self.next_frame_seq;
        self.next_frame_seq += 1;

        let s = &mut self.slots[slot_index];
        s.state = SlotState::LatestReady;
        s.compose_done_val = compose_done_val;
        s.extent = extent;
        s.frame_token = frame_token;
        s.tear = tear;
        s.hdr10 = hdr10;
        s.frame_seq = seq;
        self.stats.frames_published += 1;
        self.assert_invariants();
        Ok((seq, superseded_seq))
    }

    /// Aborts a `Composing` slot (e.g. compose submission failed before GPU submit) back to `Free`.
    pub fn abort_composing(&mut self, slot_index: usize) {
        if slot_index < COMPOSE_SLOT_COUNT && self.slots[slot_index].state == SlotState::Composing {
            self.slots[slot_index].state = SlotState::Free;
        }
        self.assert_invariants();
    }

    /// Pops `LatestReady` -> `Active` for `PresentWorker` (returns `None` if empty or already Active).
    pub fn pop_latest_for_present(&mut self) -> Option<SlotMeta> {
        self.assert_invariants();
        if self.slots.iter().any(|s| s.state == SlotState::Active) {
            return None;
        }
        let idx = self
            .slots
            .iter()
            .position(|s| s.state == SlotState::LatestReady)?;
        self.slots[idx].state = SlotState::Active;
        self.stats.frames_popped += 1;
        let meta = self.slots[idx];
        self.assert_invariants();
        Some(meta)
    }

    /// Completes an `Active` slot after `PresentWorker` committed a blit/present (signaling
    /// `present_done_val`) and returns it to `Free`.
    pub fn complete_active(&mut self, slot_index: usize, present_done_val: u64) -> Result<(), PresentError> {
        if slot_index >= COMPOSE_SLOT_COUNT || self.slots[slot_index].state != SlotState::Active {
            return Err(PresentError::InvalidArgument(format!(
                "slot {slot_index} is not in Active state"
            )));
        }
        let s = &mut self.slots[slot_index];
        s.present_done_val = s.present_done_val.max(present_done_val);
        s.state = SlotState::Free;
        self.assert_invariants();
        Ok(())
    }

    /// Releases an `Active` slot after compose-slot drain recovery (incrementing `drain_recoveries`).
    pub fn complete_active_drained(
        &mut self,
        slot_index: usize,
        present_done_val: u64,
    ) -> Result<(), PresentError> {
        self.complete_active(slot_index, present_done_val)?;
        self.stats.drain_recoveries += 1;
        Ok(())
    }

    /// Returns a copy of all 3 slot metadata entries.
    #[inline]
    pub fn slots(&self) -> [SlotMeta; COMPOSE_SLOT_COUNT] {
        self.slots
    }

    /// Returns current telemetry counters.
    #[inline]
    pub fn stats(&self) -> MailboxStats {
        self.stats
    }

    /// Returns `true` if a `LatestReady` frame is waiting in the mailbox.
    #[inline]
    pub fn has_latest_ready(&self) -> bool {
        self.slots.iter().any(|s| s.state == SlotState::LatestReady)
    }
}

impl Default for MailboxStateMachine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mailbox_enforces_3_slot_partition_and_supersedes_only_after_retire() {
        let mut mb = MailboxStateMachine::new();
        let ext = SurfaceExtent::new(1920, 1080);

        // 1. Acquire slot 0, publish compose_val=1 -> LatestReady.
        let s0 = match mb.try_acquire_for_compose(0, 0) {
            AcquireComposeOutcome::AcquiredFree { slot_index } => slot_index,
            other => panic!("expected AcquiredFree, got {other:?}"),
        };
        mb.publish_composed(s0, 1, ext, 1, false, false).unwrap();

        // 2. PresentWorker pops s0 -> Active (stalled in vkAcquireNextImageKHR).
        let active = mb.pop_latest_for_present().expect("active slot");
        assert_eq!(active.index, s0);
        assert!(mb.pop_latest_for_present().is_none());

        // 3. Scheduler keeps running non-blockingly: acquires s1, publishes compose_val=2 -> LatestReady.
        let s1 = match mb.try_acquire_for_compose(0, 0) {
            AcquireComposeOutcome::AcquiredFree { slot_index } => slot_index,
            other => panic!("expected AcquiredFree, got {other:?}"),
        };
        assert_ne!(s1, s0);
        mb.publish_composed(s1, 2, ext, 2, false, false).unwrap();

        // 4. Scheduler acquires s2 (last Free slot), publishes compose_val=3 -> demotes s1 to Free!
        let s2 = match mb.try_acquire_for_compose(0, 0) {
            AcquireComposeOutcome::AcquiredFree { slot_index } => slot_index,
            other => panic!("expected AcquiredFree, got {other:?}"),
        };
        let (_, superseded) = mb.publish_composed(s2, 3, ext, 3, false, false).unwrap();
        assert_eq!(superseded, Some(2));

        // 5. Now s0=Active, s1=Free(compose_done=2), s2=LatestReady(compose_done=3).
        // With compose_completed=1, NEITHER s1 nor s2 has retired -> BusySkip (prevents WAW!).
        assert_eq!(
            mb.try_acquire_for_compose(1, 0),
            AcquireComposeOutcome::BusySkip
        );

        // 6. Once compose_completed=2, s1 (Free) is retired and safely reusable!
        let reused = match mb.try_acquire_for_compose(2, 0) {
            AcquireComposeOutcome::AcquiredFree { slot_index } => slot_index,
            other => panic!("expected s1 reuse, got {other:?}"),
        };
        assert_eq!(reused, s1);
        mb.publish_composed(reused, 4, ext, 4, false, false).unwrap();

        // 7. Complete active s0 via drain recovery -> returns to Free without leaking.
        mb.complete_active_drained(s0, 10).unwrap();
        assert_eq!(mb.stats().drain_recoveries, 1);

        // s0 is not reusable until present_completed >= 10.
        assert_eq!(mb.slots()[s0].state, SlotState::Free);
        assert_eq!(mb.slots()[s0].present_done_val, 10);
    }

    #[test]
    fn mailbox_supersedes_retired_latest_ready_when_free_slot_is_still_present_busy() {
        let mut mb = MailboxStateMachine::new();
        let ext = SurfaceExtent::new(1280, 720);

        // s0 -> Active, s1 -> Free (present_done=5, not yet retired), s2 -> LatestReady (compose_done=2, retired).
        let s0 = match mb.try_acquire_for_compose(0, 0) {
            AcquireComposeOutcome::AcquiredFree { slot_index } => slot_index,
            _ => unreachable!(),
        };
        mb.publish_composed(s0, 1, ext, 1, false, false).unwrap();
        let p0 = mb.pop_latest_for_present().unwrap();
        mb.complete_active(p0.index, 5).unwrap(); // s0 now Free with present_done=5

        // Now s1 -> Active
        let s1 = match mb.try_acquire_for_compose(1, 0) {
            AcquireComposeOutcome::AcquiredFree { slot_index } => slot_index,
            _ => unreachable!(),
        };
        mb.publish_composed(s1, 2, ext, 2, false, false).unwrap();
        let _p1 = mb.pop_latest_for_present().unwrap();

        // s2 -> LatestReady (compose_done=3)
        let s2 = match mb.try_acquire_for_compose(2, 0) {
            AcquireComposeOutcome::AcquiredFree { slot_index } => slot_index,
            _ => unreachable!(),
        };
        mb.publish_composed(s2, 3, ext, 3, false, false).unwrap();

        // With compose_completed=3, present_completed=0:
        // s0 is Free but present_done=5 > 0 (busy), s1 is Active, s2 is LatestReady with compose_done=3 <= 3 (retired!).
        match mb.try_acquire_for_compose(3, 0) {
            AcquireComposeOutcome::AcquiredSuperseded {
                slot_index,
                dropped_frame_seq,
            } => {
                assert_eq!(slot_index, s2);
                assert_eq!(dropped_frame_seq, 3);
            }
            other => panic!("expected AcquiredSuperseded on s2, got {other:?}"),
        }
        assert_eq!(mb.stats().frames_superseded, 1);
    }
}

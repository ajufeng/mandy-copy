//! `WaitValue` mid-list segment splitter for `RecordedCommandList`.
//!
//! When an Xbox `WaitValue32/64` appears mid-list after prior GPU work (or non-state commands
//! such as `DebugMarker`), Vulkan cannot pause a single recorded command buffer mid-flight on an
//! arbitrary GPU/CPU memory value. Instead, [`SegmentSplitter`] partitions the command stream
//! into executable [`Segment`]s at each `WaitValue` boundary, hoisting the wait predicate into
//! [`Segment::entry_wait`] and attaching a zero-allocation arena-backed [`StateSnapshot`] so
//! replay accurately restores active pipelines, Xbox `OMSetSampleMaskX` ordering, root data,
//! descriptor heaps, render targets, viewports, scissors, depth bounds, predication, and open
//! queries on the resumed segment.

use std::ops::Range;

use smallvec::SmallVec;

use crate::arena::CommandArena;
use crate::cmd::Command;
use crate::state::{StateSnapshot, TrackedState};
use crate::types::{CompareOp, GpuVa, ValueSize};

/// Hoisted `WaitValue32/64` synchronization gate preceding a [`Segment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WaitValueGate {
    pub va: GpuVa,
    pub value: u64,
    pub mask: u64,
    pub op: CompareOp,
    pub size: ValueSize,
}

impl WaitValueGate {
    /// Evaluates whether an observed memory word satisfies this wait gate.
    #[inline]
    pub const fn is_satisfied_by(self, observed: u64) -> bool {
        self.op.eval(observed, self.value, self.mask, self.size)
    }
}

/// An independently submittable slice of a [`crate::RecordedCommandList`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    /// Index range into [`crate::RecordedCommandList::commands`]. Never contains a
    /// [`Command::WaitValue`] item (any gating wait is hoisted to [`Self::entry_wait`]).
    pub command_start: usize,
    pub command_end: usize,
    /// Optional `WaitValue` gate that must be satisfied before executing this segment.
    pub entry_wait: Option<WaitValueGate>,
    /// Carried-forward pipeline/dynamic state and open queries required before executing this
    /// segment (`None` for segment 0 when no pre-wait state preceded it).
    pub entry_state: Option<StateSnapshot>,
    /// `true` if any command in `command_start..command_end` performs observable GPU work.
    pub has_gpu_work: bool,
}

impl Segment {
    /// Returns the index range into [`crate::RecordedCommandList::commands`].
    #[inline]
    pub const fn command_range(&self) -> Range<usize> {
        self.command_start..self.command_end
    }

    /// Number of commands belonging to this segment.
    #[inline]
    pub const fn command_count(&self) -> usize {
        self.command_end.saturating_sub(self.command_start)
    }
}

/// Incremental segment splitter driven during recording (zero heap allocations in steady state).
#[derive(Clone, Debug, Default)]
pub(crate) struct SegmentSplitter {
    current_start: usize,
    current_entry_wait: Option<WaitValueGate>,
    current_entry_state: Option<StateSnapshot>,
    current_has_work: bool,
    current_has_non_state: bool,
}

impl SegmentSplitter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn reset(&mut self) {
        self.current_start = 0;
        self.current_entry_wait = None;
        self.current_entry_state = None;
        self.current_has_work = false;
        self.current_has_non_state = false;
    }

    /// Records a newly appended command at `cmd_idx` in `commands`, splitting off a completed
    /// [`Segment`] into `segments` whenever a `WaitValue` boundary is crossed.
    pub(crate) fn on_command(
        &mut self,
        cmd_idx: usize,
        cmd: &Command,
        state: &mut TrackedState,
        arena: &mut CommandArena,
        segments: &mut SmallVec<[Segment; 2]>,
    ) {
        if let Command::WaitValue {
            va,
            value,
            mask,
            op,
            size,
        } = *cmd
        {
            let gate = WaitValueGate {
                va,
                value,
                mask,
                op,
                size,
            };

            if self.current_has_work
                || self.current_has_non_state
                || self.current_entry_wait.is_some()
            {
                // Close the prior segment strictly before the WaitValue command (preserving any
                // GPU work or non-state annotations like DebugMarker::BeginEvent) and carry
                // forward all tracked state into the resumed segment.
                segments.push(Segment {
                    command_start: self.current_start,
                    command_end: cmd_idx,
                    entry_wait: self.current_entry_wait,
                    entry_state: self.current_entry_state,
                    has_gpu_work: self.current_has_work,
                });
                let carried = state.snapshot(arena);
                self.current_start = cmd_idx + 1;
                self.current_entry_wait = Some(gate);
                self.current_entry_state = Some(carried);
                self.current_has_work = false;
                self.current_has_non_state = false;
            } else {
                // Leading WaitValue preceded only by pure state-binding commands (or nothing).
                // Snapshot any preceding state into `entry_state` so it is restored cleanly after
                // the wait gate is satisfied without emitting an empty segment before it.
                let carried = if cmd_idx > self.current_start {
                    Some(state.snapshot(arena))
                } else {
                    None
                };
                self.current_start = cmd_idx + 1;
                self.current_entry_wait = Some(gate);
                self.current_entry_state = carried;
            }
            return;
        }

        state.apply(cmd, arena);
        if cmd.is_gpu_work() {
            self.current_has_work = true;
            self.current_has_non_state = true;
        } else if matches!(cmd, Command::DebugMarker { .. }) {
            self.current_has_non_state = true;
        }
    }

    /// Seals the final open segment when closing a command list.
    pub(crate) fn finish(
        &mut self,
        total_commands: usize,
        segments: &mut SmallVec<[Segment; 2]>,
    ) {
        let has_tail_commands = self.current_start < total_commands;
        if segments.is_empty() || has_tail_commands || self.current_entry_wait.is_some() {
            segments.push(Segment {
                command_start: self.current_start,
                command_end: total_commands,
                entry_wait: self.current_entry_wait,
                entry_state: self.current_entry_state,
                has_gpu_work: self.current_has_work,
            });
        }
    }
}

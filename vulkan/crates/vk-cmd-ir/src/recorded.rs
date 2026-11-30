//! Immutable [`RecordedCommandList`] snapshots produced by [`crate::stream::CommandRecorder`].

use std::sync::atomic::{AtomicU64, Ordering};

use smallvec::SmallVec;

use crate::arena::{ArenaStats, CommandArena};
use crate::cmd::Command;
use crate::segment::Segment;
use crate::state::StateSnapshot;
use crate::types::CommandListType;

static NEXT_RECORDING_GEN: AtomicU64 = AtomicU64::new(1);

fn next_recording_gen() -> u64 {
    NEXT_RECORDING_GEN.fetch_add(1, Ordering::Relaxed)
}

/// Immutable, thread-safe snapshot of a recorded Xbox D3D12-X command list.
///
/// Returned inside `Arc<RecordedCommandList>` from [`crate::stream::CommandRecorder::close`]. May
/// be executed multiple times without re-recording and safely outlives its originating
/// [`crate::stream::CommandRecorder`].
#[derive(Debug)]
pub struct RecordedCommandList {
    pub(crate) list_type: CommandListType,
    pub(crate) generation: u64,
    pub(crate) arena: CommandArena,
    pub(crate) commands: Vec<Command>,
    pub(crate) segments: SmallVec<[Segment; 2]>,
    pub(crate) final_state: Option<StateSnapshot>,
}

/// Alias emphasizing immutable snapshot semantics at submission boundaries.
pub type CommandListSnapshot = RecordedCommandList;

impl RecordedCommandList {
    pub(crate) fn with_slab_bytes(list_type: CommandListType, slab_bytes: usize) -> Self {
        Self {
            list_type,
            generation: next_recording_gen(),
            arena: CommandArena::with_slab_bytes(slab_bytes),
            commands: Vec::new(),
            segments: SmallVec::new(),
            final_state: None,
        }
    }

    pub(crate) fn clear_retaining_capacity(&mut self, list_type: CommandListType) {
        self.list_type = list_type;
        self.generation = next_recording_gen();
        self.arena.reset();
        self.commands.clear();
        self.segments.clear();
        self.final_state = None;
    }

    /// Returns the D3D12-X command list type (`Direct`, `Bundle`, `Compute`, or `Copy`).
    #[inline]
    pub const fn list_type(&self) -> CommandListType {
        self.list_type
    }

    /// Returns `true` if this snapshot was recorded as a `Bundle`.
    #[inline]
    pub const fn is_bundle(&self) -> bool {
        matches!(self.list_type, CommandListType::Bundle)
    }

    /// Returns the monotonic generation ID assigned when this recording began.
    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the arena storing all slice and out-of-line command payloads for this snapshot.
    #[inline]
    pub fn arena(&self) -> &CommandArena {
        &self.arena
    }

    /// Returns the complete flat recorded command stream (including any `WaitValue` commands).
    #[inline]
    pub fn commands(&self) -> &[Command] {
        &self.commands
    }

    /// Returns the executable segments partitioned at `WaitValue` boundaries.
    #[inline]
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Returns the command slice belonging to `segment`.
    #[inline]
    pub fn segment_commands(&self, segment: &Segment) -> &[Command] {
        &self.commands[segment.command_range()]
    }

    /// Returns `true` if this list contains one or more `WaitValue` gates / mid-list splits.
    #[inline]
    pub fn has_wait_splits(&self) -> bool {
        self.segments.len() > 1 || self.segments.first().is_some_and(|s| s.entry_wait.is_some())
    }

    /// Returns the state snapshot at the end of the recorded list.
    #[inline]
    pub fn final_state(&self) -> Option<&StateSnapshot> {
        self.final_state.as_ref()
    }

    /// Returns payload arena capacity and slab-growth statistics.
    #[inline]
    pub fn arena_stats(&self) -> ArenaStats {
        self.arena.stats()
    }
}

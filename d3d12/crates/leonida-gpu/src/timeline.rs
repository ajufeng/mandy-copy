//! Diagnostics: a timeline of a few frames, or a one-shot rolling stall trace.
//!
//! Timed mode (`LEONIDA_TIMELINE_STALL_MS` unset): `LEONIDA_TIMELINE=<file>` writes
//! one timeline from the first present after `LEONIDA_TIMELINE_AT` seconds (60) on
//! and for `LEONIDA_TIMELINE_FRAMES` frames (3);
//! `LEONIDA_TIMELINE=<from s>[+<from s>..],<frames>,<file>` writes one for each of
//! the times (each in a file of its own, the second in its name): a Chrome trace
//! (JSON, for `chrome://tracing` or Perfetto) and beside it a text summary (`.txt`)
//! with the chain of work and waits each frame's present came out of.
//!
//! Stall mode (`LEONIDA_TIMELINE_STALL_MS=<positive whole ms>` alongside
//! `LEONIDA_TIMELINE=<plain path to a fresh .json file>`): arms on the first
//! title-side present after `LEONIDA_TIMELINE_AT` seconds (default 60; `0` arms
//! on the first observed present) and keeps a bounded rolling history of 65,536
//! events. The first interval between consecutive title-side presents at or
//! above the threshold closes the producer gate and detaches/writes the Chrome
//! trace JSON and sibling `.txt` summary on a background thread without
//! overwriting existing files. Stall mode keeps per-event work light: stack
//! sampling, general wait stack backtraces, GPU command-queue timestamp queries
//! and paired thread-cycle snapshots stay in timed mode, while elapsed CPU-side
//! submissions (with fence IDs), completed waits, wakeups, spans, and long list
//! calls (`>= 50 us`, with their list op, caller return site, and bound title
//! pipeline pointer) are retained. Invalid stall settings (including paths without
//! a `.json` extension or aliasing the sibling `.txt`) warn once and leave tracing
//! off. `LEONIDA_TIMELINE_FRAMES` applies only to timed captures.
//!
//! What is recorded while it runs, by every thread:
//! - spans of ours ([`span`]): the title's calls, the submitting thread's
//!   stages, the relay's, the pools' jobs, texture and streaming work;
//! - waits and the wake-ups that end them ([`hooks`]): the functions the
//!   title's threads wait with (its imports are bound to wrappers) and those
//!   our own code does (the entries of our own import table: every contended
//!   lock, condition and park of the standard library is a `WaitOnAddress`),
//!   each with the thread that woke it and where it waited (stack sites in timed
//!   mode);
//! - kernel calls on the address space that took long;
//! - CPU-side submissions with fence IDs, plus on-card execution timestamps in timed
//!   mode.
//!
//! Without the variable nothing is wrapped and a span is one load of a
//! flag; a build without `diagnostics` has nothing of it.

#[cfg(all(windows, feature = "diagnostics"))]
mod hooks;
#[cfg(all(windows, feature = "diagnostics"))]
mod record;
#[cfg(all(windows, feature = "diagnostics"))]
mod report;

#[cfg(all(windows, feature = "diagnostics"))]
pub use hooks::import;
#[cfg(all(windows, feature = "diagnostics"))]
pub use record::{Span, span};
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) use record::{
    called_from_list, card_wait, on, polled, presented, sent, ticks, timed_on, title_thread, told,
};

/// A span of ours: from where it is made until it is dropped.
#[cfg(not(all(windows, feature = "diagnostics")))]
pub struct Span;

#[cfg(not(all(windows, feature = "diagnostics")))]
impl Span {
    /// The span ends here and another begins.
    #[inline(always)]
    pub fn next(&mut self, _name: &'static str) {}

    /// The span ends here.
    #[inline(always)]
    pub fn end(self) {}
}

/// A span named `name`.
#[cfg(not(all(windows, feature = "diagnostics")))]
#[inline(always)]
pub fn span(_name: &'static str) -> Span {
    Span
}

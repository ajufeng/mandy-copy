//! Acyclic [`SubmitGate`] seam allowing upper crates (such as pipeline compile gates) to
//! coordinate queue submissions strictly on physical `VkQueue` owner threads without
//! creating a circular dependency in the workspace crate DAG.
//!
//! The Level 0 `QueueScheduler` actor NEVER invokes [`SubmitGate::enter_submit`]; only
//! dedicated per-physical-`VkQueue` owner threads acquire the guard strictly around
//! `vkQueueSubmit2` and `vkQueueBindSparse`.

use std::fmt;

/// Private marker trait allowing [`SubmitGateGuard`] to hold any borrowed or owned RAII
/// release guard (including `!Send` mutex/condvar guards) with lifetime `'a`.
trait SubmitGateToken {}

impl<T> SubmitGateToken for T {}

struct DropFn<F: FnOnce()>(Option<F>);

impl<F: FnOnce()> Drop for DropFn<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

/// RAII guard returned by [`SubmitGate::enter_submit`].
///
/// Held strictly across a single `vkQueueSubmit2` or `vkQueueBindSparse` call on a
/// physical `VkQueue` owner thread and dropped immediately once the driver call returns.
///
/// [`Self::noop`] constructs a zero-allocation guard for ungated execution.
pub struct SubmitGateGuard<'a> {
    _inner: Option<Box<dyn SubmitGateToken + 'a>>,
}

impl<'a> SubmitGateGuard<'a> {
    /// Constructs a zero-allocation no-op guard.
    #[inline]
    pub const fn noop() -> Self {
        Self { _inner: None }
    }

    /// Wraps any borrowed or owned RAII guard token whose `Drop` signals submit exit.
    #[inline]
    pub fn new<T: 'a>(guard: T) -> Self {
        Self {
            _inner: Some(Box::new(guard)),
        }
    }

    /// Constructs a guard that invokes `on_drop` when dropped.
    #[inline]
    pub fn from_drop<F: FnOnce() + 'a>(on_drop: F) -> Self {
        Self {
            _inner: Some(Box::new(DropFn(Some(on_drop)))),
        }
    }

    /// Returns `true` if this guard is a zero-allocation no-op guard.
    #[inline]
    pub fn is_noop(&self) -> bool {
        self._inner.is_none()
    }
}

impl fmt::Debug for SubmitGateGuard<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubmitGateGuard")
            .field("active", &self._inner.is_some())
            .finish()
    }
}

/// Lightweight acyclic submission gate plugged into physical `VkQueue` owner threads.
///
/// Implementations mediate between off-scheduler pipeline compilation and queue submission
/// (for example, wrapping an adaptive compile gate) while keeping `vk-scheduler` strictly
/// below pipeline-management crates in the dependency graph.
pub trait SubmitGate: Send + Sync {
    /// Enters a queue submission region on the calling physical `VkQueue` owner thread.
    ///
    /// May block the calling owner thread until it is safe to invoke `vkQueueSubmit2` or
    /// `vkQueueBindSparse`. The returned [`SubmitGateGuard`] is dropped immediately after
    /// the driver submission call returns.
    fn enter_submit(&self) -> SubmitGateGuard<'_>;
}

/// Default pass-through [`SubmitGate`] that never blocks and performs zero allocations.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopSubmitGate;

impl SubmitGate for NoopSubmitGate {
    #[inline]
    fn enter_submit(&self) -> SubmitGateGuard<'_> {
        SubmitGateGuard::noop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingGate {
        entered: Arc<AtomicUsize>,
        exited: Arc<AtomicUsize>,
    }

    impl SubmitGate for CountingGate {
        fn enter_submit(&self) -> SubmitGateGuard<'_> {
            self.entered.fetch_add(1, Ordering::AcqRel);
            let exited = Arc::clone(&self.exited);
            SubmitGateGuard::from_drop(move || {
                exited.fetch_add(1, Ordering::Release);
            })
        }
    }

    #[test]
    fn noop_submit_gate_returns_noop_guard() {
        let gate = NoopSubmitGate;
        let guard = gate.enter_submit();
        assert!(guard.is_noop());
    }

    #[test]
    fn custom_submit_gate_invokes_drop_on_exit() {
        let entered = Arc::new(AtomicUsize::new(0));
        let exited = Arc::new(AtomicUsize::new(0));
        let gate = CountingGate {
            entered: Arc::clone(&entered),
            exited: Arc::clone(&exited),
        };
        {
            let guard = gate.enter_submit();
            assert!(!guard.is_noop());
            assert_eq!(entered.load(Ordering::Acquire), 1);
            assert_eq!(exited.load(Ordering::Acquire), 0);
        }
        assert_eq!(exited.load(Ordering::Acquire), 1);
    }
}

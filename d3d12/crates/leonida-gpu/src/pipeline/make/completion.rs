use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Threading::{
    GetCurrentThread, GetCurrentThreadId, OpenThread, SetThreadPriority, THREAD_PRIORITY_NORMAL,
    THREAD_SET_LIMITED_INFORMATION,
};

/// Only this pipeline's waiters need to recheck its OnceLock. After
/// readmet3xt-lab/foxhound effe3e3 (JokerAttack), GPL-3.0.
#[derive(Default)]
pub(super) struct Completion {
    state: Mutex<State>,
    done: Condvar,
}

#[derive(Default)]
struct State {
    waiters: usize,
    worker: Option<Worker>,
}

struct Worker {
    id: u32,
    base: i32,
    boosted: bool,
}

impl Worker {
    /// Build must withdraw the ID under the same lock before changing jobs
    /// or exiting. Never give a pseudo-handle to another thread.
    fn boost(&mut self, on: bool) {
        if self.boosted == on {
            return;
        }
        // SAFETY: the Build guard keeps the worker live under the lock.
        unsafe {
            let thread = OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, self.id);
            if !thread.is_null() {
                if SetThreadPriority(
                    thread,
                    if on {
                        THREAD_PRIORITY_NORMAL
                    } else {
                        self.base
                    },
                ) != 0
                {
                    self.boosted = on;
                }
                CloseHandle(thread);
            }
        }
    }
}

impl Completion {
    pub(super) fn notify(&self) {
        // Pair publication with the predicate check before the waiter parks.
        let _held = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.done.notify_all();
    }

    pub(super) fn wait(&self, began: Instant, budget: Duration, mut made: impl FnMut() -> bool) {
        // Drop `state` first: the waiter's destructor takes the same lock.
        let mut waiter = None;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !made() {
            let left = budget.saturating_sub(began.elapsed());
            if left.is_zero() {
                break;
            }
            if waiter.is_none() {
                waiter = Some(self.join(&mut state));
                // The Win32 priority call can consume the remaining budget,
                // and the OnceLock may have been published in the meantime.
                continue;
            }
            state = self
                .done
                .wait_timeout(state, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    fn join(&self, state: &mut State) -> Waiter<'_> {
        if state.waiters == 0
            && let Some(worker) = &mut state.worker
        {
            worker.boost(true);
        }
        state.waiters += 1;
        Waiter(self)
    }

    /// A synchronous caller may wait in OnceLock instead of on the condvar.
    pub(super) fn demand(&self) -> Waiter<'_> {
        self.join(&mut self.state.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Only live callers donate priority. Queuing a cold backlog or running
    /// out of wait budget must not leave the whole worker pool boosted.
    pub(super) fn build(&self, base: i32, make: impl FnOnce()) {
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let boosted = state.waiters != 0 && set_current(THREAD_PRIORITY_NORMAL);
            state.worker = Some(Worker {
                // SAFETY: plain query on the calling worker.
                id: unsafe { GetCurrentThreadId() },
                base,
                boosted,
            });
        }
        let _active = Build(self);
        make();
    }
}

pub(super) fn set_current(priority: i32) -> bool {
    // SAFETY: the pseudo-handle is used only on the calling thread.
    unsafe { SetThreadPriority(GetCurrentThread(), priority) != 0 }
}

pub(super) struct Waiter<'a>(&'a Completion);

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.waiters -= 1;
        if state.waiters == 0
            && let Some(worker) = &mut state.worker
        {
            worker.boost(false);
        }
    }
}

struct Build<'a>(&'a Completion);

impl Drop for Build<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(worker) = state.worker.take()
            && worker.boosted
        {
            set_current(worker.base);
        }
    }
}

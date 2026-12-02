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
    state: Mutex<Demand>,
    done: Condvar,
}

#[derive(Default)]
enum Demand {
    #[default]
    Background,
    /// Valid only while the worker owns its Build guard.
    Running(u32),
    Requested,
}

impl Completion {
    pub(super) fn notify(&self) {
        // Pair publication with the predicate check before the waiter parks.
        let _held = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.done.notify_all();
    }

    pub(super) fn wait(&self, began: Instant, budget: Duration, mut made: impl FnMut() -> bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !made() {
            let left = budget.saturating_sub(began.elapsed());
            if left.is_zero() {
                break;
            }
            state = self
                .done
                .wait_timeout(state, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    pub(super) fn request(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Demand::Running(id) = *state {
            // SAFETY: Build must take this lock to withdraw its ID before the
            // worker can change jobs or exit. Never share a pseudo-handle.
            unsafe {
                let thread = OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, id);
                if !thread.is_null() {
                    SetThreadPriority(thread, THREAD_PRIORITY_NORMAL);
                    CloseHandle(thread);
                }
            }
        }
        *state = Demand::Requested;
    }

    /// A request can precede dequeue, race registration, or arrive in the
    /// driver call. The same lock orders all three with restoration.
    pub(super) fn build(&self, base: i32, make: impl FnOnce()) {
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(*state, Demand::Requested) {
                set_current(THREAD_PRIORITY_NORMAL);
            } else {
                // SAFETY: plain query on the calling worker.
                *state = Demand::Running(unsafe { GetCurrentThreadId() });
            }
        }
        let _active = Build {
            completion: self,
            base,
        };
        make();
    }
}

pub(super) fn set_current(priority: i32) {
    // SAFETY: the pseudo-handle is used only on the calling thread.
    unsafe { SetThreadPriority(GetCurrentThread(), priority) };
}

struct Build<'a> {
    completion: &'a Completion,
    base: i32,
}

impl Drop for Build<'_> {
    fn drop(&mut self) {
        let mut state = self
            .completion
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if matches!(*state, Demand::Requested) {
            set_current(self.base);
        }
        *state = Demand::Background;
    }
}

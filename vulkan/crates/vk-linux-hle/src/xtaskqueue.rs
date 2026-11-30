//! `XTaskQueue` engine backing [`crate::xgameruntime`]:
//! - Concurrent multi-worker `ThreadPool` (2 workers), single-worker `SerializedThreadPool`,
//!   `Manual`, and `Immediate` (including lazily-spawned timer worker for delayed callbacks).
//! - Per-worker persistent [`GuestThreadContext`] + weak [`HleHostState`] activation (zero
//!   per-callback TEB/PEB/TLS heap churn and zero strong `Arc` teardown cycles).
//! - Synchronization-safe `XTaskQueueTerminate` for both `wait = true` (waits for all workers
//!   and in-flight `Manual` dispatchers) and `wait = false` (deferred finisher invokes the
//!   termination callback only after every worker and in-flight callback has finished).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashMap;
use vk_d3d12x::{E_FAIL, HResult, S_OK};
use vk_linux_loader::GuestThreadContext;

use crate::abi::INFINITE;
use crate::host_state::{HleHostState, current_tid_u32};
use crate::xgameruntime::{
    E_ABORT, XTASK_QUEUE_DISPATCH_MANUAL, XTASK_QUEUE_DISPATCH_SERIALIZED_THREAD_POOL,
    XTASK_QUEUE_DISPATCH_THREAD_POOL, XTASK_QUEUE_PORT_COMPLETION, XTASK_QUEUE_PORT_WORK,
    XTaskQueueCallback, XTaskQueueTerminatedCallback,
};

const THREAD_POOL_WORKERS: usize = 2;

pub(crate) struct QueuedItem {
    pub(crate) due: Instant,
    pub(crate) context: usize,
    pub(crate) callback: XTaskQueueCallback,
}

struct ActiveCallbackGuard<'a> {
    port: &'a PortInner,
    _host_frame: crate::threads::HostFrameGuard,
}

impl<'a> ActiveCallbackGuard<'a> {
    fn enter(port: &'a PortInner) -> Self {
        let mut active = port.active_callbacks.lock();
        *active = active.saturating_add(1);
        Self {
            port,
            _host_frame: crate::threads::enter_host_frame(),
        }
    }
}

impl Drop for ActiveCallbackGuard<'_> {
    fn drop(&mut self) {
        let mut active = self.port.active_callbacks.lock();
        *active = active.saturating_sub(1);
        if *active == 0 {
            self.port.idle_cv.notify_all();
        }
    }
}

pub(crate) struct PortInner {
    pub(crate) mode: u32,
    items: Mutex<Vec<QueuedItem>>,
    cv: Condvar,
    pub(crate) terminated: AtomicBool,
    workers: Mutex<Vec<JoinHandle<()>>>,
    active_callbacks: Mutex<usize>,
    idle_cv: Condvar,
}

impl PortInner {
    fn new(mode: u32) -> Arc<Self> {
        Arc::new(Self {
            mode,
            items: Mutex::new(Vec::new()),
            cv: Condvar::new(),
            terminated: AtomicBool::new(false),
            workers: Mutex::new(Vec::new()),
            active_callbacks: Mutex::new(0),
            idle_cv: Condvar::new(),
        })
    }

    pub(crate) fn push(&self, item: QueuedItem) -> HResult {
        if self.terminated.load(Ordering::Acquire) {
            return E_ABORT;
        }
        let mut items = self.items.lock();
        if self.terminated.load(Ordering::Acquire) {
            return E_ABORT;
        }
        items.push(item);
        self.cv.notify_one();
        S_OK
    }

    pub(crate) fn ensure_delay_worker(
        self: &Arc<Self>,
        host_weak: Weak<HleHostState>,
    ) -> Result<(), HResult> {
        let mut workers = self.workers.lock();
        if !workers.is_empty() {
            return Ok(());
        }
        if self.terminated.load(Ordering::Acquire) {
            return Err(E_ABORT);
        }
        let h = spawn_single_worker(self, host_weak, "leonida-xtaskqueue-delay")?;
        workers.push(h);
        Ok(())
    }

    fn pop_ready_locked(items: &mut Vec<QueuedItem>, now: Instant) -> Option<QueuedItem> {
        let pos = items.iter().position(|it| it.due <= now)?;
        Some(items.remove(pos))
    }

    fn earliest_due_locked(items: &[QueuedItem]) -> Option<Instant> {
        items.iter().map(|it| it.due).min()
    }

    pub(crate) fn dispatch_one(&self, timeout_ms: u32) -> bool {
        if self.mode != XTASK_QUEUE_DISPATCH_MANUAL {
            return false;
        }
        let deadline = if timeout_ms == INFINITE {
            None
        } else {
            Instant::now().checked_add(Duration::from_millis(u64::from(timeout_ms)))
        };

        let item = {
            let mut items = self.items.lock();
            loop {
                let now = Instant::now();
                if let Some(ready) = Self::pop_ready_locked(&mut items, now) {
                    break Some((ready, false));
                }
                if self.terminated.load(Ordering::Acquire) {
                    if !items.is_empty() {
                        break Some((items.remove(0), true));
                    }
                    break None;
                }
                let next_due = Self::earliest_due_locked(&items);
                let wait_until = match (deadline, next_due) {
                    (Some(d), Some(n)) => Some(d.min(n)),
                    (Some(d), None) => Some(d),
                    (None, Some(n)) => Some(n),
                    (None, None) => None,
                };
                match wait_until {
                    Some(until) if until <= now => {
                        if deadline.is_some_and(|d| now >= d) {
                            break None;
                        }
                    }
                    Some(until) => {
                        let _ = self.cv.wait_until(&mut items, until);
                        if deadline.is_some_and(|d| Instant::now() >= d) {
                            if let Some(ready) = Self::pop_ready_locked(&mut items, Instant::now()) {
                                break Some((ready, false));
                            }
                            break None;
                        }
                    }
                    None => {
                        self.cv.wait(&mut items);
                    }
                }
            }
        };

        if let Some((it, canceled)) = item {
            let _guard = ActiveCallbackGuard::enter(self);
            // SAFETY: Guest submitted a valid `extern "win64"` callback + context.
            unsafe { (it.callback)(it.context as *mut c_void, u8::from(canceled)) };
            true
        } else {
            false
        }
    }

    pub(crate) fn invoke_immediate(&self, callback: XTaskQueueCallback, context: *mut c_void) {
        let _guard = ActiveCallbackGuard::enter(self);
        // SAFETY: Guest submitted a valid `extern "win64"` callback + context.
        unsafe { callback(context, 0) };
    }

    fn signal_terminate(&self) {
        self.terminated.store(true, Ordering::Release);
        self.cv.notify_all();
    }

    fn drain_and_wait_idle(&self) {
        self.signal_terminate();
        let handles: Vec<JoinHandle<()>> = std::mem::take(&mut *self.workers.lock());
        let cur_id = thread::current().id();
        for h in handles {
            if h.thread().id() != cur_id {
                let _ = h.join();
            }
        }
        // Drain any remaining queued items as canceled (covers `Manual` and non-worker ports).
        loop {
            let next = {
                let mut items = self.items.lock();
                if items.is_empty() {
                    None
                } else {
                    Some(items.remove(0))
                }
            };
            let Some(it) = next else {
                break;
            };
            let _guard = ActiveCallbackGuard::enter(self);
            // SAFETY: Guest submitted a valid `extern "win64"` callback + context.
            unsafe { (it.callback)(it.context as *mut c_void, 1) };
        }
        // Wait for any in-flight callbacks (e.g. `Manual` dispatchers on other threads) to finish.
        let mut active = self.active_callbacks.lock();
        while *active > 0 {
            self.idle_cv.wait(&mut active);
        }
    }
}

/// Allocates a [`GuestThreadContext`] for an `XTaskQueue` worker or async-termination thread,
/// cloning the current process's static TLS templates from `host_weak` when still alive.
fn build_worker_guest_context(host_weak: &Weak<HleHostState>) -> GuestThreadContext {
    let (image_base, pid, tls_templates) = match host_weak.upgrade() {
        Some(h) => (
            h.modules.lock().main_module_handle() as u64,
            u64::from(h.process_id),
            h.static_tls_templates.lock().clone(),
        ),
        None => (0, u64::from(std::process::id()), Vec::new()),
    };
    GuestThreadContext::new_with_tls_modules(
        image_base,
        pid,
        u64::from(current_tid_u32()),
        &tls_templates,
    )
}

fn spawn_single_worker(
    port: &Arc<PortInner>,
    host_weak: Weak<HleHostState>,
    name: &str,
) -> Result<JoinHandle<()>, HResult> {
    let port_bg = Arc::clone(port);
    thread::Builder::new()
        .name(name.to_string())
        .spawn(move || {
            // Allocate ONE persistent GuestThreadContext per worker thread (zero per-callback
            // TEB/PEB/TLS allocation churn) and activate a weak host guard (zero strong cycle).
            let mut ctx = build_worker_guest_context(&host_weak);
            let _hle_guard = HleHostState::activate_weak(host_weak);

            loop {
                let next = {
                    let mut items = port_bg.items.lock();
                    loop {
                        let now = Instant::now();
                        if let Some(ready) = PortInner::pop_ready_locked(&mut items, now) {
                            break Some((ready, false));
                        }
                        if port_bg.terminated.load(Ordering::Acquire) {
                            if !items.is_empty() {
                                break Some((items.remove(0), true));
                            }
                            break None;
                        }
                        match PortInner::earliest_due_locked(&items) {
                            Some(until) => {
                                let _ = port_bg.cv.wait_until(&mut items, until);
                            }
                            None => {
                                port_bg.cv.wait(&mut items);
                            }
                        }
                    }
                };
                let Some((item, canceled)) = next else {
                    break;
                };
                let _active = ActiveCallbackGuard::enter(&port_bg);
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                let _gs = vk_os_pal::ScopedGuestGs::enter(ctx.teb_mut()).ok();
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                let _ = &mut ctx;

                // SAFETY: Guest submitted a valid `extern "win64"` callback + context.
                unsafe { (item.callback)(item.context as *mut c_void, u8::from(canceled)) };
            }
        })
        .map_err(|_| E_FAIL)
}

fn spawn_port_workers(port: &Arc<PortInner>, host_weak: Weak<HleHostState>) -> Result<(), HResult> {
    let count = match port.mode {
        XTASK_QUEUE_DISPATCH_THREAD_POOL => THREAD_POOL_WORKERS,
        XTASK_QUEUE_DISPATCH_SERIALIZED_THREAD_POOL => 1,
        _ => return Ok(()),
    };
    let mut handles = Vec::with_capacity(count);
    for _ in 0..count {
        match spawn_single_worker(port, host_weak.clone(), "leonida-xtaskqueue-worker") {
            Ok(h) => handles.push(h),
            Err(hr) => {
                port.signal_terminate();
                for prev in handles {
                    let _ = prev.join();
                }
                return Err(hr);
            }
        }
    }
    *port.workers.lock() = handles;
    Ok(())
}

pub(crate) struct TaskQueueObject {
    pub(crate) work: Arc<PortInner>,
    pub(crate) completion: Arc<PortInner>,
    pub(crate) host_weak: Weak<HleHostState>,
    finishers: Mutex<Vec<JoinHandle<()>>>,
}

impl TaskQueueObject {
    pub(crate) fn create(
        work_mode: u32,
        completion_mode: u32,
        host_weak: Weak<HleHostState>,
    ) -> Result<Arc<Self>, HResult> {
        let work = PortInner::new(work_mode);
        let completion = PortInner::new(completion_mode);
        spawn_port_workers(&work, host_weak.clone())?;
        if let Err(hr) = spawn_port_workers(&completion, host_weak.clone()) {
            work.drain_and_wait_idle();
            return Err(hr);
        }
        Ok(Arc::new(Self {
            work,
            completion,
            host_weak,
            finishers: Mutex::new(Vec::new()),
        }))
    }

    pub(crate) fn port(&self, port: u32) -> Option<&Arc<PortInner>> {
        match port {
            XTASK_QUEUE_PORT_WORK => Some(&self.work),
            XTASK_QUEUE_PORT_COMPLETION => Some(&self.completion),
            _ => None,
        }
    }

    pub(crate) fn terminate(
        self: &Arc<Self>,
        wait: bool,
        context: *mut c_void,
        callback: Option<XTaskQueueTerminatedCallback>,
    ) -> HResult {
        self.work.signal_terminate();
        self.completion.signal_terminate();

        if wait {
            self.work.drain_and_wait_idle();
            self.completion.drain_and_wait_idle();
            if let Some(cb) = callback {
                let _host_frame = crate::threads::enter_host_frame();
                // SAFETY: All workers & in-flight callbacks have completed; guest supplied valid cb.
                unsafe { cb(context) };
            }
            return S_OK;
        }

        // Asynchronous termination (`wait == false`): invoke `callback` ONLY AFTER all workers
        // and in-flight callbacks on both ports have completely finished!
        let q = Arc::clone(self);
        let ctx_addr = context as usize;
        let host_weak = self.host_weak.clone();
        match thread::Builder::new()
            .name("leonida-xtaskqueue-term".to_string())
            .spawn(move || {
                // Install guest TEB/TLS (`ScopedGuestGs`) and weak `ActiveHleGuard` BEFORE
                // draining Manual-port canceled callbacks or invoking `callback(ctx)`.
                let mut guest_ctx = build_worker_guest_context(&host_weak);
                let _hle_guard = HleHostState::activate_weak(host_weak);
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                let _gs = vk_os_pal::ScopedGuestGs::enter(guest_ctx.teb_mut()).ok();
                #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
                let _ = &mut guest_ctx;

                q.work.drain_and_wait_idle();
                q.completion.drain_and_wait_idle();
                if let Some(cb) = callback {
                    let _host_frame = crate::threads::enter_host_frame();
                    // SAFETY: All callbacks & workers have drained; guest supplied valid cb.
                    unsafe { cb(ctx_addr as *mut c_void) };
                }
            }) {
            Ok(h) => {
                self.finishers.lock().push(h);
                S_OK
            }
            Err(_) => E_FAIL,
        }
    }

    pub(crate) fn shutdown_sync(&self) {
        self.work.drain_and_wait_idle();
        self.completion.drain_and_wait_idle();
        let finishers = std::mem::take(&mut *self.finishers.lock());
        let cur_id = thread::current().id();
        for h in finishers {
            if h.thread().id() != cur_id {
                let _ = h.join();
            }
        }
    }
}

impl Drop for TaskQueueObject {
    fn drop(&mut self) {
        self.shutdown_sync();
    }
}

/// Host-owned registry of live `XTaskQueue` handles, cleaned up on [`HleHostState::drop`].
pub struct TaskQueueTable {
    next_handle: usize,
    handles: FxHashMap<usize, Arc<TaskQueueObject>>,
}

impl Default for TaskQueueTable {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskQueueTable {
    pub(crate) fn new() -> Self {
        Self {
            next_handle: 0x5100_0000,
            handles: FxHashMap::default(),
        }
    }

    pub(crate) fn insert(&mut self, obj: Arc<TaskQueueObject>) -> usize {
        let h = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(8);
        if self.next_handle == 0 {
            self.next_handle = 0x5100_0000;
        }
        self.handles.insert(h, obj);
        h
    }

    pub(crate) fn get(&self, handle: usize) -> Option<Arc<TaskQueueObject>> {
        self.handles.get(&handle).cloned()
    }

    pub(crate) fn remove(&mut self, handle: usize) -> Option<Arc<TaskQueueObject>> {
        self.handles.remove(&handle)
    }

    /// Terminates and joins all remaining `XTaskQueue` workers & finishers during host teardown.
    pub(crate) fn shutdown_all(&mut self) {
        let all: Vec<Arc<TaskQueueObject>> = self.handles.drain().map(|(_, q)| q).collect();
        for q in all {
            q.shutdown_sync();
        }
    }
}

//! Scoped host state backing Wave 7B Win32/UCRT/NTUser/Threadpool/BCrypt shims.
//!
//! Owned by [`crate::host_state::HleHostState`] so every stream, fd, threadpool worker,
//! window handle, and callback registry is cleanly torn down when the host drops.

use std::collections::VecDeque;
use std::fs::File;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashMap;

/// Underlying backing for a UCRT `FILE*` stream.
pub(crate) enum CrtStreamBacking {
    Disk { file: File, writable: bool },
}

/// Per-stream reentrant lock backing UCRT `_lock_file` / `_unlock_file`.
pub(crate) struct StreamReentrantLock {
    state: Mutex<(u32, u32)>, // (owner_tid, depth)
    cv: Condvar,
}

impl StreamReentrantLock {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new((0, 0)),
            cv: Condvar::new(),
        }
    }

    pub(crate) fn lock(&self, tid: u32) {
        let mut st = self.state.lock();
        while st.0 != 0 && st.0 != tid {
            self.cv.wait(&mut st);
        }
        st.0 = tid;
        st.1 = st.1.saturating_add(1);
    }

    pub(crate) fn unlock(&self, tid: u32) {
        let mut st = self.state.lock();
        if st.0 != tid || st.1 == 0 {
            return;
        }
        st.1 -= 1;
        if st.1 == 0 {
            st.0 = 0;
            self.cv.notify_one();
        }
    }
}

/// Mutable state of one UCRT `FILE*` stream.
pub(crate) struct CrtFileInner {
    pub backing: CrtStreamBacking,
    pub eof: bool,
    pub error: bool,
    pub ungot_bytes: Vec<u8>,
    pub ungot_wchars: Vec<u16>,
    pub file_lock: Arc<StreamReentrantLock>,
}

/// Stable heap-backed `FILE*` record whose address is handed to guest code.
pub(crate) struct CrtStreamHandle {
    pub _raw_slot: Box<[u64; 8]>,
    pub inner: Arc<Mutex<CrtFileInner>>,
}

/// Low-level CRT file descriptor (`_open` / `_wopen` / `_read` / `_write` / `_close` / `_lseeki64`).
pub(crate) struct CrtFdEntry {
    pub file: File,
    pub writable: bool,
}

/// Synchronized work queue state for one persistent `PTP_WORK` worker thread.
pub(crate) struct WorkQueueState {
    pub queued: usize,
    pub running: usize,
    pub shutdown: bool,
}

/// One Win32 threadpool work item (`CreateThreadpoolWork` / `SubmitThreadpoolWork`).
pub(crate) struct ThreadpoolWorkState {
    pub callback: usize,
    pub context: usize,
    pub queue: Mutex<WorkQueueState>,
    pub wake_cv: Condvar,
    pub done_cv: Condvar,
    pub worker: Mutex<Option<JoinHandle<()>>>,
}

impl ThreadpoolWorkState {
    pub(crate) fn new(callback: usize, context: usize) -> Arc<Self> {
        Arc::new(Self {
            callback,
            context,
            queue: Mutex::new(WorkQueueState {
                queued: 0,
                running: 0,
                shutdown: false,
            }),
            wake_cv: Condvar::new(),
            done_cv: Condvar::new(),
            worker: Mutex::new(None),
        })
    }

    pub(crate) fn wait_all(&self, cancel_pending: bool) {
        let mut q = self.queue.lock();
        if cancel_pending {
            q.queued = 0;
        }
        while q.queued > 0 || q.running > 0 {
            self.done_cv.wait(&mut q);
        }
    }

    pub(crate) fn shutdown_and_join(&self) {
        {
            let mut q = self.queue.lock();
            q.queued = 0;
            q.shutdown = true;
            self.wake_cv.notify_all();
        }
        let handle = self.worker.lock().take();
        if let Some(h) = handle
            && h.thread().id() != std::thread::current().id()
        {
            let _ = h.join();
        }
    }
}

/// Unified schedule + active-callback state for a Win32 threadpool timer (`SetThreadpoolTimer`).
#[derive(Clone, Debug)]
pub(crate) struct TimerCore {
    pub next_fire: Option<Instant>,
    pub period: Option<Duration>,
    pub generation: u64,
    pub active_callbacks: usize,
    pub shutdown: bool,
}

/// One Win32 threadpool timer (`CreateThreadpoolTimer` / `SetThreadpoolTimer`).
pub(crate) struct ThreadpoolTimerState {
    pub callback: usize,
    pub context: usize,
    pub core: Mutex<TimerCore>,
    pub wake_cv: Condvar,
    pub done_cv: Condvar,
    pub worker: Mutex<Option<JoinHandle<()>>>,
}

impl ThreadpoolTimerState {
    pub(crate) fn new(callback: usize, context: usize) -> Arc<Self> {
        Arc::new(Self {
            callback,
            context,
            core: Mutex::new(TimerCore {
                next_fire: None,
                period: None,
                generation: 0,
                active_callbacks: 0,
                shutdown: false,
            }),
            wake_cv: Condvar::new(),
            done_cv: Condvar::new(),
            worker: Mutex::new(None),
        })
    }

    pub(crate) fn wait_callbacks(&self, cancel_pending: bool) {
        let mut c = self.core.lock();
        if cancel_pending {
            c.next_fire = None;
            c.period = None;
            c.generation = c.generation.wrapping_add(1);
            self.wake_cv.notify_all();
        }
        while c.active_callbacks > 0 {
            self.done_cv.wait(&mut c);
        }
    }

    pub(crate) fn shutdown_and_join(&self) {
        {
            let mut c = self.core.lock();
            c.shutdown = true;
            c.next_fire = None;
            c.period = None;
            c.generation = c.generation.wrapping_add(1);
            self.wake_cv.notify_all();
        }
        let handle = self.worker.lock().take();
        if let Some(h) = handle
            && h.thread().id() != std::thread::current().id()
        {
            let _ = h.join();
        }
    }
}

/// Win32 `MSG` structure (48 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Win32Msg {
    pub hwnd: usize,
    pub message: u32,
    pub _pad0: u32,
    pub wparam: usize,
    pub lparam: isize,
    pub time: u32,
    pub pt_x: i32,
    pub pt_y: i32,
    pub _pad1: u32,
}

/// Registered synthetic NTUser window tracked by `CreateWindowExA` / `CreateWindowExW`.
pub(crate) struct NtUserWindow {
    pub wnd_proc: usize,
    pub title: String,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub visible: bool,
    pub closed: bool,
    pub queue: VecDeque<Win32Msg>,
}

/// Registered app lifecycle notification `(cookie, routine, context)`.
pub(crate) type AppNotificationEntry = (usize, usize, usize);

/// Consolidated scoped host state for Wave 7B shims.
pub(crate) struct Win32ExtState {
    pub crt_streams: FxHashMap<usize, CrtStreamHandle>,
    pub crt_fds: FxHashMap<i32, Arc<Mutex<CrtFdEntry>>>,
    pub next_crt_fd: i32,
    pub crt_fmode: i32,
    pub crt_new_handler: usize,
    pub crt_new_mode: i32,
    pub crt_invalid_param_handler: usize,
    pub crt_quick_exit_cbs: Vec<usize>,
    pub crt_tls_atexit_cb: usize,
    pub cwd_relative: String,
    pub tp_works: FxHashMap<usize, Arc<ThreadpoolWorkState>>,
    pub tp_timers: FxHashMap<usize, Arc<ThreadpoolTimerState>>,
    pub next_tp_handle: usize,
    pub unhandled_exception_filter: usize,
    pub thread_priorities: FxHashMap<u32, i32>,
    pub thread_affinities: FxHashMap<u32, usize>,
    pub debug_output: Vec<String>,
    pub app_state_notifications: Vec<AppNotificationEntry>,
    pub app_constrained_notifications: Vec<AppNotificationEntry>,
    pub next_cookie: usize,
    pub ntuser_classes: FxHashMap<String, usize>,
    pub ntuser_atoms: FxHashMap<u16, String>,
    pub next_atom: u16,
    pub ntuser_windows: FxHashMap<usize, NtUserWindow>,
    pub ntuser_display_extent: Option<(i32, i32)>,
    pub next_hwnd: usize,
    pub bcrypt_algs: FxHashMap<usize, String>,
    pub next_bcrypt_handle: usize,
    pub pointer_cookie: AtomicUsize,
}

impl Win32ExtState {
    pub(crate) fn new() -> Self {
        Self {
            crt_streams: FxHashMap::default(),
            crt_fds: FxHashMap::default(),
            next_crt_fd: 3,
            crt_fmode: 0x4000, // _O_TEXT
            crt_new_handler: 0,
            crt_new_mode: 0,
            crt_invalid_param_handler: 0,
            crt_quick_exit_cbs: Vec::new(),
            crt_tls_atexit_cb: 0,
            cwd_relative: String::new(),
            tp_works: FxHashMap::default(),
            tp_timers: FxHashMap::default(),
            next_tp_handle: 0x0040_0000,
            unhandled_exception_filter: 0,
            thread_priorities: FxHashMap::default(),
            thread_affinities: FxHashMap::default(),
            debug_output: Vec::new(),
            app_state_notifications: Vec::new(),
            app_constrained_notifications: Vec::new(),
            next_cookie: 0x0050_0000,
            ntuser_classes: FxHashMap::default(),
            ntuser_atoms: FxHashMap::default(),
            next_atom: 0xC000,
            ntuser_windows: FxHashMap::default(),
            ntuser_display_extent: None,
            next_hwnd: 0x0060_0000,
            bcrypt_algs: FxHashMap::default(),
            next_bcrypt_handle: 0x0070_0000,
            pointer_cookie: AtomicUsize::new(0x5A3C_96A5_1F2E_7D4B_usize),
        }
    }

    pub(crate) fn alloc_crt_stream(&mut self, inner: CrtFileInner) -> *mut std::ffi::c_void {
        let mut raw_slot = Box::new([0u64; 8]);
        let ptr = raw_slot.as_mut_ptr().cast::<std::ffi::c_void>();
        let addr = ptr as usize;
        self.crt_streams.insert(
            addr,
            CrtStreamHandle {
                _raw_slot: raw_slot,
                inner: Arc::new(Mutex::new(inner)),
            },
        );
        ptr
    }

    pub(crate) fn alloc_crt_fd(&mut self, file: File, writable: bool) -> i32 {
        let fd = self.next_crt_fd;
        self.next_crt_fd = self.next_crt_fd.saturating_add(1);
        self.crt_fds
            .insert(fd, Arc::new(Mutex::new(CrtFdEntry { file, writable })));
        fd
    }

    pub(crate) fn alloc_tp_handle(&mut self) -> usize {
        let h = self.next_tp_handle;
        self.next_tp_handle = self.next_tp_handle.wrapping_add(16);
        if self.next_tp_handle == 0 {
            self.next_tp_handle = 0x0040_0000;
        }
        h
    }

    pub(crate) fn alloc_cookie(&mut self) -> usize {
        let c = self.next_cookie;
        self.next_cookie = self.next_cookie.wrapping_add(8);
        if self.next_cookie == 0 {
            self.next_cookie = 0x0050_0000;
        }
        c
    }

    pub(crate) fn alloc_atom(&mut self, lower_name: String) -> u16 {
        if let Some((&atom, _)) = self.ntuser_atoms.iter().find(|(_, n)| **n == lower_name) {
            return atom;
        }
        let atom = self.next_atom;
        self.next_atom = self.next_atom.wrapping_add(1).max(0xC000);
        self.ntuser_atoms.insert(atom, lower_name);
        atom
    }

    pub(crate) fn alloc_hwnd(&mut self) -> usize {
        let h = self.next_hwnd;
        self.next_hwnd = self.next_hwnd.wrapping_add(16);
        if self.next_hwnd == 0 {
            self.next_hwnd = 0x0060_0000;
        }
        h
    }

    pub(crate) fn alloc_bcrypt_handle(&mut self, alg: String) -> usize {
        let h = self.next_bcrypt_handle;
        self.next_bcrypt_handle = self.next_bcrypt_handle.wrapping_add(16);
        if self.next_bcrypt_handle == 0 {
            self.next_bcrypt_handle = 0x0070_0000;
        }
        self.bcrypt_algs.insert(h, alg);
        h
    }

    /// Cancels and joins all threadpool work items and timers before `HleHostState` releases memory.
    pub(crate) fn shutdown_all(&mut self) {
        let works: Vec<Arc<ThreadpoolWorkState>> = self.tp_works.drain().map(|(_, w)| w).collect();
        for w in works {
            w.shutdown_and_join();
        }
        let timers: Vec<Arc<ThreadpoolTimerState>> =
            self.tp_timers.drain().map(|(_, t)| t).collect();
        for t in timers {
            t.shutdown_and_join();
        }
        self.crt_streams.clear();
        self.crt_fds.clear();
    }
}

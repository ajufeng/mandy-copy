//! Linux wait-on-address (`SYS_futex` `FUTEX_WAIT_BITSET_PRIVATE` / `FUTEX_WAKE_PRIVATE`)
//! and `/dev/ntsync` kernel NT synchronization driver with transparent userspace fallback.

use std::ffi::CStr;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use crate::error::PalError;
use crate::sync::{MAX_WAIT_OBJECTS, NtSyncBackendKind, NtWaitResult, UserspaceNtSync, WaitResult};

// ============================================================================
// Raw Linux `SYS_futex` 64-bit Wait-On-Address
// ============================================================================

const FUTEX_WAKE_PRIVATE: libc::c_int = 1 | 128;
const FUTEX_WAIT_BITSET_PRIVATE: libc::c_int = 9 | 128;
const FUTEX_BITSET_MATCH_ANY: u32 = 0xFFFF_FFFF;

const NUM_FUTEX_BUCKETS: usize = 256;

#[repr(align(64))]
struct FutexBucket {
    seq: AtomicU32,
    waiters: AtomicU32,
}

impl FutexBucket {
    const fn new() -> Self {
        Self {
            seq: AtomicU32::new(0),
            waiters: AtomicU32::new(0),
        }
    }
}

static FUTEX_BUCKETS: [FutexBucket; NUM_FUTEX_BUCKETS] =
    [const { FutexBucket::new() }; NUM_FUTEX_BUCKETS];

#[inline]
fn bucket_for(addr: &AtomicU64) -> &'static FutexBucket {
    let raw = (addr as *const AtomicU64 as usize) >> 3;
    // Fibonacci hash for clean spread across 256 cache-line-padded buckets.
    let idx = (raw.wrapping_mul(0x9E37_79B9_7F4A_7C15_usize) >> 56) & (NUM_FUTEX_BUCKETS - 1);
    &FUTEX_BUCKETS[idx]
}

struct WaiterCountGuard(&'static FutexBucket);

impl Drop for WaiterCountGuard {
    #[inline]
    fn drop(&mut self) {
        self.0.waiters.fetch_sub(1, Ordering::SeqCst);
    }
}

#[inline]
fn monotonic_now() -> libc::timespec {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid stack `libc::timespec` and `CLOCK_MONOTONIC` is always supported.
    unsafe {
        let _ = libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    ts
}

fn add_duration_to_timespec(base: libc::timespec, dur: Duration) -> libc::timespec {
    const NSEC_PER_SEC: i64 = 1_000_000_000;
    let extra_sec = dur.as_secs().min(i64::MAX as u64) as i64;
    let total_nsec = base.tv_nsec + i64::from(dur.subsec_nanos());
    let carry = total_nsec / NSEC_PER_SEC;
    let rem_nsec = total_nsec % NSEC_PER_SEC;
    libc::timespec {
        tv_sec: base.tv_sec.saturating_add(extra_sec).saturating_add(carry),
        tv_nsec: rem_nsec,
    }
}

#[inline]
fn timespec_reached(now: libc::timespec, deadline: libc::timespec) -> bool {
    now.tv_sec > deadline.tv_sec
        || (now.tv_sec == deadline.tv_sec && now.tv_nsec >= deadline.tv_nsec)
}

/// Waits while `*addr == undesired` using raw `SYS_futex(FUTEX_WAIT_BITSET_PRIVATE)` on an
/// address-hashed sequence futex word, re-checking the full 64-bit value on every wakeup.
///
/// Using a sequence-word futex guarantees zero lost wakeups even when a writer changes ONLY
/// the upper 32 bits of the `AtomicU64` (leaving the low 32 bits equal to `undesired as u32`).
pub fn wait_on_address_u64(
    addr: &AtomicU64,
    undesired: u64,
    timeout: Option<Duration>,
) -> WaitResult {
    if addr.load(Ordering::Acquire) != undesired {
        return WaitResult::ValueChanged;
    }
    if timeout == Some(Duration::ZERO) {
        return WaitResult::TimedOut;
    }

    let deadline = timeout.map(|dur| add_duration_to_timespec(monotonic_now(), dur));
    let bucket = bucket_for(addr);
    bucket.waiters.fetch_add(1, Ordering::SeqCst);
    let _waiter_guard = WaiterCountGuard(bucket);

    loop {
        let seq = bucket.seq.load(Ordering::SeqCst);
        if addr.load(Ordering::SeqCst) != undesired {
            return WaitResult::Woken;
        }
        if let Some(dl) = deadline
            && timespec_reached(monotonic_now(), dl)
        {
            return WaitResult::TimedOut;
        }

        let ts_ptr = deadline
            .as_ref()
            .map_or(ptr::null(), |dl| dl as *const libc::timespec);
        // SAFETY: `bucket.seq` is a valid 4-byte aligned `AtomicU32` with `'static` lifetime;
        // `FUTEX_WAIT_BITSET_PRIVATE` interprets `ts_ptr` as an absolute `CLOCK_MONOTONIC` deadline.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_futex,
                &bucket.seq as *const AtomicU32,
                FUTEX_WAIT_BITSET_PRIVATE,
                seq,
                ts_ptr,
                ptr::null::<libc::c_void>(),
                FUTEX_BITSET_MATCH_ANY,
            )
        };
        if rc != 0 {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if err == libc::ETIMEDOUT {
                return if addr.load(Ordering::Acquire) != undesired {
                    WaitResult::Woken
                } else {
                    WaitResult::TimedOut
                };
            }
            if err == libc::EINTR || err == libc::EAGAIN {
                if addr.load(Ordering::Acquire) != undesired {
                    return WaitResult::Woken;
                }
                continue;
            }
            // Unexpected futex error (e.g. EPERM/ENOSYS/EINVAL): return cleanly instead of spinning.
            return if addr.load(Ordering::Acquire) != undesired {
                WaitResult::Woken
            } else {
                WaitResult::Interrupted
            };
        }
    }
}

/// Wakes waiter(s) blocked on `addr` via raw `SYS_futex(FUTEX_WAKE_PRIVATE)`.
///
/// Passes `i32::MAX` to the address-hashed bucket so a concurrent waiter on a hash-colliding
/// address can never steal the single wakeup and leave the intended waiter hung.
pub fn wake_by_address_single(addr: &AtomicU64) {
    let bucket = bucket_for(addr);
    bucket.seq.fetch_add(1, Ordering::SeqCst);
    if bucket.waiters.load(Ordering::SeqCst) > 0 {
        // SAFETY: `bucket.seq` is a valid `'static` 4-byte aligned `AtomicU32`.
        unsafe {
            let _ = libc::syscall(
                libc::SYS_futex,
                &bucket.seq as *const AtomicU32,
                FUTEX_WAKE_PRIVATE,
                i32::MAX,
            );
        }
    }
}

/// Wakes all waiters blocked on `addr` via raw `SYS_futex(FUTEX_WAKE_PRIVATE)`.
pub fn wake_by_address_all(addr: &AtomicU64) {
    let bucket = bucket_for(addr);
    bucket.seq.fetch_add(1, Ordering::SeqCst);
    if bucket.waiters.load(Ordering::SeqCst) > 0 {
        // SAFETY: `bucket.seq` is a valid `'static` 4-byte aligned `AtomicU32`.
        unsafe {
            let _ = libc::syscall(
                libc::SYS_futex,
                &bucket.seq as *const AtomicU32,
                FUTEX_WAKE_PRIVATE,
                i32::MAX,
            );
        }
    }
}

// ============================================================================
// Linux `/dev/ntsync` Kernel Ioctl Driver + Userspace Fallback
// ============================================================================

const NTSYNC_DEV_PATH: &CStr = c"/dev/ntsync";

/// `NTSYNC_IOC_CREATE_SEM` (`_IOW('N', 0x80, struct ntsync_sem_args)`).
pub const NTSYNC_IOC_CREATE_SEM: libc::Ioctl = 0x4008_4E80_u32 as libc::Ioctl;
/// `NTSYNC_IOC_SEM_RELEASE` (`_IOWR('N', 0x81, __u32)`).
pub const NTSYNC_IOC_SEM_RELEASE: libc::Ioctl = 0xC004_4E81_u32 as libc::Ioctl;
/// `NTSYNC_IOC_WAIT_ANY` (`_IOWR('N', 0x82, struct ntsync_wait_args)`).
pub const NTSYNC_IOC_WAIT_ANY: libc::Ioctl = 0xC028_4E82_u32 as libc::Ioctl;
/// `NTSYNC_IOC_WAIT_ALL` (`_IOWR('N', 0x83, struct ntsync_wait_args)`).
pub const NTSYNC_IOC_WAIT_ALL: libc::Ioctl = 0xC028_4E83_u32 as libc::Ioctl;
/// `NTSYNC_IOC_CREATE_MUTEX` (`_IOW('N', 0x84, struct ntsync_mutex_args)`).
pub const NTSYNC_IOC_CREATE_MUTEX: libc::Ioctl = 0x4008_4E84_u32 as libc::Ioctl;
/// `NTSYNC_IOC_MUTEX_UNLOCK` (`_IOWR('N', 0x85, struct ntsync_mutex_args)`).
pub const NTSYNC_IOC_MUTEX_UNLOCK: libc::Ioctl = 0xC008_4E85_u32 as libc::Ioctl;
/// `NTSYNC_IOC_MUTEX_KILL` (`_IOW('N', 0x86, __u32)`).
pub const NTSYNC_IOC_MUTEX_KILL: libc::Ioctl = 0x4004_4E86_u32 as libc::Ioctl;
/// `NTSYNC_IOC_CREATE_EVENT` (`_IOW('N', 0x87, struct ntsync_event_args)`).
pub const NTSYNC_IOC_CREATE_EVENT: libc::Ioctl = 0x4008_4E87_u32 as libc::Ioctl;
/// `NTSYNC_IOC_EVENT_SET` (`_IOR('N', 0x88, __u32)`).
pub const NTSYNC_IOC_EVENT_SET: libc::Ioctl = 0x8004_4E88_u32 as libc::Ioctl;
/// `NTSYNC_IOC_EVENT_RESET` (`_IOR('N', 0x89, __u32)`).
pub const NTSYNC_IOC_EVENT_RESET: libc::Ioctl = 0x8004_4E89_u32 as libc::Ioctl;
/// `NTSYNC_IOC_EVENT_PULSE` (`_IOR('N', 0x8a, __u32)`).
pub const NTSYNC_IOC_EVENT_PULSE: libc::Ioctl = 0x8004_4E8A_u32 as libc::Ioctl;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NtSyncSemArgs {
    count: u32,
    max: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NtSyncMutexArgs {
    owner: u32,
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NtSyncEventArgs {
    manual: u32,
    signaled: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NtSyncWaitArgs {
    timeout: u64,
    objs: u64,
    count: u32,
    index: u32,
    flags: u32,
    owner: u32,
    alert: u32,
    pad: u32,
}

const _: () = {
    assert!(core::mem::size_of::<NtSyncSemArgs>() == 8);
    assert!(core::mem::size_of::<NtSyncMutexArgs>() == 8);
    assert!(core::mem::size_of::<NtSyncEventArgs>() == 8);
    assert!(core::mem::size_of::<NtSyncWaitArgs>() == 40);
};

/// Handle to a kernel `/dev/ntsync` object or its userspace fallback counterpart.
pub struct NtSyncObject {
    inner: NtSyncObjInner,
}

enum NtSyncObjInner {
    Kernel(OwnedFd),
    Fallback {
        table: Arc<UserspaceNtSync>,
        id: usize,
    },
}

impl Drop for NtSyncObject {
    fn drop(&mut self) {
        if let NtSyncObjInner::Fallback { table, id } = &self.inner {
            table.remove(*id);
        }
    }
}

impl NtSyncObject {
    /// Releases `add` units on a semaphore, returning its previous count.
    pub fn release_semaphore(&self, add: u32) -> Result<u32, PalError> {
        match &self.inner {
            NtSyncObjInner::Kernel(fd) => {
                let mut val = add;
                // SAFETY: `fd` is a valid `/dev/ntsync` semaphore descriptor.
                let rc = unsafe { libc::ioctl(fd.as_raw_fd(), NTSYNC_IOC_SEM_RELEASE, &mut val) };
                if rc != 0 {
                    return Err(PalError::from_io(
                        "ioctl(NTSYNC_IOC_SEM_RELEASE)",
                        std::io::Error::last_os_error(),
                    ));
                }
                Ok(val)
            }
            NtSyncObjInner::Fallback { table, id } => table.release_semaphore(*id, add),
        }
    }

    /// Unlocks a mutex owned by `owner`, returning its previous recursion count.
    pub fn unlock_mutex(&self, owner: u32) -> Result<u32, PalError> {
        match &self.inner {
            NtSyncObjInner::Kernel(fd) => {
                let mut args = NtSyncMutexArgs { owner, count: 0 };
                // SAFETY: `fd` is a valid `/dev/ntsync` mutex descriptor.
                let rc =
                    unsafe { libc::ioctl(fd.as_raw_fd(), NTSYNC_IOC_MUTEX_UNLOCK, &mut args) };
                if rc != 0 {
                    return Err(PalError::from_io(
                        "ioctl(NTSYNC_IOC_MUTEX_UNLOCK)",
                        std::io::Error::last_os_error(),
                    ));
                }
                Ok(args.count)
            }
            NtSyncObjInner::Fallback { table, id } => table.unlock_mutex(*id, owner),
        }
    }

    /// Marks a mutex owned by `owner` as abandoned (matching thread death `WAIT_ABANDONED`).
    pub fn kill_mutex(&self, owner: u32) -> Result<(), PalError> {
        match &self.inner {
            NtSyncObjInner::Kernel(fd) => {
                let val = owner;
                // SAFETY: `fd` is a valid `/dev/ntsync` mutex descriptor.
                let rc = unsafe { libc::ioctl(fd.as_raw_fd(), NTSYNC_IOC_MUTEX_KILL, &val) };
                if rc != 0 {
                    return Err(PalError::from_io(
                        "ioctl(NTSYNC_IOC_MUTEX_KILL)",
                        std::io::Error::last_os_error(),
                    ));
                }
                Ok(())
            }
            NtSyncObjInner::Fallback { table, id } => table.kill_mutex(*id, owner),
        }
    }

    /// Signals an event, returning its previous signaled state.
    pub fn set_event(&self) -> Result<bool, PalError> {
        match &self.inner {
            NtSyncObjInner::Kernel(fd) => {
                let mut prev: u32 = 0;
                // SAFETY: `fd` is a valid `/dev/ntsync` event descriptor.
                let rc = unsafe { libc::ioctl(fd.as_raw_fd(), NTSYNC_IOC_EVENT_SET, &mut prev) };
                if rc != 0 {
                    return Err(PalError::from_io(
                        "ioctl(NTSYNC_IOC_EVENT_SET)",
                        std::io::Error::last_os_error(),
                    ));
                }
                Ok(prev != 0)
            }
            NtSyncObjInner::Fallback { table, id } => table.set_event(*id),
        }
    }

    /// Resets an event to unsignaled, returning its previous signaled state.
    pub fn reset_event(&self) -> Result<bool, PalError> {
        match &self.inner {
            NtSyncObjInner::Kernel(fd) => {
                let mut prev: u32 = 0;
                // SAFETY: `fd` is a valid `/dev/ntsync` event descriptor.
                let rc = unsafe { libc::ioctl(fd.as_raw_fd(), NTSYNC_IOC_EVENT_RESET, &mut prev) };
                if rc != 0 {
                    return Err(PalError::from_io(
                        "ioctl(NTSYNC_IOC_EVENT_RESET)",
                        std::io::Error::last_os_error(),
                    ));
                }
                Ok(prev != 0)
            }
            NtSyncObjInner::Fallback { table, id } => table.reset_event(*id),
        }
    }
}

/// Linux `/dev/ntsync` ioctl driver with automatic fallback to an in-process NT sync engine.
pub struct NtSyncDriver {
    backend: NtSyncBackend,
}

enum NtSyncBackend {
    Kernel(OwnedFd),
    Fallback(Arc<UserspaceNtSync>),
}

impl NtSyncDriver {
    /// Opens `/dev/ntsync` exclusively, failing if the device is missing or inaccessible.
    pub fn open_kernel_only() -> Result<Self, PalError> {
        // SAFETY: `NTSYNC_DEV_PATH` is a valid NUL-terminated path string.
        let raw = unsafe { libc::open(NTSYNC_DEV_PATH.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if raw < 0 {
            let err = std::io::Error::last_os_error();
            return Err(PalError::Unsupported {
                feature: "/dev/ntsync",
                reason: err.to_string(),
            });
        }
        // SAFETY: `raw >= 0` is a freshly opened `/dev/ntsync` device descriptor.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        Ok(Self {
            backend: NtSyncBackend::Kernel(fd),
        })
    }

    /// Creates a pure in-process fallback driver (never touches `/dev/ntsync`).
    pub fn new_fallback() -> Self {
        Self {
            backend: NtSyncBackend::Fallback(UserspaceNtSync::new()),
        }
    }

    /// Opens `/dev/ntsync` when available, automatically falling back to the in-process engine
    /// if `/dev/ntsync` is absent or blocked by sandbox permissions.
    pub fn open_or_fallback() -> Self {
        Self::open_kernel_only().unwrap_or_else(|_| Self::new_fallback())
    }

    /// Returns which backend is active on this driver instance.
    #[inline]
    pub fn backend_kind(&self) -> NtSyncBackendKind {
        match self.backend {
            NtSyncBackend::Kernel(_) => NtSyncBackendKind::KernelNtSync,
            NtSyncBackend::Fallback(_) => NtSyncBackendKind::UserspaceFallback,
        }
    }

    /// Creates an NT semaphore (`NTSYNC_IOC_CREATE_SEM`).
    pub fn create_semaphore(&self, count: u32, max: u32) -> Result<NtSyncObject, PalError> {
        match &self.backend {
            NtSyncBackend::Kernel(dev) => {
                let args = NtSyncSemArgs { count, max };
                // SAFETY: `dev` is an open `/dev/ntsync` fd; ioctl returns a new object fd or `-1`.
                let raw = unsafe { libc::ioctl(dev.as_raw_fd(), NTSYNC_IOC_CREATE_SEM, &args) };
                if raw < 0 {
                    return Err(PalError::from_io(
                        "ioctl(NTSYNC_IOC_CREATE_SEM)",
                        std::io::Error::last_os_error(),
                    ));
                }
                // SAFETY: `raw >= 0` is a freshly created ntsync semaphore fd.
                let fd = unsafe { OwnedFd::from_raw_fd(raw as RawFd) };
                Ok(NtSyncObject {
                    inner: NtSyncObjInner::Kernel(fd),
                })
            }
            NtSyncBackend::Fallback(table) => {
                let id = table.create_semaphore(count, max)?;
                Ok(NtSyncObject {
                    inner: NtSyncObjInner::Fallback {
                        table: Arc::clone(table),
                        id,
                    },
                })
            }
        }
    }

    /// Creates an NT mutex (`NTSYNC_IOC_CREATE_MUTEX`).
    pub fn create_mutex(&self, owner: u32, count: u32) -> Result<NtSyncObject, PalError> {
        match &self.backend {
            NtSyncBackend::Kernel(dev) => {
                let args = NtSyncMutexArgs { owner, count };
                // SAFETY: `dev` is an open `/dev/ntsync` fd; ioctl returns a new object fd or `-1`.
                let raw = unsafe { libc::ioctl(dev.as_raw_fd(), NTSYNC_IOC_CREATE_MUTEX, &args) };
                if raw < 0 {
                    return Err(PalError::from_io(
                        "ioctl(NTSYNC_IOC_CREATE_MUTEX)",
                        std::io::Error::last_os_error(),
                    ));
                }
                // SAFETY: `raw >= 0` is a freshly created ntsync mutex fd.
                let fd = unsafe { OwnedFd::from_raw_fd(raw as RawFd) };
                Ok(NtSyncObject {
                    inner: NtSyncObjInner::Kernel(fd),
                })
            }
            NtSyncBackend::Fallback(table) => {
                let id = table.create_mutex(owner, count)?;
                Ok(NtSyncObject {
                    inner: NtSyncObjInner::Fallback {
                        table: Arc::clone(table),
                        id,
                    },
                })
            }
        }
    }

    /// Creates an NT event (`NTSYNC_IOC_CREATE_EVENT`).
    pub fn create_event(&self, manual: bool, signaled: bool) -> Result<NtSyncObject, PalError> {
        match &self.backend {
            NtSyncBackend::Kernel(dev) => {
                let args = NtSyncEventArgs {
                    manual: u32::from(manual),
                    signaled: u32::from(signaled),
                };
                // SAFETY: `dev` is an open `/dev/ntsync` fd; ioctl returns a new object fd or `-1`.
                let raw = unsafe { libc::ioctl(dev.as_raw_fd(), NTSYNC_IOC_CREATE_EVENT, &args) };
                if raw < 0 {
                    return Err(PalError::from_io(
                        "ioctl(NTSYNC_IOC_CREATE_EVENT)",
                        std::io::Error::last_os_error(),
                    ));
                }
                // SAFETY: `raw >= 0` is a freshly created ntsync event fd.
                let fd = unsafe { OwnedFd::from_raw_fd(raw as RawFd) };
                Ok(NtSyncObject {
                    inner: NtSyncObjInner::Kernel(fd),
                })
            }
            NtSyncBackend::Fallback(table) => {
                let id = table.create_event(manual, signaled);
                Ok(NtSyncObject {
                    inner: NtSyncObjInner::Fallback {
                        table: Arc::clone(table),
                        id,
                    },
                })
            }
        }
    }

    /// Waits until ANY object in `objs` becomes signaled (`NTSYNC_IOC_WAIT_ANY`).
    pub fn wait_any(
        &self,
        objs: &[&NtSyncObject],
        owner: u32,
        timeout: Option<Duration>,
    ) -> Result<NtWaitResult, PalError> {
        self.wait_impl(objs, owner, timeout, false)
    }

    /// Atomically waits until ALL objects in `objs` are simultaneously signaled (`NTSYNC_IOC_WAIT_ALL`).
    pub fn wait_all(
        &self,
        objs: &[&NtSyncObject],
        owner: u32,
        timeout: Option<Duration>,
    ) -> Result<NtWaitResult, PalError> {
        self.wait_impl(objs, owner, timeout, true)
    }

    fn wait_impl(
        &self,
        objs: &[&NtSyncObject],
        owner: u32,
        timeout: Option<Duration>,
        wait_all: bool,
    ) -> Result<NtWaitResult, PalError> {
        if objs.is_empty() || objs.len() > MAX_WAIT_OBJECTS {
            return Err(PalError::InvalidArgument {
                detail: "wait object count must be in 1..=64",
            });
        }
        match &self.backend {
            NtSyncBackend::Kernel(dev) => {
                let mut fds = [0u32; MAX_WAIT_OBJECTS];
                for (slot, obj) in fds.iter_mut().zip(objs.iter()) {
                    match &obj.inner {
                        NtSyncObjInner::Kernel(fd) => *slot = fd.as_raw_fd() as u32,
                        NtSyncObjInner::Fallback { .. } => {
                            return Err(PalError::InvalidArgument {
                                detail: "mixed kernel/fallback ntsync object handle",
                            });
                        }
                    }
                }
                let abs_timeout_ns = match timeout {
                    None => u64::MAX,
                    Some(d) if d.is_zero() => 0,
                    Some(d) => {
                        let now = monotonic_now();
                        let now_ns = (now.tv_sec.max(0) as u64)
                            .saturating_mul(1_000_000_000)
                            .saturating_add(now.tv_nsec.max(0) as u64);
                        // Clamp finite timeouts strictly below `u64::MAX` (which `/dev/ntsync`
                        // interprets as an infinite wait).
                        now_ns
                            .saturating_add(d.as_nanos().min((u64::MAX - 1) as u128) as u64)
                            .min(u64::MAX - 1)
                    }
                };
                let req = if wait_all {
                    NTSYNC_IOC_WAIT_ALL
                } else {
                    NTSYNC_IOC_WAIT_ANY
                };
                loop {
                    let mut args = NtSyncWaitArgs {
                        timeout: abs_timeout_ns,
                        objs: fds.as_ptr() as usize as u64,
                        count: objs.len() as u32,
                        index: 0,
                        flags: 0,
                        owner,
                        alert: 0,
                        pad: 0,
                    };
                    // SAFETY: `dev` is an open `/dev/ntsync` fd and `fds[..objs.len()]` holds valid object fds.
                    let rc = unsafe { libc::ioctl(dev.as_raw_fd(), req, &mut args) };
                    if rc == 0 {
                        return Ok(NtWaitResult::Signaled(args.index as usize));
                    }
                    let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
                    if err == libc::EOWNERDEAD {
                        return Ok(NtWaitResult::Abandoned(args.index as usize));
                    }
                    if err == libc::ETIMEDOUT {
                        return Ok(NtWaitResult::TimedOut);
                    }
                    if err == libc::EINTR {
                        continue;
                    }
                    return Err(PalError::from_os_code(
                        if wait_all {
                            "ioctl(NTSYNC_IOC_WAIT_ALL)"
                        } else {
                            "ioctl(NTSYNC_IOC_WAIT_ANY)"
                        },
                        err,
                    ));
                }
            }
            NtSyncBackend::Fallback(table) => {
                let mut ids = [0usize; MAX_WAIT_OBJECTS];
                for (slot, obj) in ids.iter_mut().zip(objs.iter()) {
                    match &obj.inner {
                        NtSyncObjInner::Fallback {
                            table: obj_table,
                            id,
                        } => {
                            if !Arc::ptr_eq(table, obj_table) {
                                return Err(PalError::InvalidArgument {
                                    detail: "ntsync object belongs to a different NtSyncDriver instance",
                                });
                            }
                            *slot = *id;
                        }
                        NtSyncObjInner::Kernel(_) => {
                            return Err(PalError::InvalidArgument {
                                detail: "mixed kernel/fallback ntsync object handle",
                            });
                        }
                    }
                }
                if wait_all {
                    table.wait_all(&ids[..objs.len()], owner, timeout)
                } else {
                    table.wait_any(&ids[..objs.len()], owner, timeout)
                }
            }
        }
    }
}

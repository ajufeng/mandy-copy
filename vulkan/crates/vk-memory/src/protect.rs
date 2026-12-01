//! OS page-protection and `MEM_PRIVATE` write-watch abstraction (`PageProtectOps`),
//! with native Win32 (`VirtualProtect` / `GetWriteWatch`) and deterministic in-memory
//! simulation (`VirtualPageProtectOps`) backends.

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::MemoryError;
use crate::va_map::{PAGE_SIZE, align_down_page};

/// Outcome returned by [`PageProtectOps::protect_read_only_checked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtectRoOutcome {
    /// OS page protection was updated to read-only (`PAGE_READONLY` / `PAGE_EXECUTE_READ`).
    Protected,
    /// Target VA is not CPU-committed (`MEM_RESERVE` / `MEM_FREE`, e.g., a GPU-only sparse tile
    /// alias); CPU writes already fault in hardware, so callers clear `IS_GUARDED` without
    /// marking the underlying frame dirty or emitting a warning.
    NotCpuCommitted,
}

/// OS page-protection and `MEM_PRIVATE` write-watch interface.
///
/// Production Windows builds use `Win32PageProtectOps`; Linux and Layer 1 tests use
/// [`VirtualPageProtectOps`] (or a future Linux `mprotect`/`PAGEMAP_SCAN` PAL backend).
pub trait PageProtectOps: Send + Sync {
    /// Protects `[va, va + byte_len)` as read-only (`PAGE_READONLY` or `PAGE_EXECUTE_READ`).
    fn protect_read_only(&self, va: u64, byte_len: u64, orig_exec: bool)
        -> Result<(), MemoryError>;

    /// Protects `[va, va + byte_len)` as read-only, distinguishing genuine protection failures
    /// from uncommitted (`MEM_RESERVE` / `MEM_FREE`) GPU-only VA aliases on Windows.
    #[inline]
    fn protect_read_only_checked(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<ProtectRoOutcome, MemoryError> {
        self.protect_read_only(va, byte_len, orig_exec)
            .map(|()| ProtectRoOutcome::Protected)
    }

    /// Restores write permissions (`PAGE_READWRITE` or `PAGE_EXECUTE_READWRITE`).
    fn protect_read_write(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<(), MemoryError>;

    /// Zero-allocation / async-signal-safe write-permission restore strictly for
    /// Level 6 VEH / Linux `SIGSEGV` fault handlers. Never allocates or formats errors.
    fn protect_read_write_in_fault(&self, va: u64, byte_len: u64, orig_exec: bool) -> bool;

    /// Drains and resets dirty 64 KiB page VAs inside a `MEM_PRIVATE` write-watch region.
    fn get_write_watch_reset(
        &self,
        base_va: u64,
        byte_len: u64,
        out_pages: &mut Vec<u64>,
    ) -> Result<(), MemoryError>;

    /// Maximum byte length of a single coalesced `protect_read_only` call.
    ///
    /// Linux `mprotect` coalesces across adjacent 64 KiB mappings freely (`u64::MAX`), whereas
    /// Win32 `VirtualProtect` rejects (`ERROR_INVALID_ADDRESS`) any call that crosses distinct
    /// 64 KiB `MapViewOfFile3` allocation bases; `Win32PageProtectOps` overrides this to
    /// [`PAGE_SIZE`].
    #[inline]
    fn max_protect_run_bytes(&self) -> u64 {
        u64::MAX
    }
}

/// Real Win32 `VirtualProtect` + `GetWriteWatch` implementation.
#[cfg(windows)]
pub struct Win32PageProtectOps;

#[cfg(windows)]
impl PageProtectOps for Win32PageProtectOps {
    fn protect_read_only(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<(), MemoryError> {
        use windows_sys::Win32::Foundation::GetLastError;
        use windows_sys::Win32::System::Memory::{
            PAGE_EXECUTE_READ, PAGE_READONLY, VirtualProtect,
        };
        let new_prot = if orig_exec {
            PAGE_EXECUTE_READ
        } else {
            PAGE_READONLY
        };
        let mut old_prot = 0u32;
        // SAFETY: Caller holds L6 stripe(s) and verified every page in `[va, va + byte_len)`
        // belongs to a live reservation with unchanged `(frame_id, mapping_gen)`.
        let ok = unsafe {
            VirtualProtect(
                va as usize as *const core::ffi::c_void,
                byte_len as usize,
                new_prot,
                &mut old_prot,
            )
        };
        if ok != 0 {
            Ok(())
        } else {
            // SAFETY: `GetLastError` is always safe to call after a failed Win32 API.
            let err = unsafe { GetLastError() };
            Err(MemoryError::ProtectFailed {
                va,
                len: byte_len,
                detail: format!("Win32 VirtualProtect(RO) failed with error {err}"),
            })
        }
    }

    fn protect_read_only_checked(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<ProtectRoOutcome, MemoryError> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        match self.protect_read_only(va, byte_len, orig_exec) {
            Ok(()) => Ok(ProtectRoOutcome::Protected),
            Err(err) => {
                if byte_len == PAGE_SIZE {
                    // Verify EVERY OS sub-region across the full 64 KiB guest page `[va, va + PAGE_SIZE)`
                    // is non-committed (`State != MEM_COMMIT`). A partially committed 64 KiB page
                    // (e.g., first 4 KiB reserved, remainder committed RW) must still return `Err`
                    // so `arm_cold_mapped_frames` keeps the frame dirty instead of dropping tracking.
                    let mut cursor = va as usize;
                    let end = cursor.saturating_add(PAGE_SIZE as usize);
                    let mut all_uncommitted = end > cursor;
                    while cursor < end {
                        // SAFETY: `MEMORY_BASIC_INFORMATION` is a plain C struct safe to zero-init.
                        let mut mbi: MEMORY_BASIC_INFORMATION =
                            unsafe { core::mem::MaybeUninit::zeroed().assume_init() };
                        // SAFETY: `VirtualQuery` inspects virtual memory metadata without dereferencing.
                        let queried = unsafe {
                            VirtualQuery(
                                cursor as *const core::ffi::c_void,
                                &mut mbi,
                                core::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                            )
                        };
                        if queried == 0 || mbi.State == MEM_COMMIT || mbi.RegionSize == 0 {
                            all_uncommitted = false;
                            break;
                        }
                        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
                        if region_end <= cursor {
                            all_uncommitted = false;
                            break;
                        }
                        cursor = region_end;
                    }
                    if all_uncommitted {
                        return Ok(ProtectRoOutcome::NotCpuCommitted);
                    }
                }
                Err(err)
            }
        }
    }

    fn protect_read_write(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<(), MemoryError> {
        use windows_sys::Win32::Foundation::GetLastError;
        if self.protect_read_write_in_fault(va, byte_len, orig_exec) {
            Ok(())
        } else {
            // SAFETY: `GetLastError` is always safe to call after a failed Win32 API.
            let err = unsafe { GetLastError() };
            Err(MemoryError::ProtectFailed {
                va,
                len: byte_len,
                detail: format!("Win32 VirtualProtect(RW) failed with error {err}"),
            })
        }
    }

    fn protect_read_write_in_fault(&self, va: u64, byte_len: u64, orig_exec: bool) -> bool {
        use windows_sys::Win32::System::Memory::{
            PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualProtect,
        };
        let new_prot = if orig_exec {
            PAGE_EXECUTE_READWRITE
        } else {
            PAGE_READWRITE
        };
        let mut old_prot = 0u32;
        // SAFETY: Caller holds L6 stripe and verified the page is live and mapped;
        // zero heap allocations are performed on this fault-handler path.
        unsafe {
            VirtualProtect(
                va as usize as *const core::ffi::c_void,
                byte_len as usize,
                new_prot,
                &mut old_prot,
            ) != 0
        }
    }

    fn get_write_watch_reset(
        &self,
        base_va: u64,
        byte_len: u64,
        out_pages: &mut Vec<u64>,
    ) -> Result<(), MemoryError> {
        use windows_sys::Win32::System::Memory::GetWriteWatch;
        // `WRITE_WATCH_FLAG_RESET` (0x01) is not exported by `windows-sys 0.61.2`.
        const WRITE_WATCH_FLAG_RESET: u32 = 0x0000_0001;
        const CHUNK_LEN: usize = 4096;

        let mut addrs: [*mut core::ffi::c_void; CHUNK_LEN] = [core::ptr::null_mut(); CHUNK_LEN];
        let mut last_64k = u64::MAX;
        let max_iters = (byte_len.div_ceil(4096) as usize)
            .div_ceil(CHUNK_LEN)
            .max(1);

        for _ in 0..max_iters {
            let mut count = CHUNK_LEN;
            let mut granularity = 0u32;
            // SAFETY: `addrs` holds `CHUNK_LEN` pointers and `base_va..base_va+byte_len` is
            // a tracked `MEM_WRITE_WATCH` private region.
            let status = unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    base_va as usize as *const core::ffi::c_void,
                    byte_len as usize,
                    addrs.as_mut_ptr(),
                    &mut count,
                    &mut granularity,
                )
            };
            if status != 0 {
                return Err(MemoryError::ProtectFailed {
                    va: base_va,
                    len: byte_len,
                    detail: format!("Win32 GetWriteWatch failed with status {status}"),
                });
            }
            for ptr in addrs.iter().take(count) {
                let page_64k = align_down_page(*ptr as usize as u64);
                if page_64k != last_64k {
                    out_pages.push(page_64k);
                    last_64k = page_64k;
                }
            }
            if count < CHUNK_LEN {
                break;
            }
        }
        Ok(())
    }

    #[inline]
    fn max_protect_run_bytes(&self) -> u64 {
        PAGE_SIZE
    }
}

#[derive(Clone, Copy, Debug)]
struct VirtualPageState {
    reservation_id: u32,
    read_only: bool,
    orig_exec: bool,
    write_watch_dirty: bool,
}

struct VirtualProtectInner {
    pages: FxHashMap<u64, VirtualPageState>,
    fail_protect_vas: FxHashSet<u64>,
    ro_calls: u64,
    rw_calls: u64,
    max_ro_batch_pages: u64,
    ro_batches: Vec<(u64, u64)>,
    max_protect_run_bytes: u64,
}

/// Deterministic in-memory [`PageProtectOps`] simulator for portable Layer 1 & stress tests.
///
/// Enforces Win32 reservation-boundary rules: any `VirtualProtect` spanning distinct
/// `reservation_id`s or unmapped pages fails with [`MemoryError::ProtectFailed`].
pub struct VirtualPageProtectOps {
    inner: Mutex<VirtualProtectInner>,
}

impl Default for VirtualPageProtectOps {
    fn default() -> Self {
        Self::new()
    }
}

impl VirtualPageProtectOps {
    /// Creates a fresh empty virtual protection tracker with unbounded coalescing (`u64::MAX`).
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(VirtualProtectInner {
                pages: FxHashMap::default(),
                fail_protect_vas: FxHashSet::default(),
                ro_calls: 0,
                rw_calls: 0,
                max_ro_batch_pages: 0,
                ro_batches: Vec::new(),
                max_protect_run_bytes: u64::MAX,
            }),
        }
    }

    /// Creates a virtual protection tracker enforcing Win32 per-view (`64 KiB`) `VirtualProtect`
    /// boundaries: `max_protect_run_bytes()` returns [`PAGE_SIZE`], and any `protect_read_only`
    /// call spanning more than one 64 KiB view fails with [`MemoryError::ProtectFailed`].
    pub fn new_per_view_64k() -> Self {
        let ops = Self::new();
        ops.inner.lock().max_protect_run_bytes = PAGE_SIZE;
        ops
    }

    /// Registers a live 64 KiB page belonging to `reservation_id`.
    pub fn register_page(&self, va: u64, reservation_id: u32, orig_exec: bool) {
        let mut g = self.inner.lock();
        g.pages.insert(
            align_down_page(va),
            VirtualPageState {
                reservation_id,
                read_only: false,
                orig_exec,
                write_watch_dirty: false,
            },
        );
    }

    /// Unregisters a 64 KiB page (simulating `UnmapViewOfFile` / `VirtualFree`).
    pub fn unregister_page(&self, va: u64) {
        self.inner.lock().pages.remove(&align_down_page(va));
    }

    /// Injects a `VirtualProtect` failure whenever a batch touches `va`.
    pub fn inject_protect_failure(&self, va: u64) {
        self.inner.lock().fail_protect_vas.insert(align_down_page(va));
    }

    /// Clears a previously injected failure at `va`.
    pub fn clear_protect_failure(&self, va: u64) {
        self.inner.lock().fail_protect_vas.remove(&align_down_page(va));
    }

    /// Marks a `MEM_PRIVATE` page dirty for `get_write_watch_reset`.
    pub fn mark_write_watch_dirty(&self, va: u64) {
        if let Some(p) = self.inner.lock().pages.get_mut(&align_down_page(va)) {
            p.write_watch_dirty = true;
        }
    }

    /// Returns whether `va` is currently protected read-only in the simulated OS table.
    pub fn is_read_only(&self, va: u64) -> Option<bool> {
        self.inner
            .lock()
            .pages
            .get(&align_down_page(va))
            .map(|p| p.read_only)
    }

    /// Returns `(ro_calls, rw_calls, max_ro_batch_pages)` telemetry.
    pub fn stats(&self) -> (u64, u64, u64) {
        let g = self.inner.lock();
        (g.ro_calls, g.rw_calls, g.max_ro_batch_pages)
    }

    /// Returns recorded `(va, pages)` read-only batch calls and clears the log.
    pub fn take_ro_batches(&self) -> Vec<(u64, u64)> {
        core::mem::take(&mut self.inner.lock().ro_batches)
    }
}

impl PageProtectOps for VirtualPageProtectOps {
    fn protect_read_only(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<(), MemoryError> {
        if byte_len == 0 || !byte_len.is_multiple_of(PAGE_SIZE) || !va.is_multiple_of(PAGE_SIZE) {
            return Err(MemoryError::Unaligned {
                value: va | byte_len,
                alignment: PAGE_SIZE,
            });
        }
        let num_pages = byte_len / PAGE_SIZE;
        let mut g = self.inner.lock();
        if byte_len > g.max_protect_run_bytes {
            return Err(MemoryError::ProtectFailed {
                va,
                len: byte_len,
                detail: format!(
                    "cross-view VirtualProtect ({byte_len} bytes exceeds max_protect_run_bytes {})",
                    g.max_protect_run_bytes
                ),
            });
        }
        let mut expected_res: Option<u32> = None;

        for i in 0..num_pages {
            let page_va = va + i * PAGE_SIZE;
            if g.fail_protect_vas.contains(&page_va) {
                return Err(MemoryError::ProtectFailed {
                    va,
                    len: byte_len,
                    detail: format!("injected VirtualProtect failure at 0x{page_va:016x}"),
                });
            }
            let Some(st) = g.pages.get(&page_va) else {
                return Err(MemoryError::ProtectFailed {
                    va,
                    len: byte_len,
                    detail: format!("unmapped page 0x{page_va:016x} in protect_read_only"),
                });
            };
            if let Some(res) = expected_res {
                if st.reservation_id != res {
                    return Err(MemoryError::ProtectFailed {
                        va,
                        len: byte_len,
                        detail: format!(
                            "cross-reservation VirtualProtect ({res} vs {})",
                            st.reservation_id
                        ),
                    });
                }
            } else {
                expected_res = Some(st.reservation_id);
            }
            if st.orig_exec != orig_exec {
                return Err(MemoryError::ProtectFailed {
                    va,
                    len: byte_len,
                    detail: "mismatched orig_exec inside coalesced VirtualProtect".to_string(),
                });
            }
        }

        for i in 0..num_pages {
            let page_va = va + i * PAGE_SIZE;
            if let Some(st) = g.pages.get_mut(&page_va) {
                st.read_only = true;
            }
        }
        g.ro_calls += 1;
        g.max_ro_batch_pages = g.max_ro_batch_pages.max(num_pages);
        g.ro_batches.push((va, num_pages));
        Ok(())
    }

    fn protect_read_write(
        &self,
        va: u64,
        byte_len: u64,
        orig_exec: bool,
    ) -> Result<(), MemoryError> {
        if byte_len == 0 || !byte_len.is_multiple_of(PAGE_SIZE) || !va.is_multiple_of(PAGE_SIZE) {
            return Err(MemoryError::Unaligned {
                value: va | byte_len,
                alignment: PAGE_SIZE,
            });
        }
        if self.protect_read_write_in_fault(va, byte_len, orig_exec) {
            Ok(())
        } else {
            Err(MemoryError::ProtectFailed {
                va,
                len: byte_len,
                detail: format!("unmapped page in protect_read_write at 0x{va:016x}"),
            })
        }
    }

    fn protect_read_write_in_fault(&self, va: u64, byte_len: u64, _orig_exec: bool) -> bool {
        if byte_len == 0 || !byte_len.is_multiple_of(PAGE_SIZE) || !va.is_multiple_of(PAGE_SIZE) {
            return false;
        }
        let num_pages = byte_len / PAGE_SIZE;
        let mut g = self.inner.lock();
        for i in 0..num_pages {
            let page_va = va + i * PAGE_SIZE;
            if !g.pages.contains_key(&page_va) {
                return false;
            }
        }
        for i in 0..num_pages {
            let page_va = va + i * PAGE_SIZE;
            if let Some(st) = g.pages.get_mut(&page_va) {
                st.read_only = false;
            }
        }
        g.rw_calls += 1;
        true
    }

    fn get_write_watch_reset(
        &self,
        base_va: u64,
        byte_len: u64,
        out_pages: &mut Vec<u64>,
    ) -> Result<(), MemoryError> {
        let num_pages = byte_len / PAGE_SIZE;
        let mut g = self.inner.lock();
        for i in 0..num_pages {
            let page_va = base_va + i * PAGE_SIZE;
            if let Some(st) = g.pages.get_mut(&page_va)
                && st.write_watch_dirty
            {
                st.write_watch_dirty = false;
                out_pages.push(page_va);
            }
        }
        Ok(())
    }

    fn max_protect_run_bytes(&self) -> u64 {
        self.inner.lock().max_protect_run_bytes
    }
}

//! Windows coherent page-write tracking:
//! - [`WinWriteWatch`]: `MEM_WRITE_WATCH` + `GetWriteWatch` / `ResetWriteWatch` with a startup
//!   1-page self-test (detecting broken emulation environments).
//! - [`WinVehGuard`]: `AddVectoredExceptionHandler(1, ...)` write-fault guard wired cleanly to
//!   `vk_memory::AddressSpace::handle_veh_write_fault`.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;
use vk_memory::{AddressSpace, align_down_page};
use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, GetLastError};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
};
use windows_sys::Win32::System::Memory::{
    GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, ResetWriteWatch,
    VirtualAlloc, VirtualFree,
};

use crate::error::PalError;
use crate::vmem::PAGE_GRANULARITY;
use crate::watch::{FaultCallback, WriteFaultAction};

/// `WRITE_WATCH_FLAG_RESET` (`0x01`) is not exported by `windows-sys 0.61.2`.
const WRITE_WATCH_FLAG_RESET: u32 = 0x0000_0001;
/// `MEM_WRITE_WATCH` (`0x0020_0000`) is not exported by `windows-sys 0.61.2`.
const MEM_WRITE_WATCH_RAW: u32 = 0x0020_0000;

/// Windows `MEM_WRITE_WATCH` helper wrapping `GetWriteWatch` / `ResetWriteWatch`.
#[derive(Clone, Copy, Debug, Default)]
pub struct WinWriteWatch;

impl WinWriteWatch {
    /// Runs a 1-page (64 KiB) startup self-test verifying that `MEM_WRITE_WATCH` accurately
    /// reports a written page and clears it atomically on `WRITE_WATCH_FLAG_RESET`.
    ///
    /// Returns `Ok(true)` if write-watch behaves per specification, or `Ok(false)` if the host
    /// environment silently fails to track or reset dirty pages.
    pub fn run_startup_self_test() -> Result<bool, PalError> {
        // SAFETY: Allocates one fresh 64 KiB `MEM_WRITE_WATCH` page strictly for this self-test.
        let base = unsafe {
            VirtualAlloc(
                ptr::null(),
                PAGE_GRANULARITY,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH_RAW,
                PAGE_READWRITE,
            )
        };
        if base.is_null() {
            // SAFETY: `GetLastError` is always safe to call after a failed Win32 API.
            let code = unsafe { GetLastError() };
            return Err(PalError::from_os_code("VirtualAlloc(MEM_WRITE_WATCH self-test)", code as i32));
        }

        let result = (|| -> Result<bool, PalError> {
            Self::reset_write_watch(base as usize as u64, PAGE_GRANULARITY as u64)?;

            // Perform a single volatile byte write into the test page.
            // SAFETY: `base` points to 64 KiB of committed `PAGE_READWRITE` memory owned by this test.
            unsafe {
                ptr::write_volatile(base.cast::<u8>(), 0xA5);
            }

            let mut dirty_first = Vec::new();
            Self::get_write_watch_reset(
                base as usize as u64,
                PAGE_GRANULARITY as u64,
                &mut dirty_first,
            )?;
            let expected_va = align_down_page(base as usize as u64);
            if dirty_first != [expected_va] {
                return Ok(false);
            }

            // Second immediate harvest without further writes MUST report zero dirty pages.
            let mut dirty_second = Vec::new();
            Self::get_write_watch_reset(
                base as usize as u64,
                PAGE_GRANULARITY as u64,
                &mut dirty_second,
            )?;
            Ok(dirty_second.is_empty())
        })();

        // SAFETY: Always free the temporary test allocation regardless of test outcome.
        unsafe {
            let _ = VirtualFree(base, 0, MEM_RELEASE);
        }
        result
    }

    /// Resets write-tracking state on `[base_va, base_va + byte_len)` via `ResetWriteWatch`.
    pub fn reset_write_watch(base_va: u64, byte_len: u64) -> Result<(), PalError> {
        // SAFETY: Caller guarantees `[base_va, base_va + byte_len)` is a `MEM_WRITE_WATCH` region.
        let status = unsafe { ResetWriteWatch(base_va as usize as *const c_void, byte_len as usize) };
        if status != 0 {
            return Err(PalError::from_os_code("ResetWriteWatch", status as i32));
        }
        Ok(())
    }

    /// Drains and atomically resets dirty 64 KiB page VAs in `[base_va, base_va + byte_len)`.
    pub fn get_write_watch_reset(
        base_va: u64,
        byte_len: u64,
        out_pages: &mut Vec<u64>,
    ) -> Result<(), PalError> {
        const CHUNK_LEN: usize = 4096;
        let mut addrs: [*mut c_void; CHUNK_LEN] = [ptr::null_mut(); CHUNK_LEN];
        let mut last_64k = u64::MAX;
        let max_iters = (byte_len.div_ceil(4096) as usize).div_ceil(CHUNK_LEN).max(1);

        for _ in 0..max_iters {
            let mut count = CHUNK_LEN;
            let mut granularity = 0u32;
            // SAFETY: `addrs` holds `CHUNK_LEN` pointers and `[base_va, base_va + byte_len)` is a
            // live `MEM_WRITE_WATCH` allocation.
            let status = unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    base_va as usize as *const c_void,
                    byte_len as usize,
                    addrs.as_mut_ptr(),
                    &mut count,
                    &mut granularity,
                )
            };
            if status != 0 {
                return Err(PalError::from_os_code("GetWriteWatch", status as i32));
            }
            for ptr_va in addrs.iter().take(count) {
                let page_64k = align_down_page(*ptr_va as usize as u64);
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
}

static VEH_INSTALL_MUTEX: Mutex<()> = Mutex::new(());
static VEH_INSTALLED: AtomicBool = AtomicBool::new(false);
static VEH_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static VEH_CALLBACK: AtomicUsize = AtomicUsize::new(0);
static VEH_CTX: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static VEH_HANDLED_COUNT: AtomicU64 = AtomicU64::new(0);

/// Zero-alloc RAII guard tracking threads inside `veh_trampoline` so `WinVehGuard::drop` drains
/// all in-flight VEH invocations before freeing `owned_space_raw`.
struct VehInFlightGuard;

impl VehInFlightGuard {
    #[inline]
    fn enter() -> Self {
        // `SeqCst` pairs with `VEH_CALLBACK.store(0, SeqCst)` + `VEH_IN_FLIGHT.load(SeqCst)`
        // in `WinVehGuard::drop` (Dekker store-load ordering).
        VEH_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for VehInFlightGuard {
    #[inline]
    fn drop(&mut self) {
        VEH_IN_FLIGHT.fetch_sub(1, Ordering::Release);
    }
}

/// Returns the total write faults resolved by [`WinVehGuard`].
#[inline]
pub fn veh_handled_fault_count() -> u64 {
    VEH_HANDLED_COUNT.load(Ordering::Relaxed)
}

unsafe extern "system" fn veh_trampoline(exception_info: *mut EXCEPTION_POINTERS) -> i32 {
    let _in_flight = VehInFlightGuard::enter();
    if exception_info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: Windows passes a valid `EXCEPTION_POINTERS` to registered VEH callbacks.
    let record = unsafe { (*exception_info).ExceptionRecord };
    if record.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: `record` is non-null and kernel-populated for this exception.
    let (code, num_params, access_type, fault_va) = unsafe {
        (
            (*record).ExceptionCode,
            (*record).NumberParameters,
            (*record).ExceptionInformation[0],
            (*record).ExceptionInformation[1] as u64,
        )
    };
    if code != EXCEPTION_ACCESS_VIOLATION || num_params < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let is_write = access_type == 1;
    // `SeqCst` load completes the Dekker pair with `VEH_IN_FLIGHT.fetch_add(1, SeqCst)` and `Drop`.
    let cb_addr = VEH_CALLBACK.load(Ordering::SeqCst);
    if cb_addr == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let ctx = VEH_CTX.load(Ordering::Acquire);
    // SAFETY: `cb_addr` was stored from a valid `FaultCallback` by `WinVehGuard::install`.
    let cb: FaultCallback = unsafe { core::mem::transmute(cb_addr) };
    // SAFETY: `cb` performs zero heap allocs / zero non-leaf locks and `ctx` stays alive until
    // after `RemoveVectoredExceptionHandler` completes in `WinVehGuard::drop`.
    match unsafe { cb(fault_va, is_write, ctx) } {
        WriteFaultAction::ContinueExecution => {
            VEH_HANDLED_COUNT.fetch_add(1, Ordering::Relaxed);
            EXCEPTION_CONTINUE_EXECUTION
        }
        WriteFaultAction::ContinueSearch => EXCEPTION_CONTINUE_SEARCH,
    }
}

unsafe extern "C" fn win_address_space_callback(
    fault_va: u64,
    is_write: bool,
    ctx: *mut c_void,
) -> WriteFaultAction {
    if !is_write || ctx.is_null() {
        return WriteFaultAction::ContinueSearch;
    }
    // SAFETY: `ctx` is an `Arc<AddressSpace>` pointer kept alive until after VEH removal.
    let space = unsafe { &*(ctx as *const AddressSpace) };
    space.handle_veh_write_fault(fault_va).into()
}

/// RAII handle owning the first-chance Windows Vectored Exception Handler (`AddVectoredExceptionHandler(1, ...)`).
pub struct WinVehGuard {
    veh_handle: *mut c_void,
    owned_space_raw: *const AddressSpace,
}

// SAFETY: Win32 VEH handles are process-global and removed under `VEH_INSTALL_MUTEX`.
unsafe impl Send for WinVehGuard {}

impl WinVehGuard {
    /// Installs a custom zero-alloc [`FaultCallback`] as a first-chance VEH handler.
    ///
    /// # Safety
    /// `ctx` must remain valid until the returned [`WinVehGuard`] is dropped.
    pub unsafe fn install(callback: FaultCallback, ctx: *mut c_void) -> Result<Self, PalError> {
        let _lock = VEH_INSTALL_MUTEX.lock();
        if VEH_INSTALLED.load(Ordering::Acquire) {
            return Err(PalError::AlreadyActive {
                what: "WinVehGuard",
            });
        }
        VEH_CTX.store(ctx, Ordering::Release);
        VEH_CALLBACK.store(callback as usize, Ordering::Release);
        // SAFETY: `veh_trampoline` has the exact `PVECTORED_EXCEPTION_HANDLER` signature.
        let handle = unsafe { AddVectoredExceptionHandler(1, Some(veh_trampoline)) };
        if handle.is_null() {
            VEH_CALLBACK.store(0, Ordering::Release);
            VEH_CTX.store(ptr::null_mut(), Ordering::Release);
            // SAFETY: `GetLastError` is safe after a failed Win32 API call.
            let code = unsafe { GetLastError() };
            return Err(PalError::from_os_code("AddVectoredExceptionHandler", code as i32));
        }
        VEH_INSTALLED.store(true, Ordering::Release);
        Ok(Self {
            veh_handle: handle,
            owned_space_raw: ptr::null(),
        })
    }

    /// Installs the first-chance VEH handler wired directly to `vk_memory::AddressSpace`.
    pub fn install_for_address_space(space: Arc<AddressSpace>) -> Result<Self, PalError> {
        let raw = Arc::into_raw(space);
        // SAFETY: `win_address_space_callback` only acquires L6 stripe + `VirtualProtect`, and
        // `raw` remains live until after `RemoveVectoredExceptionHandler` in `Drop`.
        match unsafe { Self::install(win_address_space_callback, raw.cast_mut().cast::<c_void>()) } {
            Ok(mut guard) => {
                guard.owned_space_raw = raw;
                Ok(guard)
            }
            Err(err) => {
                // SAFETY: Install failed; reclaim the `Arc`.
                unsafe {
                    drop(Arc::from_raw(raw));
                }
                Err(err)
            }
        }
    }
}

impl Drop for WinVehGuard {
    fn drop(&mut self) {
        let _lock = VEH_INSTALL_MUTEX.lock();
        if VEH_INSTALLED.swap(false, Ordering::AcqRel) {
            if !self.veh_handle.is_null() {
                // SAFETY: `self.veh_handle` was returned by `AddVectoredExceptionHandler`.
                unsafe {
                    let _ = RemoveVectoredExceptionHandler(self.veh_handle);
                }
            }
            VEH_CALLBACK.store(0, Ordering::SeqCst);
            VEH_CTX.store(ptr::null_mut(), Ordering::SeqCst);
            // Wait for any threads already executing inside `veh_trampoline` to finish before
            // freeing `owned_space_raw` (`SeqCst` Dekker pair with `VEH_IN_FLIGHT.fetch_add`).
            while VEH_IN_FLIGHT.load(Ordering::SeqCst) != 0 {
                core::hint::spin_loop();
            }
        }
        if !self.owned_space_raw.is_null() {
            // SAFETY: VEH has been removed before dropping the owned `Arc<AddressSpace>`.
            unsafe {
                drop(Arc::from_raw(self.owned_space_raw));
            }
            self.owned_space_raw = ptr::null();
        }
    }
}

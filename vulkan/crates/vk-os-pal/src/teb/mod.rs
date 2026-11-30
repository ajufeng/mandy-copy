//! Guest x64 Thread Environment Block (`GuestTeb`), Process Environment Block (`GuestPeb`),
//! and `GS:` segment base management (`ScopedGuestGs`).
//!
//! On Linux x86-64, glibc and Rust exclusively use `FS:` for ELF TLS, leaving `GS:` free for
//! zero-overhead guest TEB access (`mov rax, gs:[0x30]`, `gs:[0x58]` module TLS slot 0,
//! `gs:[0x68]` `LastErrorValue`, `gs:[0x1480]` `TlsSlots[64]`).

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod linux_x64;
#[cfg(windows)]
pub mod windows;

use core::mem::{offset_of, size_of};

use crate::error::PalError;

/// Number of inline TLS slots embedded directly in the x64 TEB (`+0x1480`).
pub const TEB_INLINE_TLS_SLOTS: usize = 64;

/// Mechanism used to read and write the x86-64 `GS:` segment base on the current host.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GsBaseMechanism {
    /// Zero-syscall `rdgsbase` / `wrgsbase` hardware instructions (CPUID + kernel `HWCAP2_FSGSBASE`).
    FsgsbaseInstructions,
    /// Linux `arch_prctl(ARCH_GET_GS / ARCH_SET_GS)` syscall fallback.
    ArchPrctlSyscall,
    /// Native Windows OS-managed `GS:` TEB (read-only inspection).
    NativeWindowsTeb,
}

/// Windows x64 `CLIENT_ID` pair embedded at `TEB + 0x40`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestClientId {
    /// `UniqueProcess` (`TEB + 0x40`).
    pub unique_process: u64,
    /// `UniqueThread` (`TEB + 0x48`).
    pub unique_thread: u64,
}

/// Page-aligned synthetic Windows x64 Process Environment Block (`PEB`, `#[repr(C, align(4096))]`).
#[repr(C, align(4096))]
pub struct GuestPeb {
    /// `+0x00`: `InheritedAddressSpace`.
    pub inherited_address_space: u8,
    /// `+0x01`: `ReadImageFileExecOptions`.
    pub read_image_file_exec_options: u8,
    /// `+0x02`: `BeingDebugged`.
    pub being_debugged: u8,
    /// `+0x03`: `BitField`.
    pub bit_field: u8,
    /// `+0x04`: Alignment padding.
    pub _pad0: u32,
    /// `+0x08`: `Mutant`.
    pub mutant: u64,
    /// `+0x10`: `ImageBaseAddress`.
    pub image_base_address: u64,
    /// `+0x18`: `Ldr` (`PEB_LDR_DATA*`).
    pub ldr: u64,
    /// `+0x20`: `ProcessParameters` (`RTL_USER_PROCESS_PARAMETERS*`).
    pub process_parameters: u64,
    /// `+0x28`: `SubSystemData`.
    pub sub_system_data: u64,
    /// `+0x30`: `ProcessHeap`.
    pub process_heap: u64,
    /// `+0x38..+0xB8`: Reserved fields.
    pub _reserved_038: [u8; 0xB8 - 0x38],
    /// `+0xB8`: `NumberOfProcessors`.
    pub number_of_processors: u32,
    /// `+0xBC..+0x118`: Reserved fields.
    pub _reserved_0bc: [u8; 0x118 - 0xBC],
    /// `+0x118`: `OSMajorVersion` (default `10`).
    pub os_major_version: u32,
    /// `+0x11C`: `OSMinorVersion` (default `0`).
    pub os_minor_version: u32,
    /// `+0x120`: `OSBuildNumber` (default `26100`).
    pub os_build_number: u16,
    /// `+0x122..+0x1000`: Tail padding to a full 4 KiB page.
    pub _reserved_tail: [u8; 0x1000 - 0x122],
}

impl Default for GuestPeb {
    fn default() -> Self {
        Self::new()
    }
}

impl GuestPeb {
    /// Creates a zero-initialized [`GuestPeb`] with default Windows 10/11 version numbers.
    pub const fn new() -> Self {
        Self {
            inherited_address_space: 0,
            read_image_file_exec_options: 0,
            being_debugged: 0,
            bit_field: 0,
            _pad0: 0,
            mutant: u64::MAX,
            image_base_address: 0,
            ldr: 0,
            process_parameters: 0,
            sub_system_data: 0,
            process_heap: 0,
            _reserved_038: [0u8; 0xB8 - 0x38],
            number_of_processors: 8,
            _reserved_0bc: [0u8; 0x118 - 0xBC],
            os_major_version: 10,
            os_minor_version: 0,
            os_build_number: 26100,
            _reserved_tail: [0u8; 0x1000 - 0x122],
        }
    }

    /// Allocates a page-aligned [`GuestPeb`] on the heap.
    pub fn new_boxed() -> Box<Self> {
        Box::new(Self::new())
    }

    /// Sets `ProcessHeap` (`PEB + 0x30`).
    #[inline]
    pub fn set_process_heap(&mut self, heap: u64) {
        self.process_heap = heap;
    }

    /// Reads `ProcessHeap` (`PEB + 0x30`).
    #[inline]
    pub const fn process_heap(&self) -> u64 {
        self.process_heap
    }

    /// Sets `Ldr` (`PEB + 0x18`, pointer to Win64 `PEB_LDR_DATA`).
    #[inline]
    pub fn set_peb_ldr(&mut self, ldr: u64) {
        self.ldr = ldr;
    }

    /// Reads `Ldr` (`PEB + 0x18`).
    #[inline]
    pub const fn peb_ldr(&self) -> u64 {
        self.ldr
    }
}

/// Page-aligned synthetic Windows x64 Thread Environment Block (`TEB`, `#[repr(C, align(4096))]`).
///
/// Field offsets match the exact Windows x64 ABI expected by PE32+ code accessing `gs:[offset]`.
#[repr(C, align(4096))]
pub struct GuestTeb {
    /// `+0x00`: `NtTib.ExceptionList` (`u64::MAX` on x64 table-based SEH).
    pub exception_list: u64,
    /// `+0x08`: `NtTib.StackBase` (top of thread stack).
    pub stack_base: u64,
    /// `+0x10`: `NtTib.StackLimit` (bottom of usable stack above guard page).
    pub stack_limit: u64,
    /// `+0x18`: `NtTib.SubSystemTib`.
    pub sub_system_tib: u64,
    /// `+0x20`: `NtTib.FiberData`.
    pub fiber_data: u64,
    /// `+0x28`: `NtTib.ArbitraryUserPointer`.
    pub arbitrary_user_pointer: u64,
    /// `+0x30`: `NtTib.Self` (`NtCurrentTeb()`, linear address of this struct).
    pub self_ptr: u64,
    /// `+0x38`: `EnvironmentPointer`.
    pub environment_pointer: u64,
    /// `+0x40`: `ClientId` (`UniqueProcess` at `+0x40`, `UniqueThread` at `+0x48`).
    pub client_id: GuestClientId,
    /// `+0x50`: `ActiveRpcHandle`.
    pub active_rpc_handle: u64,
    /// `+0x58`: `ThreadLocalStoragePointer` (array of per-module static TLS pointers; `[0]` = main EXE).
    pub thread_local_storage_pointer: u64,
    /// `+0x60`: `ProcessEnvironmentBlock` (`*const GuestPeb`).
    pub process_environment_block: u64,
    /// `+0x68`: `LastErrorValue` (`GetLastError` / `SetLastError`).
    pub last_error_value: u32,
    /// `+0x6C..+0x1480`: Reserved NT TEB fields.
    pub _reserved_06c: [u8; 0x1480 - 0x6C],
    /// `+0x1480`: `TlsSlots[64]` (`TlsGetValue` / `TlsSetValue` slots 0..63).
    pub tls_slots: [u64; TEB_INLINE_TLS_SLOTS],
    /// `+0x1680..+0x1780`: Reserved fields between `TlsSlots` and `TlsExpansionSlots`.
    pub _reserved_1680: [u8; 0x1780 - 0x1680],
    /// `+0x1780`: `TlsExpansionSlots` (slots 64..1087).
    pub tls_expansion_slots: u64,
    /// `+0x1788..+0x17C8`: Reserved fields.
    pub _reserved_1788: [u8; 0x17C8 - 0x1788],
    /// `+0x17C8`: `FlsData` (Fiber Local Storage backing table).
    pub fls_data: u64,
    /// `+0x17D0..+0x2000`: Tail padding to two full 4 KiB pages (8 KiB).
    pub _reserved_tail: [u8; 0x2000 - 0x17D0],
}

const _: () = {
    assert!(core::mem::align_of::<GuestPeb>() == 4096);
    assert!(size_of::<GuestPeb>() == 4096);
    assert!(offset_of!(GuestPeb, being_debugged) == 0x02);
    assert!(offset_of!(GuestPeb, image_base_address) == 0x10);
    assert!(offset_of!(GuestPeb, ldr) == 0x18);
    assert!(offset_of!(GuestPeb, process_heap) == 0x30);
    assert!(offset_of!(GuestPeb, number_of_processors) == 0xB8);
    assert!(offset_of!(GuestPeb, os_major_version) == 0x118);
    assert!(offset_of!(GuestPeb, os_build_number) == 0x120);

    assert!(core::mem::align_of::<GuestTeb>() == 4096);
    assert!(size_of::<GuestTeb>() == 8192);
    assert!(offset_of!(GuestTeb, exception_list) == 0x00);
    assert!(offset_of!(GuestTeb, stack_base) == 0x08);
    assert!(offset_of!(GuestTeb, stack_limit) == 0x10);
    assert!(offset_of!(GuestTeb, self_ptr) == 0x30);
    assert!(offset_of!(GuestTeb, client_id) == 0x40);
    assert!(offset_of!(GuestTeb, thread_local_storage_pointer) == 0x58);
    assert!(offset_of!(GuestTeb, process_environment_block) == 0x60);
    assert!(offset_of!(GuestTeb, last_error_value) == 0x68);
    assert!(offset_of!(GuestTeb, tls_slots) == 0x1480);
    assert!(offset_of!(GuestTeb, tls_expansion_slots) == 0x1780);
    assert!(offset_of!(GuestTeb, fls_data) == 0x17C8);
};

impl Default for GuestTeb {
    fn default() -> Self {
        Self::new_unlinked()
    }
}

impl GuestTeb {
    /// Constructs a zeroed [`GuestTeb`] with `exception_list = u64::MAX` (`self_ptr` not yet set;
    /// call [`Self::init_self_ptr`] once pinned at its final address, or use [`Self::new_boxed`]).
    pub const fn new_unlinked() -> Self {
        Self {
            exception_list: u64::MAX,
            stack_base: 0,
            stack_limit: 0,
            sub_system_tib: 0,
            fiber_data: 0,
            arbitrary_user_pointer: 0,
            self_ptr: 0,
            environment_pointer: 0,
            client_id: GuestClientId {
                unique_process: 0,
                unique_thread: 0,
            },
            active_rpc_handle: 0,
            thread_local_storage_pointer: 0,
            process_environment_block: 0,
            last_error_value: 0,
            _reserved_06c: [0u8; 0x1480 - 0x6C],
            tls_slots: [0u64; TEB_INLINE_TLS_SLOTS],
            _reserved_1680: [0u8; 0x1780 - 0x1680],
            tls_expansion_slots: 0,
            _reserved_1788: [0u8; 0x17C8 - 0x1788],
            fls_data: 0,
            _reserved_tail: [0u8; 0x2000 - 0x17D0],
        }
    }

    /// Allocates a page-aligned [`GuestTeb`] at a stable heap address, initializes `self_ptr`
    /// (`gs:[0x30]`) to its own address, and populates `stack_base` (`+0x08`) / `stack_limit`
    /// (`+0x10`) from the calling OS thread's stack bounds.
    pub fn new_boxed() -> Box<Self> {
        let mut teb = Box::new(Self::new_unlinked());
        teb.init_self_ptr();
        teb.init_current_thread_stack_bounds();
        teb
    }

    /// Populates `stack_base` (`+0x08`, high address) and `stack_limit` (`+0x10`, low address)
    /// from the calling thread's OS stack bounds (with a conservative local-variable fallback).
    #[inline]
    pub fn init_current_thread_stack_bounds(&mut self) {
        let (stack_base, stack_limit) = query_current_thread_stack_bounds();
        self.set_stack_limits(stack_base, stack_limit);
    }

    /// Sets `self_ptr` (`+0x30`) to the current linear address of `self`.
    #[inline]
    pub fn init_self_ptr(&mut self) {
        self.self_ptr = (self as *const Self) as usize as u64;
    }

    /// Associates a [`GuestPeb`] pointer with `process_environment_block` (`+0x60`).
    #[inline]
    pub fn set_peb(&mut self, peb: *const GuestPeb) {
        self.process_environment_block = peb as usize as u64;
    }

    /// Sets `stack_base` (`+0x08`) and `stack_limit` (`+0x10`).
    #[inline]
    pub fn set_stack_limits(&mut self, stack_base: u64, stack_limit: u64) {
        self.stack_base = stack_base;
        self.stack_limit = stack_limit;
    }

    /// Sets `client_id` (`UniqueProcess` at `+0x40`, `UniqueThread` at `+0x48`).
    #[inline]
    pub fn set_client_id(&mut self, pid: u64, tid: u64) {
        self.client_id = GuestClientId {
            unique_process: pid,
            unique_thread: tid,
        };
    }

    /// Sets `last_error_value` (`+0x68`).
    #[inline]
    pub fn set_last_error(&mut self, err: u32) {
        self.last_error_value = err;
    }

    /// Reads `last_error_value` (`+0x68`).
    #[inline]
    pub const fn last_error(&self) -> u32 {
        self.last_error_value
    }

    /// Writes inline TLS slot `index` (`0..64`, at `+0x1480 + index * 8`).
    pub fn set_tls_slot(&mut self, index: usize, value: u64) -> Result<(), PalError> {
        let slot = self
            .tls_slots
            .get_mut(index)
            .ok_or(PalError::InvalidArgument {
                detail: "inline TLS slot index out of range 0..64",
            })?;
        *slot = value;
        Ok(())
    }

    /// Reads inline TLS slot `index` (`0..64`).
    #[inline]
    pub fn tls_slot(&self, index: usize) -> Option<u64> {
        self.tls_slots.get(index).copied()
    }
}

/// Conservative fallback stack bounds `(stack_base, stack_limit)` anchored around a local stack
/// variable (`stack_limit < sp < stack_base`, page-aligned).
#[inline(never)]
fn conservative_stack_bounds_estimate() -> (u64, u64) {
    let local_marker: usize = 0;
    let sp = core::hint::black_box(&local_marker as *const usize) as usize as u64;
    let stack_base = sp.saturating_add(64 * 1024).saturating_add(4095) & !4095u64;
    let stack_limit = sp.saturating_sub(1024 * 1024) & !4095u64;
    (stack_base, stack_limit)
}

/// Queries the calling OS thread's real stack bounds in Win64 `NT_TIB` convention:
/// `(stack_base, stack_limit)` where `stack_base` is the high end (top of descending x86-64 stack)
/// and `stack_limit` is the low end (bottom of usable stack).
///
/// On Linux, queries `pthread_getattr_np` + `pthread_attr_getstack` and falls back to a
/// conservative estimate around a local variable on failure.
#[inline(never)]
pub fn query_current_thread_stack_bounds() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        let local_marker: usize = 0;
        let sp = core::hint::black_box(&local_marker as *const usize) as usize;
        let mut attr = core::mem::MaybeUninit::<libc::pthread_attr_t>::zeroed();
        // SAFETY: `pthread_self()` returns the calling thread handle and `pthread_getattr_np`
        // initializes `attr` for the calling thread.
        if unsafe { libc::pthread_getattr_np(libc::pthread_self(), attr.as_mut_ptr()) } == 0 {
            // SAFETY: `pthread_getattr_np` returned 0, so `attr` is initialized and MUST be
            // destroyed via `pthread_attr_destroy` before returning.
            let mut attr = unsafe { attr.assume_init() };
            let mut stack_addr: *mut libc::c_void = core::ptr::null_mut();
            let mut stack_size: libc::size_t = 0;
            // SAFETY: `attr` is an initialized `pthread_attr_t`; output pointers are valid.
            let rc = unsafe { libc::pthread_attr_getstack(&attr, &mut stack_addr, &mut stack_size) };
            // SAFETY: Always release resources allocated by `pthread_getattr_np`.
            unsafe {
                let _ = libc::pthread_attr_destroy(&mut attr);
            }
            if rc == 0 && !stack_addr.is_null() && stack_size > 0 {
                let low = stack_addr as usize;
                if let Some(high) = low.checked_add(stack_size)
                    && sp >= low
                    && sp < high
                {
                    return (high as u64, low as u64);
                }
            }
        }
    }
    conservative_stack_bounds_estimate()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use linux_x64::{
    ScopedGuestGs, active_gs_mechanism, has_fsgsbase, read_gs_base, write_gs_base,
};
#[cfg(windows)]
pub use windows::{ScopedGuestGs, active_gs_mechanism, read_gs_base};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teb_populates_real_stack_bounds_and_peb_setters() {
        let local: u64 = 0x1234;
        let sp = core::hint::black_box(&local as *const u64) as usize as u64;

        let teb = GuestTeb::new_boxed();
        assert!(
            teb.stack_base > teb.stack_limit,
            "stack_base ({:#x}) must exceed stack_limit ({:#x})",
            teb.stack_base,
            teb.stack_limit
        );
        assert!(
            sp >= teb.stack_limit && sp < teb.stack_base,
            "current stack pointer {sp:#x} must lie in [{:#x}, {:#x})",
            teb.stack_limit,
            teb.stack_base
        );

        let mut peb = GuestPeb::new_boxed();
        peb.set_process_heap(0x0010_0000);
        peb.set_peb_ldr(0x0020_0000);
        assert_eq!(peb.process_heap(), 0x0010_0000);
        assert_eq!(peb.peb_ldr(), 0x0020_0000);
        assert_eq!(peb.process_heap, 0x0010_0000);
        assert_eq!(peb.ldr, 0x0020_0000);
    }
}

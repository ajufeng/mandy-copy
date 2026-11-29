//! Windows x86-64 Guest TEB (`GuestTeb`), PEB (`GuestPeb`), and static TLS slot-0 context.
//!
//! Re-exports [`vk_os_pal::teb::GuestTeb`] and [`vk_os_pal::teb::GuestPeb`] so guest TEBs pass
//! directly into [`vk_os_pal::ScopedGuestGs::enter`] without type conversion, while enforcing
//! every required x86-64 Windows TEB/PEB field offset via compile-time `offset_of!` assertions.

use core::mem::{align_of, offset_of, size_of};

pub use vk_os_pal::teb::{
    GsBaseMechanism, GuestClientId, GuestPeb, GuestTeb, TEB_INLINE_TLS_SLOTS,
};
#[cfg(any(all(target_os = "linux", target_arch = "x86_64"), windows))]
pub use vk_os_pal::teb::{ScopedGuestGs, active_gs_mechanism, read_gs_base};

// Compile-time verification of exact Windows x86-64 TEB and PEB ABI offsets.
const _: () = {
    assert!(align_of::<GuestTeb>() == 4096);
    assert!(size_of::<GuestTeb>() == 8192);
    assert!(offset_of!(GuestTeb, exception_list) == 0x00);
    assert!(offset_of!(GuestTeb, stack_base) == 0x08);
    assert!(offset_of!(GuestTeb, stack_limit) == 0x10);
    assert!(offset_of!(GuestTeb, self_ptr) == 0x30);
    assert!(offset_of!(GuestTeb, client_id) + offset_of!(GuestClientId, unique_process) == 0x40);
    assert!(offset_of!(GuestTeb, client_id) + offset_of!(GuestClientId, unique_thread) == 0x48);
    assert!(offset_of!(GuestTeb, thread_local_storage_pointer) == 0x58);
    assert!(offset_of!(GuestTeb, process_environment_block) == 0x60);
    assert!(offset_of!(GuestTeb, last_error_value) == 0x68);
    assert!(offset_of!(GuestTeb, tls_slots) == 0x1480);

    assert!(align_of::<GuestPeb>() == 4096);
    assert!(size_of::<GuestPeb>() == 4096);
    assert!(offset_of!(GuestPeb, image_base_address) == 0x10);
    assert!(offset_of!(GuestPeb, process_heap) == 0x30);
};

/// Owns heap-pinned [`GuestTeb`], [`GuestPeb`], and per-module static TLS slot-0 storage
/// (`gs:[0x58] -> [tls_slot0_ptr]`) via raw heap pointers (`Box::into_raw`) so moving
/// [`GuestThreadContext`] never retags stored guest pointers under Stacked Borrows.
pub struct GuestThreadContext {
    teb: *mut GuestTeb,
    peb: *mut GuestPeb,
    tls_pointer_array: *mut [u64; 1],
    tls_slot0_data: *mut [u8],
}

// SAFETY: `GuestThreadContext` has unique ownership of its four disjoint heap allocations and
// exposes them strictly through `&self` / `&mut self` (reclaimed solely in `Drop`).
unsafe impl Send for GuestThreadContext {}

impl GuestThreadContext {
    /// Creates a new pinned guest thread context with initialized `self_ptr` (`gs:[0x30]`),
    /// linked `PEB` (`gs:[0x60]`), process/thread IDs (`+0x40/+0x48`), and static TLS slot 0
    /// (`gs:[0x58]`) copied from `tls_template` plus `tls_zero_fill` zero bytes.
    pub fn new(
        image_base: u64,
        pid: u64,
        tid: u64,
        tls_template: &[u8],
        tls_zero_fill: usize,
    ) -> Self {
        let mut peb_box = GuestPeb::new_boxed();
        peb_box.image_base_address = image_base;
        let peb = Box::into_raw(peb_box);

        let total_tls = tls_template.len().saturating_add(tls_zero_fill).max(64);
        let mut tls_buf = vec![0u8; total_tls].into_boxed_slice();
        if !tls_template.is_empty() {
            tls_buf[..tls_template.len()].copy_from_slice(tls_template);
        }
        let tls_slot0_data = Box::into_raw(tls_buf);
        let tls_slot0_ptr = tls_slot0_data.cast::<u8>() as usize as u64;
        let tls_pointer_array = Box::into_raw(Box::new([tls_slot0_ptr]));

        let teb = Box::into_raw(GuestTeb::new_boxed());
        // SAFETY: `teb` is freshly heap-allocated via `Box::into_raw` and exclusively owned here;
        // `peb` and `tls_pointer_array` are already converted to raw pointers so moving `Self`
        // will never retag them.
        unsafe {
            (*teb).init_self_ptr();
            (*teb).set_peb(peb.cast_const());
            (*teb).set_client_id(pid, tid);
            (*teb).thread_local_storage_pointer = tls_pointer_array as usize as u64;
        }

        Self {
            teb,
            peb,
            tls_pointer_array,
            tls_slot0_data,
        }
    }

    /// Returns a shared reference to the pinned [`GuestTeb`].
    #[inline]
    pub fn teb(&self) -> &GuestTeb {
        // SAFETY: `self.teb` is valid for the lifetime of `self`.
        unsafe { &*self.teb }
    }

    /// Returns a mutable reference to the pinned [`GuestTeb`].
    #[inline]
    pub fn teb_mut(&mut self) -> &mut GuestTeb {
        // SAFETY: `self.teb` is exclusively owned by `&mut self`.
        unsafe { &mut *self.teb }
    }

    /// Returns a shared reference to the pinned [`GuestPeb`].
    #[inline]
    pub fn peb(&self) -> &GuestPeb {
        // SAFETY: `self.peb` is valid for the lifetime of `self`.
        unsafe { &*self.peb }
    }

    /// Returns the linear address of the static TLS pointer array (`gs:[0x58]`).
    #[inline]
    pub fn tls_pointer_array_addr(&self) -> u64 {
        self.tls_pointer_array as usize as u64
    }
}

impl Drop for GuestThreadContext {
    fn drop(&mut self) {
        // SAFETY: All four pointers originated from `Box::into_raw` in `Self::new` and are
        // reclaimed exactly once here after all guest references have ended.
        unsafe {
            drop(Box::from_raw(self.teb));
            drop(Box::from_raw(self.tls_pointer_array));
            drop(Box::from_raw(self.tls_slot0_data));
            drop(Box::from_raw(self.peb));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_thread_context_links_teb_peb_and_tls0() {
        let template = [0xAAu8, 0xBB, 0xCC, 0xDD];
        let ctx = GuestThreadContext::new(0x1_4000_0000, 1234, 5678, &template, 16);
        assert_eq!(
            ctx.teb().self_ptr,
            (ctx.teb() as *const GuestTeb) as usize as u64
        );
        assert_eq!(
            ctx.teb().process_environment_block,
            (ctx.peb() as *const GuestPeb) as usize as u64
        );
        assert_eq!(ctx.teb().client_id.unique_process, 1234);
        assert_eq!(ctx.teb().client_id.unique_thread, 5678);
        assert_eq!(
            ctx.teb().thread_local_storage_pointer,
            ctx.tls_pointer_array_addr()
        );
        assert_eq!(ctx.peb().image_base_address, 0x1_4000_0000);
    }
}

//! Windows x86-64 Guest TEB (`GuestTeb`), PEB (`GuestPeb`), and static TLS slot-0 context.
//!
//! Re-exports [`vk_os_pal::teb::GuestTeb`] and [`vk_os_pal::teb::GuestPeb`] so guest TEBs pass
//! directly into [`vk_os_pal::ScopedGuestGs::enter`] without type conversion, while enforcing
//! every required x86-64 Windows TEB/PEB field offset via compile-time `offset_of!` assertions.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use core::mem::{align_of, offset_of, size_of};

pub use vk_os_pal::teb::{
    GsBaseMechanism, GuestClientId, GuestPeb, GuestTeb, TEB_INLINE_TLS_SLOTS,
    query_current_thread_stack_bounds,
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
    assert!(offset_of!(GuestPeb, ldr) == 0x18);
    assert!(offset_of!(GuestPeb, process_heap) == 0x30);
};

/// Minimum alignment (16 bytes) guaranteed for every per-thread static TLS block so Win64
/// SIMD (`movaps`/`vmovaps`) accesses via `gs:[0x58][tls_index]` never fault with `#GP`.
pub const MIN_STATIC_TLS_ALIGN: usize = 16;

/// Decodes PE `IMAGE_TLS_DIRECTORY64::Characteristics` (`IMAGE_SCN_ALIGN_*BYTES`, bits 20..24)
/// into a power-of-two byte alignment clamped to `[MIN_STATIC_TLS_ALIGN, 4096]`.
#[inline]
pub const fn decode_pe_tls_alignment(characteristics: u32) -> usize {
    let shift = (characteristics >> 20) & 0xF;
    if shift == 0 {
        return MIN_STATIC_TLS_ALIGN;
    }
    let raw = 1usize << (shift - 1);
    if raw < MIN_STATIC_TLS_ALIGN {
        MIN_STATIC_TLS_ALIGN
    } else if raw > 4096 {
        4096
    } else {
        raw
    }
}

/// Static `.tls` template metadata for one loaded PE module (main executable or sibling DLL).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticTlsTemplate {
    /// Initialized static TLS bytes copied from the PE image's `.tls` template.
    pub raw_data: Vec<u8>,
    /// Trailing zero-fill byte count (`SizeOfZeroFill` in `IMAGE_TLS_DIRECTORY64`).
    pub zero_fill: usize,
    /// Power-of-two byte alignment (`>= 16`, up to `4096`) for each thread's static TLS block.
    pub align: usize,
}

impl Default for StaticTlsTemplate {
    fn default() -> Self {
        Self {
            raw_data: Vec::new(),
            zero_fill: 0,
            align: MIN_STATIC_TLS_ALIGN,
        }
    }
}

impl StaticTlsTemplate {
    /// Creates a new [`StaticTlsTemplate`] with default 16-byte alignment.
    pub fn new(raw_data: Vec<u8>, zero_fill: usize) -> Self {
        Self {
            raw_data,
            zero_fill,
            align: MIN_STATIC_TLS_ALIGN,
        }
    }

    /// Creates a new [`StaticTlsTemplate`] with explicit power-of-two `align` clamped to
    /// `[MIN_STATIC_TLS_ALIGN, 4096]`.
    pub fn with_align(raw_data: Vec<u8>, zero_fill: usize, align: usize) -> Self {
        let clamped = if align.is_power_of_two() {
            align.clamp(MIN_STATIC_TLS_ALIGN, 4096)
        } else {
            MIN_STATIC_TLS_ALIGN
        };
        Self {
            raw_data,
            zero_fill,
            align: clamped,
        }
    }

    /// Total byte length of this module's per-thread static TLS block (minimum 64 bytes, rounded
    /// up to `self.effective_align()`).
    #[inline]
    pub fn block_len(&self) -> usize {
        let align = self.effective_align();
        let base = self.raw_data.len().saturating_add(self.zero_fill).max(64);
        base.checked_next_multiple_of(align).unwrap_or(base)
    }

    /// Effective power-of-two alignment clamped to `[MIN_STATIC_TLS_ALIGN, 4096]`.
    #[inline]
    pub fn effective_align(&self) -> usize {
        if self.align.is_power_of_two() {
            self.align.clamp(MIN_STATIC_TLS_ALIGN, 4096)
        } else {
            MIN_STATIC_TLS_ALIGN
        }
    }
}

/// Owns heap-pinned [`GuestTeb`], [`GuestPeb`], and aligned per-module static TLS storage
/// (`gs:[0x58] -> [tls_slot0_ptr, tls_slot1_ptr, ...]`) via raw heap pointers so moving
/// [`GuestThreadContext`] never retags stored guest pointers under Stacked Borrows.
pub struct GuestThreadContext {
    teb: *mut GuestTeb,
    peb: *mut GuestPeb,
    tls_pointer_array: *mut [u64],
    tls_blocks: Vec<(*mut u8, Layout)>,
}

// SAFETY: `GuestThreadContext` has unique ownership of its disjoint heap allocations and
// exposes them strictly through `&self` / `&mut self` (reclaimed solely in `Drop`).
unsafe impl Send for GuestThreadContext {}

fn alloc_aligned_tls_block(raw_data: &[u8], total_len: usize, align: usize) -> (*mut u8, Layout) {
    let layout = Layout::from_size_align(total_len.max(64), align.clamp(MIN_STATIC_TLS_ALIGN, 4096))
        .expect("aligned TLS block layout");
    // SAFETY: `layout.size() >= 64 > 0` and `layout.align()` is a power of two in `[16, 4096]`.
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    if !raw_data.is_empty() {
        // SAFETY: `ptr` points to `layout.size() >= raw_data.len()` freshly allocated writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(raw_data.as_ptr(), ptr, raw_data.len());
        }
    }
    (ptr, layout)
}

impl GuestThreadContext {
    /// Creates a new pinned guest thread context with initialized `self_ptr` (`gs:[0x30]`),
    /// linked `PEB` (`gs:[0x60]`), process/thread IDs (`+0x40/+0x48`), and static TLS slot 0
    /// (`gs:[0x58][0]`) copied from `tls_template` plus `tls_zero_fill` zero bytes.
    pub fn new(
        image_base: u64,
        pid: u64,
        tid: u64,
        tls_template: &[u8],
        tls_zero_fill: usize,
    ) -> Self {
        let single = [StaticTlsTemplate::new(tls_template.to_vec(), tls_zero_fill)];
        Self::new_with_tls_modules(image_base, pid, tid, &single)
    }

    /// Creates a new pinned guest thread context with aligned multi-DLL static TLS slots
    /// (`gs:[0x58][i]`) corresponding 1:1 with `tls_modules` (always allocating at least slot 0).
    pub fn new_with_tls_modules(
        image_base: u64,
        pid: u64,
        tid: u64,
        tls_modules: &[StaticTlsTemplate],
    ) -> Self {
        let mut peb_box = GuestPeb::new_boxed();
        peb_box.image_base_address = image_base;
        let peb = Box::into_raw(peb_box);

        let slot_count = tls_modules.len().max(1);
        let mut tls_blocks = Vec::with_capacity(slot_count);
        let mut tls_ptrs = Vec::with_capacity(slot_count);
        if tls_modules.is_empty() {
            let (ptr, layout) = alloc_aligned_tls_block(&[], 64, MIN_STATIC_TLS_ALIGN);
            tls_ptrs.push(ptr as usize as u64);
            tls_blocks.push((ptr, layout));
        } else {
            for tpl in tls_modules {
                let (ptr, layout) =
                    alloc_aligned_tls_block(&tpl.raw_data, tpl.block_len(), tpl.effective_align());
                tls_ptrs.push(ptr as usize as u64);
                tls_blocks.push((ptr, layout));
            }
        }
        let tls_pointer_array = Box::into_raw(tls_ptrs.into_boxed_slice());

        let teb = Box::into_raw(GuestTeb::new_boxed());
        // SAFETY: `teb` is freshly heap-allocated via `Box::into_raw` and exclusively owned here;
        // `peb` and `tls_pointer_array` are already converted to raw pointers so moving `Self`
        // will never retag them.
        unsafe {
            (*teb).init_self_ptr();
            (*teb).set_peb(peb.cast_const());
            (*teb).set_client_id(pid, tid);
            (*teb).thread_local_storage_pointer =
                tls_pointer_array.cast::<u64>() as usize as u64;
        }

        Self {
            teb,
            peb,
            tls_pointer_array,
            tls_blocks,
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

    /// Returns a mutable reference to the pinned [`GuestPeb`].
    #[inline]
    pub fn peb_mut(&mut self) -> &mut GuestPeb {
        // SAFETY: `self.peb` is exclusively owned by `&mut self`.
        unsafe { &mut *self.peb }
    }

    /// Sets `PEB.ProcessHeap` (`+0x30`) on this context's pinned [`GuestPeb`].
    #[inline]
    pub fn set_process_heap(&mut self, heap: u64) {
        self.peb_mut().set_process_heap(heap);
    }

    /// Sets `PEB.Ldr` (`+0x18`, pointer to `PEB_LDR_DATA`) on this context's pinned [`GuestPeb`].
    #[inline]
    pub fn set_peb_ldr(&mut self, ldr: u64) {
        self.peb_mut().set_peb_ldr(ldr);
    }

    /// Refreshes `TEB.StackBase` (`+0x08`) and `TEB.StackLimit` (`+0x10`) from the calling
    /// thread's real OS stack bounds.
    #[inline]
    pub fn populate_current_thread_stack_bounds(&mut self) {
        self.teb_mut().init_current_thread_stack_bounds();
    }

    /// Returns the linear address of the static TLS pointer array (`gs:[0x58]`).
    #[inline]
    pub fn tls_pointer_array_addr(&self) -> u64 {
        self.tls_pointer_array.cast::<u64>() as usize as u64
    }

    /// Returns the number of per-module static TLS slots in `gs:[0x58]`.
    #[inline]
    pub fn tls_slot_count(&self) -> usize {
        self.tls_blocks.len()
    }

    /// Returns the raw base pointer for static TLS slot `tls_index`, if allocated.
    #[inline]
    pub fn tls_slot_ptr(&self, tls_index: usize) -> Option<*mut u8> {
        self.tls_blocks.get(tls_index).map(|(p, _)| *p)
    }
}

impl Drop for GuestThreadContext {
    fn drop(&mut self) {
        // SAFETY: All pointers originated from `Box::into_raw` or `alloc_zeroed` in
        // `Self::new_with_tls_modules` and are reclaimed exactly once here.
        unsafe {
            drop(Box::from_raw(self.teb));
            drop(Box::from_raw(self.tls_pointer_array));
            for (ptr, layout) in self.tls_blocks.drain(..) {
                dealloc(ptr, layout);
            }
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

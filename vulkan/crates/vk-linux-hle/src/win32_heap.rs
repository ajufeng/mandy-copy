//! Native Linux x86-64 **`extern "win64"`** Win32 process/private heap shims
//! (`GetProcessHeap`, `HeapCreate`, `HeapDestroy`, `HeapAlloc`, `HeapReAlloc`, `HeapFree`,
//! `HeapSize`) backed by a scoped [`HostHeapTable`] inside [`crate::host_state::HleHostState`].
//!
//! Guarantees Win64 16-byte minimum allocation alignment, honors `HEAP_ZERO_MEMORY` and
//! `HEAP_REALLOC_IN_PLACE_ONLY`, and frees every live block cleanly on `HeapDestroy` and
//! `HleHostState::drop`.

#![allow(non_snake_case)]

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr;

use rustc_hash::FxHashMap;

use crate::abi::{
    ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_NOT_ENOUGH_MEMORY, FALSE, TRUE,
    hle_ffi_guard,
};
use crate::host_state::with_active_host;

/// Default synthetic process heap handle returned by [`GetProcessHeap`].
pub const DEFAULT_PROCESS_HEAP_HANDLE: usize = 0x0010_0000;
/// Win32 `HEAP_ZERO_MEMORY` (`0x0000_0008`).
pub const HEAP_ZERO_MEMORY: u32 = 0x0000_0008;
/// Win32 `HEAP_REALLOC_IN_PLACE_ONLY` (`0x0000_0010`).
pub const HEAP_REALLOC_IN_PLACE_ONLY: u32 = 0x0000_0010;
/// Minimum Win64 heap allocation alignment (16 bytes for XMM/SSE2 safety).
const WIN64_HEAP_ALIGN: usize = 16;

struct HeapBlock {
    ptr: *mut u8,
    layout: Layout,
    requested_size: usize,
}

// SAFETY: Every `HeapBlock` owns a disjoint global-allocator allocation freed exclusively
// under `HleHostState::heap` mutex or `Drop`.
unsafe impl Send for HeapBlock {}

struct HeapInstance {
    blocks: FxHashMap<usize, HeapBlock>,
}

impl HeapInstance {
    fn new() -> Self {
        Self {
            blocks: FxHashMap::default(),
        }
    }

    fn alloc_block(&mut self, size: usize, zero: bool) -> Result<*mut u8, u32> {
        let alloc_size = size.max(1);
        let Ok(layout) = Layout::from_size_align(alloc_size, WIN64_HEAP_ALIGN) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        // SAFETY: `layout` has non-zero size and power-of-two 16-byte alignment.
        let raw = unsafe {
            if zero {
                alloc_zeroed(layout)
            } else {
                alloc(layout)
            }
        };
        if raw.is_null() {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        self.blocks.insert(
            raw as usize,
            HeapBlock {
                ptr: raw,
                layout,
                requested_size: size,
            },
        );
        Ok(raw)
    }

    fn free_block(&mut self, addr: usize) -> bool {
        let Some(blk) = self.blocks.remove(&addr) else {
            return false;
        };
        // SAFETY: `blk.ptr` was allocated with `blk.layout` in `alloc_block` and removed above.
        unsafe {
            dealloc(blk.ptr, blk.layout);
        }
        true
    }

    fn realloc_block(&mut self, addr: usize, new_size: usize, flags: u32) -> Result<*mut u8, u32> {
        let Some(old) = self.blocks.get_mut(&addr) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        let zero = (flags & HEAP_ZERO_MEMORY) != 0;
        let in_place_only = (flags & HEAP_REALLOC_IN_PLACE_ONLY) != 0;

        if new_size <= old.layout.size() {
            if zero && new_size > old.requested_size {
                let delta = new_size - old.requested_size;
                // SAFETY: `[old.requested_size..new_size]` lies inside `old.layout.size()`.
                unsafe {
                    ptr::write_bytes(old.ptr.add(old.requested_size), 0, delta);
                }
            }
            old.requested_size = new_size;
            return Ok(old.ptr);
        }
        if in_place_only {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }

        let alloc_size = new_size.max(1);
        let Ok(new_layout) = Layout::from_size_align(alloc_size, WIN64_HEAP_ALIGN) else {
            return Err(ERROR_INVALID_PARAMETER);
        };
        // SAFETY: `new_layout` has non-zero size and 16-byte alignment.
        let new_ptr = unsafe {
            if zero {
                alloc_zeroed(new_layout)
            } else {
                alloc(new_layout)
            }
        };
        if new_ptr.is_null() {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        let copy_len = old.requested_size.min(new_size);
        if copy_len > 0 {
            // SAFETY: Source (`old.ptr`) and destination (`new_ptr`) are disjoint valid buffers.
            unsafe {
                ptr::copy_nonoverlapping(old.ptr, new_ptr, copy_len);
            }
        }
        let old_blk = self.blocks.remove(&addr).expect("checked above");
        // SAFETY: `old_blk.ptr` was allocated with `old_blk.layout` and just copied out.
        unsafe {
            dealloc(old_blk.ptr, old_blk.layout);
        }
        self.blocks.insert(
            new_ptr as usize,
            HeapBlock {
                ptr: new_ptr,
                layout: new_layout,
                requested_size: new_size,
            },
        );
        Ok(new_ptr)
    }

    fn size_of_block(&self, addr: usize) -> Option<usize> {
        self.blocks.get(&addr).map(|b| b.requested_size)
    }

    fn free_all(&mut self) {
        for (_, blk) in self.blocks.drain() {
            // SAFETY: Every tracked block was allocated with `blk.layout`.
            unsafe {
                dealloc(blk.ptr, blk.layout);
            }
        }
    }
}

impl Drop for HeapInstance {
    fn drop(&mut self) {
        self.free_all();
    }
}

/// Host-scoped Win32 heap registry owned by [`crate::host_state::HleHostState`].
pub struct HostHeapTable {
    next_handle: usize,
    heaps: FxHashMap<usize, HeapInstance>,
}

impl HostHeapTable {
    pub(crate) fn new() -> Self {
        let mut heaps = FxHashMap::default();
        heaps.insert(DEFAULT_PROCESS_HEAP_HANDLE, HeapInstance::new());
        Self {
            next_handle: DEFAULT_PROCESS_HEAP_HANDLE + 0x1_0000,
            heaps,
        }
    }

    pub(crate) fn create_heap(&mut self) -> usize {
        let handle = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(0x1_0000);
        if self.next_handle == 0 || self.next_handle == DEFAULT_PROCESS_HEAP_HANDLE {
            self.next_handle = DEFAULT_PROCESS_HEAP_HANDLE + 0x1_0000;
        }
        self.heaps.insert(handle, HeapInstance::new());
        handle
    }

    pub(crate) fn destroy_heap(&mut self, handle: usize) -> bool {
        if handle == DEFAULT_PROCESS_HEAP_HANDLE {
            return false;
        }
        self.heaps.remove(&handle).is_some()
    }

    pub(crate) fn alloc(&mut self, handle: usize, size: usize, zero: bool) -> Result<*mut u8, u32> {
        let Some(heap) = self.heaps.get_mut(&handle) else {
            return Err(ERROR_INVALID_HANDLE);
        };
        heap.alloc_block(size, zero)
    }

    pub(crate) fn realloc(
        &mut self,
        handle: usize,
        addr: usize,
        new_size: usize,
        flags: u32,
    ) -> Result<*mut u8, u32> {
        let Some(heap) = self.heaps.get_mut(&handle) else {
            return Err(ERROR_INVALID_HANDLE);
        };
        heap.realloc_block(addr, new_size, flags)
    }

    pub(crate) fn free(&mut self, handle: usize, addr: usize) -> Result<(), u32> {
        let Some(heap) = self.heaps.get_mut(&handle) else {
            return Err(ERROR_INVALID_HANDLE);
        };
        if heap.free_block(addr) {
            Ok(())
        } else {
            Err(ERROR_INVALID_PARAMETER)
        }
    }

    pub(crate) fn block_size(&self, handle: usize, addr: usize) -> Option<usize> {
        self.heaps.get(&handle)?.size_of_block(addr)
    }
}

/// `kernelbase!GetProcessHeap` (`extern "win64"`).
pub extern "win64" fn GetProcessHeap() -> usize {
    hle_ffi_guard(0, || {
        with_active_host(0, |_| DEFAULT_PROCESS_HEAP_HANDLE)
    })
}

/// `kernelbase!HeapCreate` (`extern "win64"`).
pub extern "win64" fn HeapCreate(
    _fl_options: u32,
    _dw_initial_size: usize,
    _dw_maximum_size: usize,
) -> usize {
    hle_ffi_guard(0, || with_active_host(0, |host| host.heap.lock().create_heap()))
}

/// `kernelbase!HeapDestroy` (`extern "win64"`).
pub extern "win64" fn HeapDestroy(h_heap: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if host.heap.lock().destroy_heap(h_heap) {
                TRUE
            } else {
                host.set_last_error(ERROR_INVALID_HANDLE);
                FALSE
            }
        })
    })
}

/// `kernelbase!HeapAlloc` (`extern "win64"`).
pub extern "win64" fn HeapAlloc(h_heap: usize, dw_flags: u32, dw_bytes: usize) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        with_active_host(ptr::null_mut(), |host| {
            let zero = (dw_flags & HEAP_ZERO_MEMORY) != 0;
            match host.heap.lock().alloc(h_heap, dw_bytes, zero) {
                Ok(p) => p.cast::<c_void>(),
                Err(code) => {
                    host.set_last_error(code);
                    ptr::null_mut()
                }
            }
        })
    })
}

/// `kernelbase!HeapReAlloc` (`extern "win64"`).
///
/// # Safety
/// `lp_mem` must be a live allocation previously returned by [`HeapAlloc`] / [`HeapReAlloc`] on
/// `h_heap`, or null (which allocates a fresh block).
pub unsafe extern "win64" fn HeapReAlloc(
    h_heap: usize,
    dw_flags: u32,
    lp_mem: *mut c_void,
    dw_bytes: usize,
) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        with_active_host(ptr::null_mut(), |host| {
            if lp_mem.is_null() {
                let zero = (dw_flags & HEAP_ZERO_MEMORY) != 0;
                return match host.heap.lock().alloc(h_heap, dw_bytes, zero) {
                    Ok(p) => p.cast::<c_void>(),
                    Err(code) => {
                        host.set_last_error(code);
                        ptr::null_mut()
                    }
                };
            }
            match host
                .heap
                .lock()
                .realloc(h_heap, lp_mem as usize, dw_bytes, dw_flags)
            {
                Ok(p) => p.cast::<c_void>(),
                Err(code) => {
                    host.set_last_error(code);
                    ptr::null_mut()
                }
            }
        })
    })
}

/// `kernelbase!HeapFree` (`extern "win64"`).
///
/// # Safety
/// `lp_mem` must be null or a live allocation previously returned by [`HeapAlloc`] / [`HeapReAlloc`]
/// on `h_heap` with no remaining references.
pub unsafe extern "win64" fn HeapFree(
    h_heap: usize,
    _dw_flags: u32,
    lp_mem: *mut c_void,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            if lp_mem.is_null() {
                return TRUE;
            }
            match host.heap.lock().free(h_heap, lp_mem as usize) {
                Ok(()) => TRUE,
                Err(code) => {
                    host.set_last_error(code);
                    FALSE
                }
            }
        })
    })
}

/// `kernelbase!HeapSize` (`extern "win64"`): returns the requested byte size or `usize::MAX` on error.
///
/// # Safety
/// `lp_mem` must be a live pointer previously allocated from `h_heap`.
pub unsafe extern "win64" fn HeapSize(
    h_heap: usize,
    _dw_flags: u32,
    lp_mem: *const c_void,
) -> usize {
    hle_ffi_guard(usize::MAX, || {
        with_active_host(usize::MAX, |host| {
            if lp_mem.is_null() {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return usize::MAX;
            }
            match host.heap.lock().block_size(h_heap, lp_mem as usize) {
                Some(sz) => sz,
                None => {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    usize::MAX
                }
            }
        })
    })
}

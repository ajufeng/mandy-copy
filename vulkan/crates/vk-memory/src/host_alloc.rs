//! Non-reallocating private host heap (`HostBox<T>` and fixed-capacity `HostVec<T>`).
//!
//! Level 6 structures (`VaRadixTable`, `FrameWatchTable`, `AtomicDirtyBitset`) live on a
//! dedicated private Win32 heap (`HeapCreate` / `HeapAlloc` / `HeapFree`) on Windows —
//! completely isolated from the process default heap so VEH handlers never contend with
//! `XMemAlloc` / `_aligned_malloc` — and use aligned `std::alloc` on non-Windows targets.
//! Neither `HostBox<T>` nor `HostVec<T>` ever reallocates once allocated, eliminating
//! concurrent UAF hazards for lock-free VEH readers.

use std::alloc::Layout;
use std::marker::PhantomData;
use std::mem::{MaybeUninit, align_of, size_of};
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU16, AtomicU32, AtomicU64};

use crate::error::MemoryError;

/// Marker trait for types for which an all-zero bit pattern is a valid value.
///
/// # Safety
/// Implementors must guarantee that a byte pattern of all zeros is a valid,
/// initialized instance of `Self`.
pub unsafe trait Zeroable {}

// SAFETY: Zero bytes represent 0 / null for all primitive integer and atomic types below.
unsafe impl Zeroable for u8 {}
// SAFETY: Zero bytes represent 0.
unsafe impl Zeroable for u16 {}
// SAFETY: Zero bytes represent 0.
unsafe impl Zeroable for u32 {}
// SAFETY: Zero bytes represent 0.
unsafe impl Zeroable for u64 {}
// SAFETY: Zero bytes represent 0.
unsafe impl Zeroable for usize {}
// SAFETY: Zero bytes represent AtomicU8(0).
unsafe impl Zeroable for AtomicU8 {}
// SAFETY: Zero bytes represent AtomicU16(0).
unsafe impl Zeroable for AtomicU16 {}
// SAFETY: Zero bytes represent AtomicU32(0).
unsafe impl Zeroable for AtomicU32 {}
// SAFETY: Zero bytes represent AtomicU64(0).
unsafe impl Zeroable for AtomicU64 {}
// SAFETY: Zero bytes represent a null AtomicPtr.
unsafe impl<T> Zeroable for AtomicPtr<T> {}
// SAFETY: An array of Zeroable elements is valid when all bytes are zero.
unsafe impl<T: Zeroable, const N: usize> Zeroable for [T; N] {}

#[cfg(windows)]
mod heap_backend {
    use std::alloc::Layout;
    use std::ptr::NonNull;
    use std::sync::OnceLock;

    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Memory::{HEAP_ZERO_MEMORY, HeapAlloc, HeapCreate, HeapFree};

    struct PrivateHeap(HANDLE);

    // SAFETY: Win32 heap handles created without `HEAP_NO_SERIALIZE` are thread-safe.
    unsafe impl Send for PrivateHeap {}
    // SAFETY: Win32 heap handles created without `HEAP_NO_SERIALIZE` are thread-safe.
    unsafe impl Sync for PrivateHeap {}

    static PRIVATE_HEAP: OnceLock<PrivateHeap> = OnceLock::new();

    fn get_heap() -> Option<HANDLE> {
        let heap = PRIVATE_HEAP.get_or_init(|| {
            // SAFETY: `HeapCreate(0, 0, 0)` creates a serialized, growable private heap
            // completely separate from the process default heap.
            let handle = unsafe { HeapCreate(0, 0, 0) };
            PrivateHeap(handle)
        });
        if heap.0.is_null() {
            None
        } else {
            Some(heap.0)
        }
    }

    /// Allocates aligned memory from the private Win32 heap.
    /// Stores the raw base pointer immediately before the returned aligned pointer so
    /// arbitrary alignments (`> 16`) are supported safely.
    pub fn alloc_raw(layout: Layout, zeroed: bool) -> Option<NonNull<u8>> {
        if layout.size() == 0 {
            return NonNull::new(core::ptr::without_provenance_mut(layout.align()));
        }
        let heap = get_heap()?;
        let align = layout.align().max(core::mem::align_of::<*mut u8>());
        let header = core::mem::size_of::<*mut u8>();
        let total = layout.size().checked_add(align)?.checked_add(header)?;
        let flags = if zeroed { HEAP_ZERO_MEMORY } else { 0 };
        // SAFETY: `heap` is a valid private Win32 heap handle and `total > 0`.
        let raw = unsafe { HeapAlloc(heap, flags, total) as *mut u8 };
        if raw.is_null() {
            return None;
        }
        let raw_addr = raw as usize;
        let aligned_addr = (raw_addr + header + (align - 1)) & !(align - 1);
        // SAFETY: `aligned_addr - raw_addr` is strictly within `[header, header + align)`,
        // so `raw.add(offset)` preserves Strict Provenance from `HeapAlloc`.
        let aligned = unsafe { raw.add(aligned_addr - raw_addr) };
        // SAFETY: `aligned_addr >= raw_addr + size_of::<*mut u8>()` and lies strictly
        // inside the allocated block `[raw, raw + total)`.
        unsafe {
            (aligned.sub(header) as *mut *mut u8).write_unaligned(raw);
        }
        NonNull::new(aligned)
    }

    /// Frees memory previously allocated by [`alloc_raw`].
    ///
    /// # Safety
    /// `ptr` must have been returned by [`alloc_raw`] with the exact same `layout` and
    /// must not have been freed already.
    pub unsafe fn dealloc_raw(ptr: NonNull<u8>, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        let Some(heap) = get_heap() else {
            return;
        };
        let header = core::mem::size_of::<*mut u8>();
        // SAFETY: `alloc_raw` stored the original `HeapAlloc` pointer immediately before `ptr`.
        let raw = unsafe { (ptr.as_ptr().sub(header) as *const *mut u8).read_unaligned() };
        // SAFETY: `raw` was returned by `HeapAlloc(heap, ...)` and is freed exactly once.
        unsafe {
            let _ = HeapFree(heap, 0, raw as *const core::ffi::c_void);
        }
    }
}

#[cfg(not(windows))]
mod heap_backend {
    use std::alloc::{Layout, alloc, alloc_zeroed, dealloc};
    use std::ptr::NonNull;

    /// Allocates aligned memory using `std::alloc` on non-Windows platforms.
    pub fn alloc_raw(layout: Layout, zeroed: bool) -> Option<NonNull<u8>> {
        if layout.size() == 0 {
            return NonNull::new(core::ptr::without_provenance_mut(layout.align()));
        }
        // SAFETY: `layout.size() > 0` and `layout` is a valid `Layout`.
        let ptr = unsafe {
            if zeroed {
                alloc_zeroed(layout)
            } else {
                alloc(layout)
            }
        };
        NonNull::new(ptr)
    }

    /// Frees memory previously allocated by [`alloc_raw`].
    ///
    /// # Safety
    /// `ptr` must have been returned by [`alloc_raw`] with the exact same `layout` and
    /// must not have been freed already.
    pub unsafe fn dealloc_raw(ptr: NonNull<u8>, layout: Layout) {
        if layout.size() == 0 {
            return;
        }
        // SAFETY: Precondition guarantees `ptr` was allocated with `layout`.
        unsafe {
            dealloc(ptr.as_ptr(), layout);
        }
    }
}

// ============================================================================
// HostBox<T>
// ============================================================================

/// Owned smart pointer allocated on the private non-process host heap.
/// Never reallocates or moves the pointee in memory.
pub struct HostBox<T> {
    ptr: NonNull<T>,
    _marker: PhantomData<T>,
}

// SAFETY: `HostBox<T>` owns a unique `T`, matching `Box<T>`'s `Send` semantics.
unsafe impl<T: Send> Send for HostBox<T> {}
// SAFETY: Sharing `&HostBox<T>` exposes `&T`, matching `Box<T>`'s `Sync` semantics.
unsafe impl<T: Sync> Sync for HostBox<T> {}

/// Unwind guard that frees raw host heap memory unless explicitly disarmed.
struct RawDeallocGuard {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl Drop for RawDeallocGuard {
    fn drop(&mut self) {
        // SAFETY: Guard owns `self.ptr` allocated with `self.layout` until disarmed via `forget`.
        unsafe {
            heap_backend::dealloc_raw(self.ptr, self.layout);
        }
    }
}

impl<T> HostBox<T> {
    /// Allocates `value` on the private host heap.
    pub fn try_new(value: T) -> Result<Self, MemoryError> {
        let layout = Layout::new::<T>();
        let raw = heap_backend::alloc_raw(layout, false)
            .ok_or(MemoryError::OutOfMemory("HostBox::try_new"))?;
        let ptr = raw.cast::<T>();
        // SAFETY: `ptr` is properly aligned and points to `size_of::<T>()` allocated bytes.
        unsafe {
            ptr.as_ptr().write(value);
        }
        Ok(Self {
            ptr,
            _marker: PhantomData,
        })
    }

    /// Allocates a zero-initialized `T` directly on the private host heap (zero stack usage).
    pub fn try_new_zeroed() -> Result<Self, MemoryError>
    where
        T: Zeroable,
    {
        let layout = Layout::new::<T>();
        let raw = heap_backend::alloc_raw(layout, true)
            .ok_or(MemoryError::OutOfMemory("HostBox::try_new_zeroed"))?;
        Ok(Self {
            ptr: raw.cast::<T>(),
            _marker: PhantomData,
        })
    }

    /// Allocates space for `T`, initializes it via `init`, and returns `HostBox<T>`.
    /// Useful for large structs/arrays without constructing them on the stack.
    ///
    /// If `init` panics, the allocated backing buffer is freed automatically without leaking.
    ///
    /// # Safety
    /// If `init` returns normally, it MUST have fully initialized `*slot` to a valid `T`.
    pub unsafe fn try_new_with<F>(init: F) -> Result<Self, MemoryError>
    where
        F: FnOnce(&mut MaybeUninit<T>),
    {
        let layout = Layout::new::<T>();
        let raw = heap_backend::alloc_raw(layout, false)
            .ok_or(MemoryError::OutOfMemory("HostBox::try_new_with"))?;
        let guard = RawDeallocGuard { ptr: raw, layout };
        let ptr = raw.cast::<T>();
        // SAFETY: `ptr` is valid, properly aligned, and exclusively owned while initializing.
        let uninit_ref = unsafe { &mut *(ptr.as_ptr() as *mut MaybeUninit<T>) };
        init(uninit_ref);
        core::mem::forget(guard);
        Ok(Self {
            ptr,
            _marker: PhantomData,
        })
    }

    /// Consumes the `HostBox`, returning the raw pointer without running `Drop`.
    #[inline]
    pub fn into_raw(this: Self) -> *mut T {
        let ptr = this.ptr.as_ptr();
        core::mem::forget(this);
        ptr
    }

    /// Reconstructs a `HostBox<T>` from a raw pointer previously returned by [`HostBox::into_raw`].
    ///
    /// # Safety
    /// `ptr` must be non-null, obtained from [`HostBox::into_raw`] for the exact type `T`,
    /// and not currently aliased or previously freed.
    #[inline]
    pub unsafe fn from_raw(ptr: *mut T) -> Self {
        debug_assert!(!ptr.is_null());
        Self {
            // SAFETY: Precondition guarantees `ptr` is non-null.
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            _marker: PhantomData,
        }
    }

    /// Returns the raw pointer to the contained value.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }
}

impl<T> Deref for HostBox<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: `self.ptr` points to a live, initialized `T` for the lifetime of `self`.
        unsafe { self.ptr.as_ref() }
    }
}

impl<T> DerefMut for HostBox<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: `&mut self` guarantees exclusive access to the live `T`.
        unsafe { self.ptr.as_mut() }
    }
}

impl<T> Drop for HostBox<T> {
    fn drop(&mut self) {
        let layout = Layout::new::<T>();
        let _guard = RawDeallocGuard {
            ptr: self.ptr.cast::<u8>(),
            layout,
        };
        // SAFETY: `self.ptr` holds an initialized `T` owned solely by `self`. `_guard`
        // ensures `dealloc_raw` still runs even if `drop_in_place` panics.
        unsafe {
            ptr::drop_in_place(self.ptr.as_ptr());
        }
    }
}

// ============================================================================
// Fixed-Capacity Non-Reallocating HostVec<T>
// ============================================================================

/// Fixed-capacity vector backed by the private host heap.
///
/// Once allocated, `HostVec<T>` **NEVER reallocates** its backing buffer, ensuring stable
/// addresses for concurrent lock-free readers (such as Level 6 VEH handlers).
pub struct HostVec<T> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
    _marker: PhantomData<T>,
}

// SAFETY: `HostVec<T>` uniquely owns its elements, matching `Vec<T>`'s `Send` semantics.
unsafe impl<T: Send> Send for HostVec<T> {}
// SAFETY: Sharing `&HostVec<T>` exposes `&[T]`, matching `Vec<T>`'s `Sync` semantics.
unsafe impl<T: Sync> Sync for HostVec<T> {}

impl<T> HostVec<T> {
    fn array_layout(cap: usize) -> Result<Layout, MemoryError> {
        let bytes = size_of::<T>()
            .checked_mul(cap)
            .ok_or(MemoryError::OutOfMemory("HostVec layout size overflow"))?;
        Layout::from_size_align(bytes, align_of::<T>())
            .map_err(|_| MemoryError::OutOfMemory("HostVec invalid layout"))
    }

    /// Allocates an empty `HostVec<T>` with fixed capacity `cap`.
    pub fn try_with_capacity(cap: usize) -> Result<Self, MemoryError> {
        let layout = Self::array_layout(cap)?;
        let raw = heap_backend::alloc_raw(layout, false)
            .ok_or(MemoryError::OutOfMemory("HostVec::try_with_capacity"))?;
        Ok(Self {
            ptr: raw.cast::<T>(),
            len: 0,
            cap,
            _marker: PhantomData,
        })
    }

    /// Allocates a `HostVec<T>` of length and capacity `len` initialized to all zeros.
    pub fn try_new_zeroed(len: usize) -> Result<Self, MemoryError>
    where
        T: Zeroable,
    {
        let layout = Self::array_layout(len)?;
        let raw = heap_backend::alloc_raw(layout, true)
            .ok_or(MemoryError::OutOfMemory("HostVec::try_new_zeroed"))?;
        Ok(Self {
            ptr: raw.cast::<T>(),
            len,
            cap: len,
            _marker: PhantomData,
        })
    }

    /// Pushes `value` if `len < cap`. Never reallocates; returns `Err(value)` when full.
    #[inline]
    pub fn try_push(&mut self, value: T) -> Result<(), T> {
        if self.len >= self.cap {
            return Err(value);
        }
        // SAFETY: `self.len < self.cap`, so `self.ptr.add(self.len)` is within the
        // allocated buffer and currently uninitialized.
        unsafe {
            self.ptr.as_ptr().add(self.len).write(value);
        }
        self.len += 1;
        Ok(())
    }

    /// Pops the last element if non-empty.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: Element at `self.len` was initialized and is moved out once.
        Some(unsafe { self.ptr.as_ptr().add(self.len).read() })
    }

    /// Returns the number of initialized elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `self.len() == 0`.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the immutable fixed capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns the raw base pointer (stable for the entire lifetime of `self`).
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    /// Returns the initialized elements as a shared slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `self.ptr` is non-null, aligned, and `0..self.len` elements are initialized.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Returns the initialized elements as a mutable slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `&mut self` grants exclusive access to the `0..self.len` initialized elements.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Deref for HostVec<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> DerefMut for HostVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T> Drop for HostVec<T> {
    fn drop(&mut self) {
        let _guard = Self::array_layout(self.cap).ok().map(|layout| RawDeallocGuard {
            ptr: self.ptr.cast::<u8>(),
            layout,
        });
        if self.len > 0 {
            // SAFETY: `0..self.len` elements are initialized and exclusively owned by `self`.
            // `_guard` ensures `dealloc_raw` still runs even if an element's `Drop` panics.
            unsafe {
                let slice_ptr = ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), self.len);
                ptr::drop_in_place(slice_ptr);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn host_box_runs_drop_and_preserves_address() {
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let b = HostBox::try_new(DropCounter(Arc::clone(&drops))).unwrap();
            assert!(!b.as_ptr().is_null());
            assert_eq!(drops.load(Ordering::SeqCst), 0);
        }
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn host_box_high_alignment_and_zeroed_array() {
        #[repr(align(64))]
        struct Aligned64([u64; 8]);
        // SAFETY: All-zero bytes represent `[0u64; 8]`.
        unsafe impl Zeroable for Aligned64 {}

        let b = HostBox::<Aligned64>::try_new_zeroed().unwrap();
        assert_eq!((b.as_ptr() as usize) % 64, 0);
        assert_eq!(b.0, [0u64; 8]);
    }

    #[test]
    fn host_vec_never_reallocates_and_drops_exact_count() {
        let drops = Arc::new(AtomicUsize::new(0));
        {
            let mut v = HostVec::try_with_capacity(3).unwrap();
            let base = v.as_ptr();
            assert!(v.try_push(DropCounter(Arc::clone(&drops))).is_ok());
            assert!(v.try_push(DropCounter(Arc::clone(&drops))).is_ok());
            assert!(v.try_push(DropCounter(Arc::clone(&drops))).is_ok());
            assert_eq!(v.as_ptr(), base);
            // Pushing past fixed capacity returns Err without reallocating.
            let overflow = v.try_push(DropCounter(Arc::clone(&drops)));
            assert!(overflow.is_err());
            drop(overflow);
            assert_eq!(drops.load(Ordering::SeqCst), 1);
            assert_eq!(v.as_ptr(), base);
            assert_eq!(v.len(), 3);
        }
        assert_eq!(drops.load(Ordering::SeqCst), 4);
    }
}

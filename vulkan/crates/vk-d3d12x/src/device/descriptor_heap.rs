//! `DeviceX` descriptor heap creation and handle increment sizing (slots 14–15).
//!
//! Supports three Xbox console descriptor-heap backing paths in priority order:
//! 1. **Console-extended 32-byte desc** (`+0x10` title VA, `+0x18` byte size) when opted in via
//!    [`crate::DeviceState::set_console_extended_descriptor_heap`] and validated against mapped
//!    guest memory.
//! 2. **Title-exported `__XMemAllocationHooks__`** (`XMEM_ALLOCATION_HOOKS`) when installed on
//!    [`crate::DeviceState`], invoking `alloc(byte_size, XMEM_DESCRIPTOR_HEAP_ATTRIBUTES)` so
//!    `GetCPUDescriptorHandleForHeapStart` / `GetGPUDescriptorHandleForHeapStart` return the exact
//!    title-managed unified address expected by Xbox titles.
//! 3. **Fallback aligned host buffer** (`OwnedAlignedBuffer::alloc_zeroed`) for standalone PC/test
//!    callers.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::com::{ComObject, hand_out_com};
use crate::d3d12_trace;
use crate::device::DeviceXObject;
use crate::ffi::{checked_ref, ffi_guard};
use crate::objects::{HEAP_VTABLE, HeapXInner, OwnedAlignedBuffer, descriptor_increment_size};
use crate::types::{
    D3d12DescriptorHeapDesc, E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, Guid, HResult, S_OK,
};

/// Xbox GDK `XMemAlloc` attributes passed by `D3D12` when allocating descriptor heap backing
/// memory through `__XMemAllocationHooks__` (`allocator_id = 0x80` in bits `16..23`,
/// `object_type = 4` in bits `0..13`).
pub const XMEM_DESCRIPTOR_HEAP_ATTRIBUTES: u64 = (0x80u64 << 16) | 4u64;

/// Slot 14: `CreateDescriptorHeap`.
pub(crate) unsafe extern "win64" fn dev_create_descriptor_heap(
    this: *mut DeviceXObject,
    p_desc: *const D3d12DescriptorHeapDesc,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(&desc)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(p_desc) })
        else {
            return E_INVALIDARG;
        };
        let stride_bytes = descriptor_increment_size(desc.heap_type);
        if stride_bytes == 0 {
            return E_INVALIDARG;
        }
        let Some(expected_bytes_u64) =
            u64::from(desc.num_descriptors).checked_mul(u64::from(stride_bytes))
        else {
            return E_OUTOFMEMORY;
        };
        let state = Arc::clone(&dev.inner.state);

        // Path 1: 32-byte Xbox console-extended descriptor tail (`+0x10` title VA, `+0x18` size).
        let mut console_va_opt: Option<(u64, u64)> = None;
        if state
            .console_extended_descriptor_heap
            .load(Ordering::Acquire)
            && desc.heap_type <= 3
            && (desc.flags & !1) == 0
            && expected_bytes_u64 > 0
        {
            let tail = (p_desc as *const u8).wrapping_add(16);
            // SAFETY: `console_extended_descriptor_heap` opts into the 32-byte Xbox console
            // `CreateDescriptorHeap` ABI, so `[p_desc + 16..p_desc + 32)` is valid caller memory.
            let (cand_va, cand_size) = unsafe {
                (
                    tail.cast::<u64>().read_unaligned(),
                    tail.add(8).cast::<u64>().read_unaligned(),
                )
            };
            if cand_size == expected_bytes_u64
                && state.is_valid_console_heap_va(cand_va, cand_size)
            {
                console_va_opt = Some((cand_va, cand_size));
            }
        }

        let mut from_xmem_hooks = false;
        let (start_va, alloc_len, backing) = if let Some((va, len)) = console_va_opt {
            (va, len, None)
        } else if expected_bytes_u64 > 0
            && let Ok(req_bytes) = usize::try_from(expected_bytes_u64)
            && let Some(hook_va) = state.alloc_via_xmem_hooks(req_bytes, XMEM_DESCRIPTOR_HEAP_ATTRIBUTES)
        {
            from_xmem_hooks = true;
            (hook_va, expected_bytes_u64, None)
        } else {
            let Some(total_bytes) = usize::try_from(expected_bytes_u64)
                .ok()
                .map(|n| n.max(stride_bytes as usize))
            else {
                return E_OUTOFMEMORY;
            };
            let Some(owned) = OwnedAlignedBuffer::alloc_zeroed(total_bytes, 64) else {
                return E_OUTOFMEMORY;
            };
            let va = owned.va();
            let len = owned.len() as u64;
            (va, len, Some(owned))
        };

        let kind_label = if console_va_opt.is_some() {
            "console-ext"
        } else if from_xmem_hooks {
            "xmem-hooks"
        } else {
            "host-alloc"
        };
        d3d12_trace!(
            "CreateDescriptorHeap type={} num={} flags={:#x} bytes={} -> {} start_va={:#x}",
            desc.heap_type,
            desc.num_descriptors,
            desc.flags,
            alloc_len,
            kind_label,
            start_va
        );

        state.register_descriptor_heap_range(start_va, alloc_len, desc.heap_type, desc.flags);
        let id = state.alloc_heap_id();
        let inner = HeapXInner {
            device: Arc::clone(&state),
            id,
            desc,
            stride_bytes,
            start_va,
            from_xmem_hooks,
            _backing: backing,
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        let hr = unsafe { hand_out_com(ComObject::new_boxed(&HEAP_VTABLE, inner), riid, ppv_out) };
        if hr != S_OK {
            d3d12_trace!("CreateDescriptorHeap failed hr={:#010x}", hr as u32);
        }
        hr
    })
}

/// Slot 15: `GetDescriptorHandleIncrementSize` (**32 B** CBV/SRV/UAV, **16 B** Sampler).
pub(crate) unsafe extern "win64" fn dev_get_descriptor_increment_size(
    _this: *mut DeviceXObject,
    heap_type: u32,
) -> u32 {
    ffi_guard(0, || {
        let sz = descriptor_increment_size(heap_type);
        d3d12_trace!("GetDescriptorHandleIncrementSize(type={heap_type}) -> {sz}");
        sz
    })
}

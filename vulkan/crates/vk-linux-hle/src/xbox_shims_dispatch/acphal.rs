//! Native Linux x86-64 **`extern "win64"`** `AcpHal.dll` shim:
//! - `AcpHalCreate` (6-slot `IAcpHal` vtable: `Connect`, `Disconnect`, `SubmitCommand`,
//!   `PopMessage`, `GetNumMessages`, `Release`)
//! - `AcpHalAllocateShapeContexts` / `AcpHalReleaseShapeContexts`
//! - `ApuCreateHeap` / `ApuAlloc` / `ApuFree` / `ApuIsVirtualAddressValid` /
//!   `ApuMapVirtualAddress` / `ApuMapApuAddress`

#![allow(non_snake_case)]

use std::alloc::{Layout, alloc_zeroed};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use parking_lot::Mutex;
use vk_d3d12x::{
    E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, E_POINTER, HResult, RawVtable, S_OK, VtableSlot,
};

use crate::abi::{FALSE, TRUE, checked_ref, hle_ffi_guard};
pub use crate::xbox_shims_dispatch::acphal_heap::{
    APU_BASE_ADDRESS, AcpMessage, ApuAddress, ShapeContexts,
};
use crate::xbox_shims_dispatch::acphal_heap::{
    APU_DEFAULT_HEAP_SIZE, ApuRegion, OwnedShapeBuffer, align_apu_region, current_host_key,
    with_acp_state,
};
pub use crate::xbox_shims_dispatch::acphal_xma::{
    ACP_CMD_ADVANCE_XMA_READ, ACP_CMD_DISABLE_XMA, ACP_CMD_DISABLE_XMAS, ACP_CMD_ENABLE_XMA,
    ACP_CMD_ENABLE_XMAS,
};
use crate::xbox_shims_dispatch::acphal_xma::handle_xma_command;

/// `APU_E_ALREADY_ALLOCATED` (`0x8ACA_0001`): returned on duplicate `ApuCreateHeap`.
pub const APU_E_ALREADY_ALLOCATED: HResult = 0x8ACA_0001u32 as i32;

/// 128 samples per audio frame at 48 kHz = 375 audio frames/second.
const AUDIO_FRAMES_PER_SECOND: u64 = 375;

/// ACP command opcodes (`runtime/shims/acphal.cpp:331-338`).
pub const ACP_CMD_LOAD_FLOWGRAPH: u32 = 1;
pub const ACP_CMD_REGISTER_MESSAGES: u32 = 2;
pub const ACP_CMD_UNREGISTER_MESSAGES: u32 = 3;

/// ACP message mask bits (`runtime/shims/acphal.cpp:340-342`).
pub const ACP_MSG_FLOWGRAPH_COMPLETED: u32 = 0x02;
pub const ACP_MSG_COMMAND_COMPLETED: u32 = 0x10;
pub const ACP_MSG_DISCONNECTED: u32 = 0x80;

const SHAPE_SRC_STRIDE: usize = 32;
const SHAPE_EQCOMP_STRIDE: usize = 352;
const SHAPE_FILTVOL_STRIDE: usize = 32;
const SHAPE_DMA_STRIDE: usize = 16;
const SHAPE_XMA_STRIDE: usize = 64;
const SHAPE_PCM_STRIDE: usize = 32;

/// Vtable type for `IAcpHal` (6 slots).
pub type AcpHalVtable = RawVtable<6>;

struct AcpHalInner {
    host_key: usize,
    connected: bool,
    mask: u32,
    messages: VecDeque<AcpMessage>,
    capacity: usize,
    dropped: u32,
    since: Instant,
}

impl AcpHalInner {
    fn elapsed_usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn audio_frame(&self) -> u32 {
        ((self.elapsed_usec().saturating_mul(AUDIO_FRAMES_PER_SECOND)) / 1_000_000) as u32
    }

    fn post(&mut self, kind: u32, payload: &[u8]) {
        if (self.mask & kind) == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        let mut data = [0u8; 16];
        let copy_len = payload.len().min(data.len());
        data[..copy_len].copy_from_slice(&payload[..copy_len]);
        self.messages.push_back(AcpMessage {
            kind,
            dropped: self.dropped,
            usec: self.elapsed_usec() as u32,
            data,
        });
        self.dropped = 0;
    }
}

/// Guest-visible `IAcpHal` COM-like object (`vtable` at `+0x00`).
#[repr(C)]
pub struct AcpHalObject {
    pub vtable: *const AcpHalVtable,
    inner: Mutex<AcpHalInner>,
}

unsafe extern "win64" fn acp_connect(
    this: *mut AcpHalObject,
    commands: u32,
    messages: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if commands == 0 {
            return E_INVALIDARG;
        }
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let mut st = obj.inner.lock();
        st.connected = true;
        st.capacity = messages as usize;
        S_OK
    })
}

unsafe extern "win64" fn acp_disconnect(this: *mut AcpHalObject) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let mut st = obj.inner.lock();
        if !st.connected {
            return E_FAIL;
        }
        st.post(ACP_MSG_DISCONNECTED, &[]);
        st.connected = false;
        S_OK
    })
}

unsafe extern "win64" fn acp_submit_command(
    this: *mut AcpHalObject,
    cmd: u32,
    id: u64,
    _frame: u32,
    config: *const c_void,
    notification: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let read_word = |index: usize| -> u32 {
            if config.is_null() {
                return 0;
            }
            let mut bytes = [0u8; 4];
            // SAFETY: Caller supplies readable command config payload for command opcodes that read it.
            unsafe {
                ptr::copy_nonoverlapping(
                    config.cast::<u8>().add(index * 4),
                    bytes.as_mut_ptr(),
                    4,
                );
            }
            u32::from_le_bytes(bytes)
        };

        let host_key = {
            let mut st = obj.inner.lock();
            match cmd {
                ACP_CMD_REGISTER_MESSAGES => st.mask |= read_word(0),
                ACP_CMD_UNREGISTER_MESSAGES => st.mask &= !read_word(0),
                ACP_CMD_LOAD_FLOWGRAPH => {
                    let payload = read_word(1).to_le_bytes();
                    st.post(ACP_MSG_FLOWGRAPH_COMPLETED, &payload);
                }
                _ => {}
            }
            if id != 0 {
                let mut done = [0u8; 16];
                done[0..4].copy_from_slice(&cmd.to_le_bytes());
                done[4..12].copy_from_slice(&id.to_le_bytes());
                done[12..16].copy_from_slice(&st.audio_frame().to_le_bytes());
                st.post(ACP_MSG_COMMAND_COMPLETED, &done);
            }
            st.host_key
        };

        if matches!(
            cmd,
            ACP_CMD_ENABLE_XMA
                | ACP_CMD_ENABLE_XMAS
                | ACP_CMD_DISABLE_XMA
                | ACP_CMD_DISABLE_XMAS
                | ACP_CMD_ADVANCE_XMA_READ
        ) {
            let _ = with_acp_state(Some(host_key), |acp| {
                handle_xma_command(acp, cmd, read_word);
            });
        }

        if notification != 0 {
            let _ = with_acp_state(Some(host_key), |acp| {
                if let Some(word_ptr) = acp.apu_span(notification, 4) {
                    if (word_ptr as usize).is_multiple_of(4) {
                        // SAFETY: `word_ptr` is 4-byte aligned and points to 4 writable bytes
                        // inside the owned APU heap.
                        let atomic = unsafe { &*word_ptr.cast::<AtomicU32>() };
                        atomic.store(1, Ordering::Release);
                    } else {
                        let one = 1u32.to_le_bytes();
                        // SAFETY: `word_ptr` points to 4 writable bytes inside the owned APU heap.
                        unsafe {
                            for (i, &b) in one.iter().enumerate() {
                                ptr::write_volatile(word_ptr.add(i), b);
                            }
                        }
                    }
                }
            });
        }
        S_OK
    })
}

unsafe extern "win64" fn acp_pop_message(this: *mut AcpHalObject, out: *mut c_void) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let Some(msg) = obj.inner.lock().messages.pop_front() else {
            return 0;
        };
        if !out.is_null() {
            // SAFETY: Caller supplies at least 28 writable bytes at `out`.
            unsafe {
                ptr::copy_nonoverlapping(
                    std::ptr::from_ref(&msg).cast::<u8>(),
                    out.cast::<u8>(),
                    size_of::<AcpMessage>(),
                );
            }
        }
        1
    })
}

unsafe extern "win64" fn acp_get_num_messages(this: *mut AcpHalObject) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned.
        unsafe { checked_ref(this) }.map_or(0, |o| o.inner.lock().messages.len() as u32)
    })
}

unsafe extern "win64" fn acp_release(this: *mut AcpHalObject) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if this.is_null() || !this.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Allocated by `Box::into_raw` in `AcpHalCreate`; caller transfers ownership here.
        unsafe {
            drop(Box::from_raw(this));
        }
        S_OK
    })
}

/// Static 6-slot vtable for [`AcpHalObject`].
pub static ACP_HAL_VTABLE: AcpHalVtable = RawVtable([
    acp_connect as VtableSlot,
    acp_disconnect as VtableSlot,
    acp_submit_command as VtableSlot,
    acp_pop_message as VtableSlot,
    acp_get_num_messages as VtableSlot,
    acp_release as VtableSlot,
]);

/// `AcpHal!AcpHalCreate` (`extern "win64"`).
///
/// # Safety
/// `pp_acp_hal` must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn AcpHalCreate(pp_acp_hal: *mut *mut c_void) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if pp_acp_hal.is_null() {
            return E_POINTER;
        }
        if !pp_acp_hal.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: `pp_acp_hal` verified non-null and aligned; pre-zero out-pointer before work.
        unsafe { pp_acp_hal.write(ptr::null_mut()) };
        let (host_key, _) = current_host_key();
        let obj = Box::new(AcpHalObject {
            vtable: &ACP_HAL_VTABLE,
            inner: Mutex::new(AcpHalInner {
                host_key,
                connected: false,
                mask: 0,
                messages: VecDeque::new(),
                capacity: 0,
                dropped: 0,
                since: Instant::now(),
            }),
        });
        // SAFETY: `pp_acp_hal` verified non-null and aligned.
        unsafe { pp_acp_hal.write(Box::into_raw(obj).cast::<c_void>()) };
        S_OK
    })
}

/// `AcpHal!AcpHalAllocateShapeContexts` (`extern "win64"`).
///
/// # Safety
/// `p_ctx` must point to a readable and writable 96-byte [`ShapeContexts`].
pub unsafe extern "win64" fn AcpHalAllocateShapeContexts(p_ctx: *mut ShapeContexts) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if p_ctx.is_null() {
            return E_POINTER;
        }
        // SAFETY: `p_ctx` is non-null; `read_unaligned` safely reads 96-byte `ShapeContexts`
        // regardless of caller alignment and never overruns a 96-byte guest buffer.
        let req = unsafe { ptr::read_unaligned(p_ctx) };
        let mut pending: Vec<OwnedShapeBuffer> = Vec::with_capacity(6);
        let mut alloc_arr = |count: u32, stride: usize| -> Result<*mut c_void, HResult> {
            if count == 0 {
                return Ok(ptr::null_mut());
            }
            let Some(bytes) = (count as usize).checked_mul(stride) else {
                return Err(E_OUTOFMEMORY);
            };
            let Ok(layout) = Layout::from_size_align(bytes, 16) else {
                return Err(E_OUTOFMEMORY);
            };
            // SAFETY: Non-zero size, 16-byte alignment.
            let raw = unsafe { alloc_zeroed(layout) };
            if raw.is_null() {
                return Err(E_OUTOFMEMORY);
            }
            pending.push(OwnedShapeBuffer { ptr: raw, layout });
            Ok(raw.cast::<c_void>())
        };

        let mut result = ShapeContexts {
            num_src_contexts: req.num_src_contexts,
            num_eq_comp_contexts: req.num_eq_comp_contexts,
            num_filt_vol_contexts: req.num_filt_vol_contexts,
            num_dma_contexts: req.num_dma_contexts,
            num_xma_contexts: req.num_xma_contexts,
            num_pcm_contexts: req.num_pcm_contexts,
            ..Default::default()
        };
        let build = (|| -> Result<(), HResult> {
            result.src_context_array = alloc_arr(result.num_src_contexts, SHAPE_SRC_STRIDE)?;
            result.eq_comp_context_array =
                alloc_arr(result.num_eq_comp_contexts, SHAPE_EQCOMP_STRIDE)?;
            result.filt_vol_context_array =
                alloc_arr(result.num_filt_vol_contexts, SHAPE_FILTVOL_STRIDE)?;
            result.dma_context_array = alloc_arr(result.num_dma_contexts, SHAPE_DMA_STRIDE)?;
            result.xma_context_array = alloc_arr(result.num_xma_contexts, SHAPE_XMA_STRIDE)?;
            result.pcm_context_array = alloc_arr(result.num_pcm_contexts, SHAPE_PCM_STRIDE)?;
            Ok(())
        })();
        if let Err(hr) = build {
            return hr;
        }

        let base = APU_BASE_ADDRESS;
        result.apu_src_context_array = ApuAddress {
            value: if result.src_context_array.is_null() { 0 } else { base },
        };
        result.apu_eq_comp_context_array = ApuAddress {
            value: if result.eq_comp_context_array.is_null() { 0 } else { base + 0x1000 },
        };
        result.apu_filt_vol_context_array = ApuAddress {
            value: if result.filt_vol_context_array.is_null() { 0 } else { base + 0x2000 },
        };
        result.apu_dma_context_array = ApuAddress {
            value: if result.dma_context_array.is_null() { 0 } else { base + 0x3000 },
        };
        result.apu_xma_context_array = ApuAddress {
            value: if result.xma_context_array.is_null() { 0 } else { base + 0x4000 },
        };
        result.apu_pcm_context_array = ApuAddress {
            value: if result.pcm_context_array.is_null() { 0 } else { base + 0x5000 },
        };

        let _ = with_acp_state(None, |acp| {
            acp.shape_buffers.extend(pending);
            acp.xma_context_base = result.xma_context_array as usize;
            acp.xma_voices = (0..result.num_xma_contexts).map(|_| None).collect();
        });
        // SAFETY: `p_ctx` is non-null; `write_unaligned` writes exactly 96 bytes (`ShapeContexts`).
        unsafe { ptr::write_unaligned(p_ctx, result) };
        S_OK
    })
}

/// `AcpHal!AcpHalReleaseShapeContexts` (`extern "win64"`).
pub extern "win64" fn AcpHalReleaseShapeContexts(_hal: *mut c_void) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let _ = with_acp_state(None, |acp| {
            acp.xma_context_base = 0;
            acp.xma_voices.clear();
            acp.shape_buffers.clear();
        });
        S_OK
    })
}

/// `AcpHal!ApuCreateHeap` (`extern "win64"`).
pub extern "win64" fn ApuCreateHeap(
    cached_size_in_bytes: u32,
    non_cached_size_in_bytes: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        with_acp_state(None, |acp| {
            if acp.heap_created {
                return APU_E_ALREADY_ALLOCATED;
            }
            let cached_u64 = u64::from(cached_size_in_bytes);
            let noncached_u64 = u64::from(non_cached_size_in_bytes);
            let span = if non_cached_size_in_bytes != 0 {
                align_apu_region(cached_u64).saturating_add(noncached_u64)
            } else {
                cached_u64
            };
            let max_span = (u64::from(u32::MAX) + 1) - u64::from(APU_BASE_ADDRESS);
            if span > max_span {
                return E_INVALIDARG;
            }
            let cached = match ApuRegion::allocate_backing(cached_size_in_bytes) {
                Ok(r) => r,
                Err(hr) => return hr,
            };
            let noncached = match ApuRegion::allocate_backing(non_cached_size_in_bytes) {
                Ok(r) => r,
                Err(hr) => return hr,
            };
            acp.cached = cached;
            acp.noncached = noncached;
            acp.heap_created = true;
            S_OK
        })
        .unwrap_or(E_FAIL)
    })
}

/// `AcpHal!ApuAlloc` (`extern "win64"`).
///
/// # Safety
/// `virtual_address` and optional `physical_address` must be writable when non-null.
pub unsafe extern "win64" fn ApuAlloc(
    virtual_address: *mut *mut c_void,
    physical_address: *mut u32,
    size_in_bytes: u32,
    alignment_in_bytes: u32,
    flags: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if virtual_address.is_null() {
            return E_POINTER;
        }
        if !virtual_address.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Verified non-null and aligned.
        unsafe { virtual_address.write(ptr::null_mut()) };
        if !physical_address.is_null() {
            if !physical_address.is_aligned() {
                return E_INVALIDARG;
            }
            // SAFETY: Verified non-null and aligned.
            unsafe { physical_address.write(0) };
        }
        if size_in_bytes == 0 {
            return E_INVALIDARG;
        }
        let align = if alignment_in_bytes == 0 {
            1
        } else {
            alignment_in_bytes
        };
        if !align.is_power_of_two() {
            return E_INVALIDARG;
        }

        with_acp_state(None, |acp| {
            let prefer_noncached = flags == 2;
            let mut use_noncached = prefer_noncached && acp.noncached.is_live();

            if !use_noncached && !acp.cached.is_live() {
                if acp.heap_created {
                    return E_OUTOFMEMORY;
                }
                match ApuRegion::allocate_backing(APU_DEFAULT_HEAP_SIZE) {
                    Ok(region) => {
                        acp.cached = region;
                        acp.heap_created = true;
                    }
                    Err(hr) => return hr,
                }
            }

            let mut alloc_res = if use_noncached {
                acp.noncached.allocate(size_in_bytes, align)
            } else {
                acp.cached.allocate(size_in_bytes, align)
            };

            if alloc_res.is_none() && use_noncached && acp.cached.is_live() {
                use_noncached = false;
                alloc_res = acp.cached.allocate(size_in_bytes, align);
            }

            let Some((va, offset)) = alloc_res else {
                return E_OUTOFMEMORY;
            };
            // SAFETY: `virtual_address` verified non-null and aligned above.
            unsafe { virtual_address.write(va) };
            if !physical_address.is_null() {
                let mut apu = APU_BASE_ADDRESS.wrapping_add(offset);
                if use_noncached {
                    apu = apu.wrapping_add(align_apu_region(acp.cached.size) as u32);
                }
                // SAFETY: `physical_address` verified non-null and aligned above.
                unsafe { physical_address.write(apu) };
            }
            S_OK
        })
        .unwrap_or(E_FAIL)
    })
}

/// `AcpHal!ApuFree` (`extern "win64"`).
pub extern "win64" fn ApuFree(virtual_address: *mut c_void) {
    hle_ffi_guard((), || {
        if virtual_address.is_null() {
            return;
        }
        let _ = with_acp_state(None, |acp| {
            if !acp.cached.free_block(virtual_address) {
                let _ = acp.noncached.free_block(virtual_address);
            }
        });
    });
}

/// `AcpHal!ApuIsVirtualAddressValid` (`extern "win64"`).
pub extern "win64" fn ApuIsVirtualAddressValid(
    virtual_address: *mut c_void,
    alignment: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        if virtual_address.is_null() {
            return FALSE;
        }
        let align = if alignment == 0 { 1 } else { alignment };
        if !align.is_power_of_two() {
            return FALSE;
        }
        with_acp_state(None, |acp| {
            if acp.cached.is_valid_address(virtual_address, align)
                || acp.noncached.is_valid_address(virtual_address, align)
            {
                TRUE
            } else {
                FALSE
            }
        })
        .unwrap_or(FALSE)
    })
}

/// `AcpHal!ApuMapVirtualAddress` (`extern "win64"`).
pub extern "win64" fn ApuMapVirtualAddress(virtual_address: *mut c_void) -> u32 {
    hle_ffi_guard(0, || {
        if virtual_address.is_null() {
            return 0;
        }
        with_acp_state(None, |acp| {
            if acp.cached.contains(virtual_address) {
                return APU_BASE_ADDRESS.wrapping_add(acp.cached.to_offset(virtual_address));
            }
            if acp.noncached.contains(virtual_address) {
                return APU_BASE_ADDRESS
                    .wrapping_add(align_apu_region(acp.cached.size) as u32)
                    .wrapping_add(acp.noncached.to_offset(virtual_address));
            }
            0
        })
        .unwrap_or(0)
    })
}

/// `AcpHal!ApuMapApuAddress` (`extern "win64"`).
pub extern "win64" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    hle_ffi_guard(ptr::null_mut(), || {
        if apu == 0 || apu < APU_BASE_ADDRESS {
            return ptr::null_mut();
        }
        with_acp_state(None, |acp| {
            let offset = apu - APU_BASE_ADDRESS;
            if acp.cached.is_live() && u64::from(offset) < acp.cached.size {
                return acp.cached.ptr_at_offset(offset);
            }
            if acp.noncached.is_live() {
                let cached_span = align_apu_region(acp.cached.size) as u32;
                if offset >= cached_span && u64::from(offset - cached_span) < acp.noncached.size {
                    return acp.noncached.ptr_at_offset(offset - cached_span);
                }
            }
            ptr::null_mut()
        })
        .unwrap_or(ptr::null_mut())
    })
}

//! Per-host APU heap allocator, SHAPE context storage, and ABI definitions for `AcpHal.dll`.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_d3d12x::{E_INVALIDARG, E_OUTOFMEMORY, HResult};

use crate::host_state::{HleHostState, with_active_host};

/// Base synthetic 32-bit APU physical address (`0x4000_0000`).
pub const APU_BASE_ADDRESS: u32 = 0x4000_0000;
/// Alignment between cached and non-cached APU address regions (64 KiB).
pub(crate) const APU_REGION_ALIGNMENT: u64 = 0x1_0000;
/// Default lazy cached APU heap size when `ApuAlloc` is called before `ApuCreateHeap` (64 MiB).
pub(crate) const APU_DEFAULT_HEAP_SIZE: u32 = 64 * 1024 * 1024;

/// 32-bit wrapper matching Xbox `APU_ADDRESS` (`UINT32`, 4 bytes).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApuAddress {
    pub value: u32,
}

/// Exact 96-byte `SHAPE_CONTEXTS` ABI structure (`xma_context_array` at `+0x38`, `apu_*` at `+0x48`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ShapeContexts {
    pub num_src_contexts: u32,
    pub num_eq_comp_contexts: u32,
    pub num_filt_vol_contexts: u32,
    pub num_dma_contexts: u32,
    pub num_xma_contexts: u32,
    pub num_pcm_contexts: u32,
    pub src_context_array: *mut c_void,
    pub eq_comp_context_array: *mut c_void,
    pub filt_vol_context_array: *mut c_void,
    pub dma_context_array: *mut c_void,
    pub xma_context_array: *mut c_void,
    pub pcm_context_array: *mut c_void,
    pub apu_src_context_array: ApuAddress,
    pub apu_eq_comp_context_array: ApuAddress,
    pub apu_filt_vol_context_array: ApuAddress,
    pub apu_dma_context_array: ApuAddress,
    pub apu_xma_context_array: ApuAddress,
    pub apu_pcm_context_array: ApuAddress,
}

impl Default for ShapeContexts {
    fn default() -> Self {
        Self {
            num_src_contexts: 0,
            num_eq_comp_contexts: 0,
            num_filt_vol_contexts: 0,
            num_dma_contexts: 0,
            num_xma_contexts: 0,
            num_pcm_contexts: 0,
            src_context_array: ptr::null_mut(),
            eq_comp_context_array: ptr::null_mut(),
            filt_vol_context_array: ptr::null_mut(),
            dma_context_array: ptr::null_mut(),
            xma_context_array: ptr::null_mut(),
            pcm_context_array: ptr::null_mut(),
            apu_src_context_array: ApuAddress::default(),
            apu_eq_comp_context_array: ApuAddress::default(),
            apu_filt_vol_context_array: ApuAddress::default(),
            apu_dma_context_array: ApuAddress::default(),
            apu_xma_context_array: ApuAddress::default(),
            apu_pcm_context_array: ApuAddress::default(),
        }
    }
}

/// Exact 28-byte packed `ACP_MESSAGE` dequeued by `IAcpHal::PopMessage`.
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AcpMessage {
    pub kind: u32,
    pub dropped: u32,
    pub usec: u32,
    pub data: [u8; 16],
}

const _: () = {
    assert!(size_of::<ShapeContexts>() == 96);
    assert!(offset_of!(ShapeContexts, xma_context_array) == 0x38);
    assert!(offset_of!(ShapeContexts, apu_src_context_array) == 0x48);
    assert!(size_of::<AcpMessage>() == 28);
};

#[inline]
pub(crate) fn align_apu_region(size: u64) -> u64 {
    (size + APU_REGION_ALIGNMENT - 1) & !(APU_REGION_ALIGNMENT - 1)
}

pub(crate) struct ApuRegion {
    base: *mut u8,
    layout: Layout,
    pub(crate) size: u64,
    blocks: BTreeMap<u32, u32>,
}

// SAFETY: `ApuRegion` owns an exclusive global-allocator buffer protected by the state mutex.
unsafe impl Send for ApuRegion {}

impl Default for ApuRegion {
    fn default() -> Self {
        Self {
            base: ptr::null_mut(),
            layout: Layout::from_size_align(1, 1).expect("valid dummy layout"),
            size: 0,
            blocks: BTreeMap::new(),
        }
    }
}

impl ApuRegion {
    pub(crate) fn allocate_backing(size: u32) -> Result<Self, HResult> {
        let len = size as usize;
        if len == 0 {
            return Ok(Self::default());
        }
        let align = APU_REGION_ALIGNMENT as usize;
        let Some(alloc_len) = len.checked_next_multiple_of(align) else {
            return Err(E_INVALIDARG);
        };
        let Ok(layout) = Layout::from_size_align(alloc_len, align) else {
            return Err(E_INVALIDARG);
        };
        // SAFETY: `layout` has non-zero size and 64 KiB power-of-two alignment.
        let base = unsafe { alloc_zeroed(layout) };
        if base.is_null() {
            return Err(E_OUTOFMEMORY);
        }
        Ok(Self {
            base,
            layout,
            size: u64::from(size),
            blocks: BTreeMap::new(),
        })
    }

    pub(crate) fn is_live(&self) -> bool {
        !self.base.is_null() && self.size > 0
    }

    pub(crate) fn contains(&self, ptr: *const c_void) -> bool {
        if !self.is_live() || ptr.is_null() {
            return false;
        }
        let p = ptr as usize;
        let b = self.base as usize;
        p >= b && (p - b) < (self.size as usize)
    }

    pub(crate) fn is_valid_address(&self, ptr: *const c_void, alignment: u32) -> bool {
        if !self.contains(ptr) {
            return false;
        }
        let align = if alignment == 0 { 1 } else { alignment };
        if !align.is_power_of_two() {
            return false;
        }
        ((ptr as usize) & ((align as usize) - 1)) == 0
    }

    pub(crate) fn to_offset(&self, ptr: *const c_void) -> u32 {
        ((ptr as usize) - (self.base as usize)) as u32
    }

    pub(crate) fn ptr_at_offset(&self, offset: u32) -> *mut c_void {
        if !self.is_live() || u64::from(offset) >= self.size {
            return ptr::null_mut();
        }
        // SAFETY: `offset < self.size` inside owned allocation `self.base`.
        unsafe { self.base.add(offset as usize).cast::<c_void>() }
    }

    pub(crate) fn span_from_offset(&self, offset: u32, len: usize) -> Option<*mut u8> {
        if !self.is_live() || len == 0 || u64::from(offset) >= self.size {
            return None;
        }
        let remaining = self.size - u64::from(offset);
        if (len as u64) > remaining {
            return None;
        }
        // SAFETY: `[offset, offset + len)` lies inside owned allocation `self.base`.
        Some(unsafe { self.base.add(offset as usize) })
    }

    pub(crate) fn allocate(&mut self, alloc_size: u32, alignment: u32) -> Option<(*mut c_void, u32)> {
        if !self.is_live() || alloc_size == 0 || alignment == 0 {
            return None;
        }
        let align = u64::from(alignment.checked_next_power_of_two()?);
        let size_u64 = u64::from(alloc_size);
        let base_u64 = self.base as usize as u64;
        let align_offset = |at: u64| -> Option<u64> {
            let va = base_u64.checked_add(at)?;
            let rem = va & (align - 1);
            if rem == 0 {
                Some(at)
            } else {
                at.checked_add(align - rem)
            }
        };
        let mut at = 0u64;
        let mut found = None;
        for (&blk_off, &blk_sz) in &self.blocks {
            at = align_offset(at)?;
            if at.checked_add(size_u64).is_some_and(|end| end <= u64::from(blk_off)) {
                found = Some(at);
                break;
            }
            at = u64::from(blk_off).checked_add(u64::from(blk_sz))?;
        }
        if found.is_none() {
            at = align_offset(at)?;
            if at.checked_add(size_u64).is_some_and(|end| end <= self.size) {
                found = Some(at);
            }
        }
        let off = u32::try_from(found?).ok()?;
        self.blocks.insert(off, alloc_size);
        // SAFETY: `[off, off + alloc_size)` is disjoint from all live blocks and inside `self.base`.
        let ptr = unsafe { self.base.add(off as usize) };
        // SAFETY: Zero-initializing the newly allocated disjoint block.
        unsafe {
            ptr::write_bytes(ptr, 0, alloc_size as usize);
        }
        Some((ptr.cast::<c_void>(), off))
    }

    pub(crate) fn free_block(&mut self, ptr: *const c_void) -> bool {
        if !self.contains(ptr) {
            return false;
        }
        let off = self.to_offset(ptr);
        self.blocks.remove(&off).is_some()
    }
}

impl Drop for ApuRegion {
    fn drop(&mut self) {
        if !self.base.is_null() {
            // SAFETY: `self.base` was allocated with `self.layout` in `allocate_backing`.
            unsafe {
                dealloc(self.base, self.layout);
            }
            self.base = ptr::null_mut();
            self.size = 0;
        }
    }
}

pub(crate) struct OwnedShapeBuffer {
    pub(crate) ptr: *mut u8,
    pub(crate) layout: Layout,
}

// SAFETY: `OwnedShapeBuffer` owns an exclusive global-allocator buffer protected by mutex.
unsafe impl Send for OwnedShapeBuffer {}

impl Drop for OwnedShapeBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated with `self.layout`.
            unsafe {
                dealloc(self.ptr, self.layout);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

#[derive(Default)]
pub(crate) struct AcpHostState {
    pub(crate) heap_created: bool,
    pub(crate) cached: ApuRegion,
    pub(crate) noncached: ApuRegion,
    pub(crate) shape_buffers: Vec<OwnedShapeBuffer>,
    pub(crate) xma_context_base: usize,
    pub(crate) xma_voices: Vec<Option<crate::xbox_shims_dispatch::acphal_xma::AcpXmaVoice>>,
}

impl AcpHostState {
    pub(crate) fn apu_span(&self, apu: u32, len: usize) -> Option<*mut u8> {
        if apu < APU_BASE_ADDRESS || len == 0 {
            return None;
        }
        let offset = apu - APU_BASE_ADDRESS;
        if self.cached.is_live() && u64::from(offset) < self.cached.size {
            return self.cached.span_from_offset(offset, len);
        }
        if self.noncached.is_live() {
            let cached_span = align_apu_region(self.cached.size);
            if u64::from(offset) >= cached_span
                && u64::from(offset) - cached_span < self.noncached.size
            {
                return self
                    .noncached
                    .span_from_offset((u64::from(offset) - cached_span) as u32, len);
            }
        }
        None
    }
}

struct HostStateEntry {
    owner: Option<Weak<HleHostState>>,
    state: AcpHostState,
}

fn acp_host_registry() -> &'static Mutex<FxHashMap<usize, HostStateEntry>> {
    static REG: OnceLock<Mutex<FxHashMap<usize, HostStateEntry>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(FxHashMap::default()))
}

pub(crate) fn current_host_key() -> (usize, Option<Weak<HleHostState>>) {
    with_active_host((0usize, None), |host| {
        (Arc::as_ptr(host) as usize, Some(Arc::downgrade(host)))
    })
}

/// Drops any `AcpHal` per-host state whose owning [`HleHostState`] has already been dropped,
/// returning the number of reclaimed host entries.
#[cfg(test)]
pub fn prune_dead_acp_hosts() -> usize {
    let mut reg = acp_host_registry().lock();
    let before = reg.len();
    reg.retain(|_, entry| entry.owner.as_ref().is_none_or(|w| w.strong_count() > 0));
    before - reg.len()
}

pub(crate) fn with_acp_state<R>(
    key_override: Option<usize>,
    f: impl FnOnce(&mut AcpHostState) -> R,
) -> Option<R> {
    let mut reg = acp_host_registry().lock();
    // Always evict entries whose owning `HleHostState` was dropped (even if the allocator reused
    // the same address for a newer host).
    reg.retain(|_, entry| entry.owner.as_ref().is_none_or(|w| w.strong_count() > 0));
    match key_override {
        Some(k) => reg.get_mut(&k).map(|entry| f(&mut entry.state)),
        None => {
            let (key, weak) = current_host_key();
            let entry = reg.entry(key).or_insert_with(|| HostStateEntry {
                owner: weak,
                state: AcpHostState::default(),
            });
            Some(f(&mut entry.state))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xbox_shims_dispatch::acphal::ApuCreateHeap;
    use vk_d3d12x::S_OK;

    #[test]
    fn dead_host_eviction_reclaims_apu_heap() {
        {
            let host = HleHostState::new();
            let _guard = host.activate();
            assert_eq!(ApuCreateHeap(65_536, 0), S_OK);
        }
        assert!(prune_dead_acp_hosts() >= 1);
    }
}

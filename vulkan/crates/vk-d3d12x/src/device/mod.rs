//! `DeviceX` (`ID3D12DeviceX` / `ID3D12Device11`) COM implementation and
//! `D3D12XboxCreateDevice` (`extern "win64"`) entry export.

pub(crate) mod descriptor_enc;
pub(crate) mod descriptors;
pub(crate) mod features;
pub(crate) mod pipelines;
pub(crate) mod resources;

use std::ffi::c_void;
use std::mem::offset_of;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::Mutex;
use vk_cmd_ir::{CommandListType, IndirectCommandKind, IndirectRootArg, IndirectRootArgKind};

use crate::abi::{ConsoleAbiEra, VtableBuilder, device_slots};
use crate::com::{ComClass, ComObject, ComPtr, RawVtable, VtableSlot, hand_out_com, matches_iid};
use crate::fence::{FENCE_VTABLE, FenceXInner};
use crate::ffi::{checked_ref, checked_slice, checked_write, ffi_guard};
use crate::list::{ListXInner, ROOT_PARAM_STRIDE_DWORDS, list_vtable_for_era};
use crate::objects::{
    ALLOCATOR_VTABLE, AllocatorXInner, AllocatorXObject, CMD_SIG_VTABLE, CmdSigXInner, HEAP_VTABLE,
    HeapXInner, OwnedAlignedBuffer, PsoXObject, QUERY_HEAP_VTABLE, QueryHeapXInner,
    ROOT_SIG_VTABLE, RootSigXInner, descriptor_increment_size,
};
use crate::queue::{QueueXInner, queue_vtable_for_era};
use crate::state::{DeviceRuntimeConfig, DeviceState};
use crate::types::{
    D3D12XBOX_CHECKED_VERSION, D3d12CommandQueueDesc, D3d12CommandSignatureDesc,
    D3d12DescriptorHeapDesc, D3d12QueryHeapDesc, D3d12XboxCommandQueueDesc,
    D3d12XboxCreateDeviceParameters, DEVICE_IIDS, DXGI_ERROR_DEVICE_REMOVED, E_FAIL, E_INVALIDARG,
    E_NOINTERFACE, E_OUTOFMEMORY, Guid, HResult, S_FALSE, S_OK,
};

/// Xbox-specific indirect argument type `D3D12XBOX_INDIRECT_ARGUMENT_TYPE_DISPATCH` (`105`).
const D3D12XBOX_INDIRECT_ARGUMENT_TYPE_DISPATCH: u32 = 105;

/// Type alias for the `DeviceX` vtable (`160` slots).
pub type DeviceVtable = RawVtable<{ device_slots::TABLE_LEN }>;
/// Type alias for a `DeviceX` COM object.
pub type DeviceXObject = ComObject<DeviceVtable, DeviceXInner>;

/// Payload of `DeviceX` (`#[repr(C)]` matching console inline header at `+0x10..+0x58`).
#[repr(C)]
pub struct DeviceXInner {
    /// Null constant buffer VA at `+0x10`.
    pub null_constant_buffer: u64,
    /// Out-of-line flag word at `+0x18`: non-zero forces console inline helpers through our vtable.
    pub out_of_line_flags: [u32; 16],
    /// Shared runtime backing this device and all child COM objects.
    pub state: Arc<DeviceState>,
    /// Whether this object is the primary `DeviceXObject` registered on `state` for `GetDevice`.
    is_primary_device: bool,
    /// Heap address of the enclosing `DeviceXObject` registered in `live_device_ptrs()`.
    live_addr: AtomicUsize,
}

fn live_device_ptrs() -> &'static Mutex<Vec<usize>> {
    static PTRS: OnceLock<Mutex<Vec<usize>>> = OnceLock::new();
    PTRS.get_or_init(|| Mutex::new(Vec::new()))
}

type ActiveRuntimeStack = Mutex<Vec<(u64, Weak<DeviceState>)>>;

fn active_runtime_stack() -> &'static ActiveRuntimeStack {
    static STACK: OnceLock<ActiveRuntimeStack> = OnceLock::new();
    STACK.get_or_init(|| Mutex::new(Vec::new()))
}

fn next_runtime_guard_token() -> u64 {
    static TOKEN: AtomicU64 = AtomicU64::new(1);
    TOKEN.fetch_add(1, Ordering::Relaxed)
}

fn lookup_active_runtime_state() -> Option<Arc<DeviceState>> {
    let mut stack = active_runtime_stack().lock();
    while let Some((_, weak)) = stack.last() {
        if let Some(state) = weak.upgrade() {
            return Some(state);
        }
        stack.pop();
    }
    None
}

/// Scoped RAII guard routing guest `D3D12XboxCreateDevice` calls to a live runtime `DeviceX`
/// (properly `AddRef`'d via COM pointer identity) instead of creating a detached dummy device.
///
/// Dropping the guard restores the previous active runtime (if nested) or standalone fallback.
pub struct ActiveDeviceRuntimeGuard {
    token: u64,
}

impl Drop for ActiveDeviceRuntimeGuard {
    fn drop(&mut self) {
        let mut stack = active_runtime_stack().lock();
        if let Some(pos) = stack.iter().rposition(|(tok, _)| *tok == self.token) {
            stack.remove(pos);
        }
    }
}

/// Installs `state` as the active runtime device returned by guest [`D3D12XboxCreateDevice`]
/// calls until the returned [`ActiveDeviceRuntimeGuard`] is dropped.
pub fn install_active_runtime_state(state: &Arc<DeviceState>) -> ActiveDeviceRuntimeGuard {
    let token = next_runtime_guard_token();
    active_runtime_stack()
        .lock()
        .push((token, Arc::downgrade(state)));
    ActiveDeviceRuntimeGuard { token }
}

/// Installs `device` (e.g. `VulkanRuntimeHost::device_x()`) as the active runtime device
/// returned by guest [`D3D12XboxCreateDevice`] calls until the returned guard is dropped.
pub fn install_active_runtime_device(
    device: &ComPtr<DeviceVtable, DeviceXInner>,
) -> ActiveDeviceRuntimeGuard {
    install_active_runtime_state(&device.inner.state)
}

fn register_live_device_ptr(obj: &DeviceXObject) {
    let addr = std::ptr::from_ref(obj) as usize;
    obj.inner.live_addr.store(addr, Ordering::Release);
    live_device_ptrs().lock().push(addr);
}

/// Returns `true` if `addr` is the address of a currently live [`DeviceXObject`].
///
/// Used by `GetResourceAllocationInfo` (slot 25) to disambiguate PC COM `(this, out)` vs
/// retail Xbox C-ABI `sret` `(out, this)` without ever dereferencing uninitialized stack output.
pub(crate) fn is_live_device_ptr(addr: usize) -> bool {
    if addr == 0 {
        return false;
    }
    live_device_ptrs().lock().contains(&addr)
}

const _: () = {
    assert!(offset_of!(DeviceXObject, vtable) == 0x00);
    assert!(offset_of!(DeviceXObject, inner) == 0x10);
    assert!(
        offset_of!(DeviceXObject, inner) + offset_of!(DeviceXInner, null_constant_buffer) == 0x10
    );
    assert!(offset_of!(DeviceXObject, inner) + offset_of!(DeviceXInner, out_of_line_flags) == 0x18);
};

impl ComClass for DeviceXInner {
    const NAME: &'static str = "DeviceX";
    const IIDS: &'static [Guid] = DEVICE_IIDS;
}

impl DeviceXInner {
    fn from_state(state: Arc<DeviceState>, is_primary_device: bool) -> Self {
        let mut out_of_line_flags = [0u32; 16];
        out_of_line_flags[0] = 1;
        Self {
            null_constant_buffer: 0,
            out_of_line_flags,
            state,
            is_primary_device,
            live_addr: AtomicUsize::new(0),
        }
    }
}

impl Drop for DeviceXInner {
    fn drop(&mut self) {
        let addr = self.live_addr.swap(0, Ordering::AcqRel);
        if addr != 0 {
            let mut ptrs = live_device_ptrs().lock();
            if let Some(pos) = ptrs.iter().position(|&p| p == addr) {
                ptrs.swap_remove(pos);
            }
        }
        if self.is_primary_device {
            self.state.clear_owner_device();
        }
    }
}

/// Constructs a new standalone [`DeviceXObject`] wrapped in [`ComPtr`] for runtime or tests.
pub fn create_device_x(config: DeviceRuntimeConfig) -> ComPtr<DeviceVtable, DeviceXInner> {
    let state = DeviceState::new(config);
    let ptr = ComPtr::from_box(ComObject::new_boxed(
        &DEVICE_VTABLE,
        DeviceXInner::from_state(Arc::clone(&state), true),
    ));
    register_live_device_ptr(&ptr);
    state.register_owner_device(ptr.as_raw() as usize);
    ptr
}

/// Hands out the parent `DeviceX` COM interface preserving COM pointer identity (and private data)
/// for child `GetDevice` (slot 7) calls, falling back to a wrapper if the primary device already
/// dropped while children outlived it.
pub(crate) unsafe fn hand_out_device_from_state(
    state: Arc<DeviceState>,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    // SAFETY: Caller guarantees `riid` is null or readable.
    if !unsafe { matches_iid(riid, DEVICE_IIDS) } {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(ppv_out, std::ptr::null_mut()) };
        return E_NOINTERFACE;
    }
    if ppv_out.is_null() {
        return S_FALSE;
    }
    if !ppv_out.is_aligned() {
        return E_INVALIDARG;
    }
    {
        let _guard = state.owner_device_lock.lock();
        let raw = state.owner_device_raw.load(Ordering::Acquire);
        if raw != 0 {
            let dev_ptr = raw as *mut DeviceXObject;
            // SAFETY: Holding `owner_device_lock` prevents `DeviceXInner::drop` from completing
            // deallocation; `try_add_ref_alive` never resurrects a 0-refcount object.
            if unsafe { (*dev_ptr).try_add_ref_alive() } {
                // SAFETY: Verified non-null and aligned above.
                unsafe { ppv_out.write(dev_ptr.cast()) };
                return S_OK;
            }
        }
    }
    let obj = ComObject::new_boxed(&DEVICE_VTABLE, DeviceXInner::from_state(state, false));
    register_live_device_ptr(&obj);
    // SAFETY: Caller guarantees `riid` and `ppv_out` satisfy `hand_out_com`'s safety contract.
    unsafe { hand_out_com(obj, riid, ppv_out) }
}

/// Guest-facing `d3d12_xs.dll` entry export `D3D12XboxCreateDevice` (`extern "win64"`).
///
/// # Safety
/// `params`, `riid`, and `ppv_device` may be null (validated safely); when non-null they must
/// point to valid readable/writable memory matching the Xbox `D3D12XboxCreateDevice` ABI.
#[unsafe(no_mangle)]
pub unsafe extern "win64" fn D3D12XboxCreateDevice(
    _adapter: *const c_void,
    params: *const D3d12XboxCreateDeviceParameters,
    riid: *const Guid,
    ppv_device: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(&p), Some(_riid_ref)) =
            (unsafe { checked_ref(params) }, unsafe { checked_ref(riid) })
        else {
            // SAFETY: Zero `*ppv_device` defensively on `E_INVALIDARG` as well as `E_NOINTERFACE`.
            unsafe { checked_write(ppv_device, std::ptr::null_mut()) };
            return E_INVALIDARG;
        };
        if p.version != D3D12XBOX_CHECKED_VERSION {
            tracing::warn!(
                version = format_args!("{:#x}", p.version),
                expected = format_args!("{D3D12XBOX_CHECKED_VERSION:#x}"),
                "D3D12XboxCreateDevice called with unexpected interface version"
            );
        }
        // SAFETY: `riid` was validated non-null and aligned above.
        if !unsafe { matches_iid(riid, DEVICE_IIDS) } {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(ppv_device, std::ptr::null_mut()) };
            return E_NOINTERFACE;
        }
        if ppv_device.is_null() {
            return S_FALSE;
        }
        if !ppv_device.is_aligned() {
            return E_INVALIDARG;
        }
        if let Some(active_state) = lookup_active_runtime_state() {
            // SAFETY: `riid` and `ppv_device` were validated above; `hand_out_device_from_state`
            // `AddRef`s the live primary `DeviceXObject` preserving COM pointer identity.
            return unsafe { hand_out_device_from_state(active_state, riid, ppv_device) };
        }
        let dev = create_device_x(DeviceRuntimeConfig {
            abi_era: ConsoleAbiEra::Newer,
            ..DeviceRuntimeConfig::default()
        });
        // SAFETY: Checked non-null and aligned output slot.
        unsafe { ppv_device.write(dev.into_raw().cast()) };
        S_OK
    })
}

fn decode_list_type(raw: u32) -> Option<CommandListType> {
    match raw {
        0 => Some(CommandListType::Direct),
        1 => Some(CommandListType::Bundle),
        2 => Some(CommandListType::Compute),
        3 => Some(CommandListType::Copy),
        _ => None,
    }
}

unsafe extern "win64" fn dev_get_node_count(_this: *mut DeviceXObject) -> u32 {
    1
}

/// Slot 8: `CreateCommandQueue`.
unsafe extern "win64" fn dev_create_command_queue(
    this: *mut DeviceXObject,
    p_desc: *const D3d12CommandQueueDesc,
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
        let state = Arc::clone(&dev.inner.state);
        let vtable = queue_vtable_for_era(state.abi_era);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe {
            hand_out_com(
                ComObject::new_boxed(vtable, QueueXInner::new(state, desc)),
                riid,
                ppv_out,
            )
        }
    })
}

/// Slot 48: `CreateCommandQueueX`.
unsafe extern "win64" fn dev_create_command_queue_x(
    this: *mut DeviceXObject,
    p_desc: *const D3d12XboxCommandQueueDesc,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(&xdesc) = (unsafe { checked_ref(p_desc) }) else {
            return E_INVALIDARG;
        };
        let desc = D3d12CommandQueueDesc {
            queue_type: xdesc.queue_type,
            priority: 0,
            flags: xdesc.flags,
            node_mask: 0,
        };
        // SAFETY: Delegates with validated `this` and stack `desc`.
        unsafe { dev_create_command_queue(this, &desc, riid, ppv_out) }
    })
}

/// Slot 9: `CreateCommandAllocator`.
unsafe extern "win64" fn dev_create_command_allocator(
    this: *mut DeviceXObject,
    list_type_raw: u32,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let Some(list_type) = decode_list_type(list_type_raw) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        let inner = AllocatorXInner::new(state, list_type);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&ALLOCATOR_VTABLE, inner), riid, ppv_out) }
    })
}

/// Slot 12: `CreateCommandList`.
unsafe extern "win64" fn dev_create_command_list(
    this: *mut DeviceXObject,
    _node_mask: u32,
    list_type_raw: u32,
    allocator: *mut c_void,
    initial_pso: *mut PsoXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let Some(list_type) = decode_list_type(list_type_raw) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        let pso_id = if initial_pso.is_null() {
            None
        } else {
            // SAFETY: Validated for non-null and alignment.
            let Some(pso) = (unsafe { checked_ref(initial_pso) }) else {
                return E_INVALIDARG;
            };
            Some(pso.inner.id)
        };
        let alloc_ptr = allocator.cast::<AllocatorXObject>();
        let vtable = list_vtable_for_era(state.abi_era);
        // SAFETY: `alloc_ptr` is null or a guest-supplied `AllocatorXObject` validated inside `new`.
        let inner = match unsafe { ListXInner::new(state, list_type, alloc_ptr, pso_id) } {
            Ok(i) => i,
            Err(hr) => return hr,
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(vtable, inner), riid, ppv_out) }
    })
}

/// Slot 73: `CreateCommandListX(p_desc, allocator, initial_pso, riid, ppv_out)`.
unsafe extern "win64" fn dev_create_command_list_x(
    this: *mut DeviceXObject,
    p_desc: *const u32,
    allocator: *mut c_void,
    initial_pso: *mut PsoXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment; word 0 is `D3D12_COMMAND_LIST_TYPE`.
        let Some(&list_type_raw) = (unsafe { checked_ref(p_desc) }) else {
            return E_INVALIDARG;
        };
        // SAFETY: Forwards validated args to `dev_create_command_list`.
        unsafe {
            dev_create_command_list(this, 0, list_type_raw, allocator, initial_pso, riid, ppv_out)
        }
    })
}

/// Slot 14: `CreateDescriptorHeap` (supports both 16-byte PC `D3D12_DESCRIPTOR_HEAP_DESC` and
/// 32-byte Xbox console-extended descriptor heap desc with title-managed VA at `+0x10` and byte
/// size at `+0x18`).
unsafe extern "win64" fn dev_create_descriptor_heap(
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
        let Some(expected_bytes_u64) = u64::from(desc.num_descriptors).checked_mul(u64::from(stride_bytes)) else {
            return E_OUTOFMEMORY;
        };
        let state = Arc::clone(&dev.inner.state);

        // Only inspect the 32-byte Xbox console-extended descriptor tail (`+0x10` title VA,
        // `+0x18` byte size) when opted-in on `DeviceState` (live Xbox guest PE execution).
        // Plain 16-byte PC callers never read past `sizeof(D3d12DescriptorHeapDesc)`.
        let mut console_va_opt: Option<(u64, u64)> = None;
        if state.console_extended_descriptor_heap.load(Ordering::Acquire)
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
            if cand_size == expected_bytes_u64 && state.is_valid_console_heap_va(cand_va, cand_size)
            {
                console_va_opt = Some((cand_va, cand_size));
            }
        }

        let (start_va, alloc_len, backing) = if let Some((va, len)) = console_va_opt {
            (va, len, None)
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

        state.register_descriptor_heap_range(start_va, alloc_len, desc.heap_type, desc.flags);
        let id = state.alloc_heap_id();
        let inner = HeapXInner {
            device: state,
            id,
            desc,
            stride_bytes,
            start_va,
            _backing: backing,
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&HEAP_VTABLE, inner), riid, ppv_out) }
    })
}

/// Slot 15: `GetDescriptorHandleIncrementSize` (**32 B** CBV/SRV/UAV, **16 B** Sampler).
unsafe extern "win64" fn dev_get_descriptor_increment_size(
    _this: *mut DeviceXObject,
    heap_type: u32,
) -> u32 {
    descriptor_increment_size(heap_type)
}

/// Slot 16: `CreateRootSignature`.
unsafe extern "win64" fn dev_create_root_signature(
    this: *mut DeviceXObject,
    _node_mask: u32,
    p_blob: *const u8,
    blob_len: usize,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        // SAFETY: Validated for non-null (when len > 0) and `isize::MAX` bounds.
        let Some(blob_slice) = (unsafe { checked_slice(p_blob, blob_len) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        let inner = RootSigXInner {
            device: state,
            blob: blob_slice.to_vec(),
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&ROOT_SIG_VTABLE, inner), riid, ppv_out) }
    })
}

/// Slot 36: `CreateFence`.
unsafe extern "win64" fn dev_create_fence(
    this: *mut DeviceXObject,
    initial_value: u64,
    flags: u32,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        let inner = FenceXInner::new(state, initial_value, flags);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&FENCE_VTABLE, inner), riid, ppv_out) }
    })
}

/// Slot 37: `GetDeviceRemovedReason`.
unsafe extern "win64" fn dev_get_device_removed_reason(this: *mut DeviceXObject) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if dev.inner.state.is_device_lost() {
            DXGI_ERROR_DEVICE_REMOVED
        } else {
            S_OK
        }
    })
}

/// Slot 39: `CreateQueryHeap`.
unsafe extern "win64" fn dev_create_query_heap(
    this: *mut DeviceXObject,
    p_desc: *const D3d12QueryHeapDesc,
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
        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_query_heap_id();
        let inner = QueryHeapXInner {
            device: state,
            id,
            desc,
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe {
            hand_out_com(
                ComObject::new_boxed(&QUERY_HEAP_VTABLE, inner),
                riid,
                ppv_out,
            )
        }
    })
}

/// Slot 41: `CreateCommandSignature`.
unsafe extern "win64" fn dev_create_command_signature(
    this: *mut DeviceXObject,
    p_desc: *const D3d12CommandSignatureDesc,
    _root_sig: *mut c_void,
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
        // SAFETY: Validated for non-null (when count > 0), alignment, and bounds.
        let Some(raw_args) =
            (unsafe { checked_slice(desc.p_argument_descs, desc.num_argument_descs as usize) })
        else {
            return E_INVALIDARG;
        };
        let mut kind = IndirectCommandKind::Draw;
        let mut draw_arg_offset_bytes = 0u32;
        let mut root_args = Vec::new();
        let mut byte_cursor = 0u32;
        for arg in raw_args {
            match arg.arg_type {
                0 => {
                    kind = IndirectCommandKind::Draw;
                    draw_arg_offset_bytes = byte_cursor;
                    byte_cursor = byte_cursor.saturating_add(16);
                }
                1 => {
                    kind = IndirectCommandKind::DrawIndexed;
                    draw_arg_offset_bytes = byte_cursor;
                    byte_cursor = byte_cursor.saturating_add(20);
                }
                2 | D3D12XBOX_INDIRECT_ARGUMENT_TYPE_DISPATCH => {
                    kind = IndirectCommandKind::Dispatch;
                    draw_arg_offset_bytes = byte_cursor;
                    byte_cursor = byte_cursor.saturating_add(12);
                }
                3 => {
                    root_args.push(IndirectRootArg {
                        arg_byte_offset: byte_cursor,
                        root_dword_offset: arg.param0,
                        num_dwords: 4,
                        kind: IndirectRootArgKind::VertexBuffer,
                    });
                    byte_cursor = byte_cursor.saturating_add(16);
                }
                4 => {
                    root_args.push(IndirectRootArg {
                        arg_byte_offset: byte_cursor,
                        root_dword_offset: 0,
                        num_dwords: 4,
                        kind: IndirectRootArgKind::IndexBuffer,
                    });
                    byte_cursor = byte_cursor.saturating_add(16);
                }
                5 => {
                    if arg.param2 == 0 {
                        return E_INVALIDARG;
                    }
                    root_args.push(IndirectRootArg {
                        arg_byte_offset: byte_cursor,
                        root_dword_offset: arg
                            .param0
                            .saturating_mul(ROOT_PARAM_STRIDE_DWORDS)
                            .saturating_add(arg.param1),
                        num_dwords: arg.param2,
                        kind: IndirectRootArgKind::Constant,
                    });
                    byte_cursor = byte_cursor.saturating_add(arg.param2.saturating_mul(4));
                }
                6..=8 => {
                    let rk = match arg.arg_type {
                        6 => IndirectRootArgKind::Cbv,
                        7 => IndirectRootArgKind::Srv,
                        _ => IndirectRootArgKind::Uav,
                    };
                    root_args.push(IndirectRootArg {
                        arg_byte_offset: byte_cursor,
                        root_dword_offset: arg.param0.saturating_mul(ROOT_PARAM_STRIDE_DWORDS),
                        num_dwords: 2,
                        kind: rk,
                    });
                    byte_cursor = byte_cursor.saturating_add(8);
                }
                10 => {
                    kind = IndirectCommandKind::DispatchMesh;
                    draw_arg_offset_bytes = byte_cursor;
                    byte_cursor = byte_cursor.saturating_add(12);
                }
                _ => {}
            }
        }
        if desc.byte_stride > 0 && desc.byte_stride < byte_cursor {
            return E_INVALIDARG;
        }
        let state = Arc::clone(&dev.inner.state);
        let id = state.alloc_cmd_sig_id();
        let inner = CmdSigXInner {
            device: state,
            id,
            byte_stride: desc.byte_stride.max(byte_cursor),
            kind,
            draw_arg_offset_bytes,
            root_args,
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&CMD_SIG_VTABLE, inner), riid, ppv_out) }
    })
}

/// Static vtable for [`DeviceXObject`] (`ID3D12DeviceX`, 160 slots).
pub static DEVICE_VTABLE: DeviceVtable =
    VtableBuilder::<{ device_slots::TABLE_LEN }>::new_d3d12_object::<DeviceXInner>()
        .with_slot(device_slots::GET_NODE_COUNT, dev_get_node_count as VtableSlot)
        .with_slot(device_slots::CREATE_COMMAND_QUEUE, dev_create_command_queue as VtableSlot)
        .with_slot(device_slots::CREATE_COMMAND_ALLOCATOR, dev_create_command_allocator as VtableSlot)
        .with_slot(device_slots::CREATE_GRAPHICS_PIPELINE_STATE, pipelines::dev_create_graphics_pso as VtableSlot)
        .with_slot(device_slots::CREATE_COMPUTE_PIPELINE_STATE, pipelines::dev_create_compute_pso as VtableSlot)
        .with_slot(device_slots::CREATE_COMMAND_LIST, dev_create_command_list as VtableSlot)
        .with_slot(device_slots::CHECK_FEATURE_SUPPORT, features::dev_check_feature_support as VtableSlot)
        .with_slot(device_slots::CREATE_DESCRIPTOR_HEAP, dev_create_descriptor_heap as VtableSlot)
        .with_slot(device_slots::GET_DESCRIPTOR_HANDLE_INCREMENT_SIZE, dev_get_descriptor_increment_size as VtableSlot)
        .with_slot(device_slots::CREATE_ROOT_SIGNATURE, dev_create_root_signature as VtableSlot)
        .with_slot(device_slots::CREATE_CONSTANT_BUFFER_VIEW, descriptors::dev_create_cbv as VtableSlot)
        .with_slot(device_slots::CREATE_SHADER_RESOURCE_VIEW, descriptors::dev_create_srv as VtableSlot)
        .with_slot(device_slots::CREATE_UNORDERED_ACCESS_VIEW, descriptors::dev_create_uav as VtableSlot)
        .with_slot(device_slots::CREATE_RENDER_TARGET_VIEW, descriptors::dev_create_rtv as VtableSlot)
        .with_slot(device_slots::CREATE_DEPTH_STENCIL_VIEW, descriptors::dev_create_dsv as VtableSlot)
        .with_slot(device_slots::CREATE_SAMPLER, descriptors::dev_create_sampler as VtableSlot)
        .with_slot(device_slots::COPY_DESCRIPTORS, descriptors::dev_copy_descriptors as VtableSlot)
        .with_slot(device_slots::COPY_DESCRIPTORS_SIMPLE, descriptors::dev_copy_descriptors_simple as VtableSlot)
        .with_slot(device_slots::GET_RESOURCE_ALLOCATION_INFO, resources::dev_get_resource_allocation_info as VtableSlot)
        .with_slot(device_slots::CREATE_COMMITTED_RESOURCE, resources::dev_create_committed_resource as VtableSlot)
        .with_slot(device_slots::CREATE_HEAP, resources::dev_create_heap as VtableSlot)
        .with_slot(device_slots::CREATE_PLACED_RESOURCE, resources::dev_create_placed_resource as VtableSlot)
        .with_slot(device_slots::CREATE_FENCE, dev_create_fence as VtableSlot)
        .with_slot(device_slots::GET_DEVICE_REMOVED_REASON, dev_get_device_removed_reason as VtableSlot)
        .with_slot(device_slots::GET_COPYABLE_FOOTPRINTS, resources::dev_get_copyable_footprints as VtableSlot)
        .with_slot(device_slots::CREATE_QUERY_HEAP, dev_create_query_heap as VtableSlot)
        .with_slot(device_slots::CREATE_COMMAND_SIGNATURE, dev_create_command_signature as VtableSlot)
        .with_slot(device_slots::CREATE_PLACED_RESOURCE_X, resources::dev_create_placed_resource as VtableSlot)
        .with_slot(device_slots::CREATE_COMMAND_QUEUE_X, dev_create_command_queue_x as VtableSlot)
        .with_slot(device_slots::SERIALIZE_GRAPHICS_PIPELINE_STATE_X, pipelines::dev_serialize_pso_x as VtableSlot)
        .with_slot(device_slots::DESERIALIZE_GRAPHICS_PIPELINE_STATE_X, pipelines::dev_deserialize_graphics_pso_x as VtableSlot)
        .with_slot(device_slots::CREATE_GRAPHICS_PIPELINE_STATE_X, pipelines::dev_create_graphics_pso as VtableSlot)
        .with_slot(device_slots::CREATE_SAMPLER_X, descriptors::dev_create_sampler as VtableSlot)
        .with_slot(device_slots::CREATE_COMPUTE_PIPELINE_STATE_X, pipelines::dev_create_compute_pso_x as VtableSlot)
        .with_slot(device_slots::SERIALIZE_COMPUTE_PIPELINE_STATE_X, pipelines::dev_serialize_pso_x as VtableSlot)
        .with_slot(device_slots::DESERIALIZE_COMPUTE_PIPELINE_STATE_X, pipelines::dev_deserialize_compute_pso_x as VtableSlot)
        .with_slot(device_slots::CREATE_COMMAND_LIST_X, dev_create_command_list_x as VtableSlot)
        .with_slot(device_slots::REGISTER_PAGE_POOL_X, features::dev_register_page_pool_x as VtableSlot)
        .with_slot(device_slots::UNREGISTER_PAGE_POOL_X, features::dev_unregister_page_pool_x as VtableSlot)
        .with_slot(device_slots::CREATE_COMMITTED_RESOURCE_X, resources::dev_create_committed_resource as VtableSlot)
        .with_slot(device_slots::SET_FRAME_INTERVAL_X, features::dev_set_frame_interval_x as VtableSlot)
        .with_slot(device_slots::SCHEDULE_FRAME_EVENT_X, features::dev_schedule_frame_event_x as VtableSlot)
        .with_slot(device_slots::WAIT_FRAME_EVENT_X, features::dev_wait_frame_event_x as VtableSlot)
        .with_slot(device_slots::GET_FRAME_STATISTICS_X, features::dev_get_frame_statistics_x as VtableSlot)
        .with_slot(device_slots::CREATE_PIPELINE_STATE_STREAM, pipelines::dev_create_pipeline_state_stream as VtableSlot)
        .with_slot(device_slots::CREATE_COMMITTED_RESOURCE_3, resources::dev_create_committed_resource_3 as VtableSlot)
        .with_slot(device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X, resources::dev_create_placed_resource_at_address_x as VtableSlot)
        .build();

//! Execution-side child COM objects: `AllocatorX`, `UploadSlabPool`, `PsoX`, `CmdSigX`,
//! `QueryHeapX`, and `RootSigX`.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::Duration;

use parking_lot::Mutex;
use vk_cmd_ir::{
    CommandAllocator, CommandListType, CommandSignatureId, IndirectCommandKind, IndirectRootArg,
    PipelineBindPoint, PipelineId, QueryHeapId, RootSignatureId,
};
use vk_pipelines::BlobAPsoState;
use vk_rdna_decode::{BlendRegisters, DepthRasterRegisters};
use vk_scheduler::{QueueTicket, SubmissionReceipt};

use crate::abi::{VtableBuilder, allocator_slots, pso_slots};
use crate::com::{ComClass, ComObject, RawVtable, VtableSlot};
use crate::ffi::{checked_ref, checked_write, ffi_guard};
use crate::objects::state_object::create_d3d_blob;
use crate::objects::{MAX_OWNED_ALIGN, OwnedAlignedBuffer};
use crate::state::DeviceState;
use crate::types::{
    D3d12QueryHeapDesc, E_FAIL, E_INVALIDARG, E_POINTER, Guid, HResult,
    IID_ID3D12_COMMAND_ALLOCATOR, IID_ID3D12_COMMAND_SIGNATURE, IID_ID3D12_DEVICE_CHILD,
    IID_ID3D12_OBJECT, IID_ID3D12_PAGEABLE, IID_ID3D12_PIPELINE_STATE, IID_ID3D12_QUERY_HEAP,
    IID_ID3D12_ROOT_SIGNATURE, S_OK,
};

/// Default size of each upload bump slab handed out by `ListX::AllocateUploadMemory` (256 KiB).
pub const DEFAULT_UPLOAD_SLAB_BYTES: usize = 256 * 1024;

/// Bump-allocated upload slab pool attached to an `AllocatorX` for `ListX` slot 148.
#[derive(Default)]
pub struct UploadSlabPool {
    slabs: Vec<OwnedAlignedBuffer>,
    active_slab: usize,
    cursor: usize,
}

impl UploadSlabPool {
    /// Bump-allocates `size` bytes aligned to `align` (`0` -> 16; non-zero must be power of two
    /// `<= 1 GiB`), returning a host-visible unified CPU/GPU pointer or null on error/overflow.
    pub fn allocate(&mut self, size: usize, align: usize) -> *mut u8 {
        if size == 0 {
            return std::ptr::null_mut();
        }
        let eff_align = if align == 0 {
            16
        } else if !align.is_power_of_two() || align > MAX_OWNED_ALIGN {
            return std::ptr::null_mut();
        } else {
            align.max(16)
        };
        while self.active_slab < self.slabs.len() {
            let slab = &self.slabs[self.active_slab];
            let base = slab.va() as usize;
            let Some(cur) = base.checked_add(self.cursor) else {
                return std::ptr::null_mut();
            };
            let Some(aligned) = cur.checked_next_multiple_of(eff_align) else {
                return std::ptr::null_mut();
            };
            let Some(rel) = aligned.checked_sub(base) else {
                return std::ptr::null_mut();
            };
            if let Some(next_cursor) = rel.checked_add(size)
                && next_cursor <= slab.len()
            {
                self.cursor = next_cursor;
                return aligned as *mut u8;
            }
            self.active_slab += 1;
            self.cursor = 0;
        }
        let Some(min_size) = size.checked_add(eff_align) else {
            return std::ptr::null_mut();
        };
        let slab_size = min_size.max(DEFAULT_UPLOAD_SLAB_BYTES);
        let Some(new_slab) = OwnedAlignedBuffer::alloc_zeroed(slab_size, eff_align.max(64)) else {
            return std::ptr::null_mut();
        };
        let ptr = new_slab.as_mut_ptr();
        self.slabs.push(new_slab);
        self.active_slab = self.slabs.len() - 1;
        self.cursor = size;
        ptr
    }

    /// Returns `true` if no upload slabs have been allocated in this pool yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slabs.is_empty()
    }

    /// Resets the bump cursor to the beginning of slab 0 (O(1), retaining allocated memory).
    pub fn reset(&mut self) {
        self.active_slab = 0;
        self.cursor = 0;
    }
}

pub type AllocatorVtable = RawVtable<{ allocator_slots::TABLE_LEN }>;
pub type AllocatorXObject = ComObject<AllocatorVtable, AllocatorXInner>;

enum TrackedSubmission {
    Pending(SubmissionReceipt),
    Dispatched(QueueTicket),
}

/// Payload of an Xbox `ID3D12CommandAllocator`.
pub struct AllocatorXInner {
    pub device: Arc<DeviceState>,
    pub list_type: CommandListType,
    pub allocator: Mutex<CommandAllocator>,
    /// Upload slab pool owned by this allocator and shared with any open `ListX` recording into it.
    pub uploads: Arc<Mutex<UploadSlabPool>>,
    open_lists: AtomicU32,
    in_flight: Mutex<Vec<TrackedSubmission>>,
    /// Optional console callback recorded by `SetAllocatorCallbackX` (slot 9).
    allocator_callback: AtomicUsize,
    /// Optional console callback context recorded by `SetAllocatorCallbackX` (slot 9).
    allocator_callback_context: AtomicUsize,
}

impl AllocatorXInner {
    /// Creates a new [`AllocatorXInner`] for `list_type`.
    pub fn new(device: Arc<DeviceState>, list_type: CommandListType) -> Self {
        Self {
            device,
            list_type,
            allocator: Mutex::new(CommandAllocator::new(list_type)),
            uploads: Arc::new(Mutex::new(UploadSlabPool::default())),
            open_lists: AtomicU32::new(0),
            in_flight: Mutex::new(Vec::new()),
            allocator_callback: AtomicUsize::new(0),
            allocator_callback_context: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub(crate) fn on_list_opened(&self) {
        self.open_lists.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    pub(crate) fn on_list_closed(&self) {
        let mut cur = self.open_lists.load(Ordering::Acquire);
        while cur > 0 {
            match self.open_lists.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Registers receipts returned by `vk-scheduler` for work recorded using this allocator.
    pub(crate) fn track_submissions(&self, receipts: impl IntoIterator<Item = SubmissionReceipt>) {
        let mut list = self.in_flight.lock();
        for r in receipts {
            list.push(TrackedSubmission::Pending(r));
        }
    }

    fn has_in_flight_submissions(&self) -> bool {
        let Some(ref sched) = self.device.scheduler else {
            self.in_flight.lock().clear();
            return false;
        };
        let mut list = self.in_flight.lock();
        let mut still_active = Vec::with_capacity(list.len());
        for entry in list.drain(..) {
            match entry {
                TrackedSubmission::Pending(receipt) => match receipt.try_recv() {
                    Ok(Some(outcome)) => {
                        let done = sched
                            .wait_ticket(outcome.ticket, Duration::ZERO)
                            .unwrap_or(true);
                        if !done {
                            still_active.push(TrackedSubmission::Dispatched(outcome.ticket));
                        }
                    }
                    Ok(None) => still_active.push(TrackedSubmission::Pending(receipt)),
                    Err(_) => {}
                },
                TrackedSubmission::Dispatched(ticket) => {
                    let done = sched.wait_ticket(ticket, Duration::ZERO).unwrap_or(true);
                    if !done {
                        still_active.push(TrackedSubmission::Dispatched(ticket));
                    }
                }
            }
        }
        let busy = !still_active.is_empty();
        *list = still_active;
        busy
    }

    /// Resets this allocator if zero lists are currently recording into it and zero GPU
    /// submissions referencing its command/upload memory remain in flight.
    pub fn reset(&self) -> HResult {
        if self.open_lists.load(Ordering::Acquire) > 0 || self.has_in_flight_submissions() {
            return E_FAIL;
        }
        if self.allocator.lock().reset().is_err() {
            return E_FAIL;
        }
        self.uploads.lock().reset();
        S_OK
    }
}

impl ComClass for AllocatorXInner {
    const NAME: &'static str = "AllocatorX";
    const IIDS: &'static [Guid] = &[
        IID_ID3D12_COMMAND_ALLOCATOR,
        IID_ID3D12_PAGEABLE,
        IID_ID3D12_DEVICE_CHILD,
        IID_ID3D12_OBJECT,
    ];
}

unsafe extern "win64" fn allocator_get_device(
    this: *mut AllocatorXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&obj.inner.device);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { crate::device::hand_out_device_from_state(state, riid, ppv_out) }
    })
}

unsafe extern "win64" fn allocator_reset(this: *mut AllocatorXObject) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        obj.inner.reset()
    })
}

/// Slot 9: Console `ID3D12CommandAllocator::SetAllocatorCallbackX(callback, context, ...)`.
unsafe extern "win64" fn allocator_set_callback_x(
    this: *mut AllocatorXObject,
    callback: usize,
    context: usize,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        obj.inner
            .allocator_callback
            .store(callback, Ordering::Release);
        obj.inner
            .allocator_callback_context
            .store(context, Ordering::Release);
        crate::d3d12_trace!(
            "AllocatorX::SetAllocatorCallbackX(slot 9) callback={callback:#x} context={context:#x} -> S_OK"
        );
        S_OK
    })
}

/// Static vtable for [`AllocatorXObject`].
pub static ALLOCATOR_VTABLE: AllocatorVtable =
    VtableBuilder::<{ allocator_slots::TABLE_LEN }>::new_d3d12_object::<AllocatorXInner>()
        .with_slot(
            allocator_slots::GET_DEVICE,
            allocator_get_device as VtableSlot,
        )
        .with_slot(allocator_slots::RESET, allocator_reset as VtableSlot)
        .with_slot(
            allocator_slots::SET_ALLOCATOR_CALLBACK_X,
            allocator_set_callback_x as VtableSlot,
        )
        .build();

// ============================================================================
// PsoX (ID3D12PipelineState)
// ============================================================================

pub type PsoVtable = RawVtable<{ pso_slots::TABLE_LEN }>;
pub type PsoXObject = ComObject<PsoVtable, PsoXInner>;

/// Payload of an Xbox `ID3D12PipelineState` (leading 32 B zeroed inline shadow at `+0x10..+0x30`).
#[repr(C)]
pub struct PsoXInner {
    pub inline_record: [u32; 8],
    pub device: Arc<DeviceState>,
    pub id: PipelineId,
    pub bind_point: PipelineBindPoint,
    pub blob_a_state: Option<BlobAPsoState>,
    pub blend_regs: Option<BlendRegisters>,
    pub depth_raster_regs: Option<DepthRasterRegisters>,
    pub serialized_blob: Vec<u8>,
    /// Compute local workgroup dimensions `(x, y, z)` extracted from the shader bytecode
    /// (defaults to `[1, 1, 1]` when unknown or for graphics PSOs). Used by `ListX::DispatchX`
    /// when `D3D12XBOX_DISPATCH_FLAG_THREAD_DIMENSIONS` (`0x20`) is set.
    pub compute_workgroup_size: [u32; 3],
}

impl ComClass for PsoXInner {
    const NAME: &'static str = "PsoX";
    const IIDS: &'static [Guid] = &[
        IID_ID3D12_PIPELINE_STATE,
        IID_ID3D12_PAGEABLE,
        IID_ID3D12_DEVICE_CHILD,
        IID_ID3D12_OBJECT,
    ];
}

unsafe extern "win64" fn pso_get_device(
    this: *mut PsoXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&obj.inner.device);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { crate::device::hand_out_device_from_state(state, riid, ppv_out) }
    })
}

unsafe extern "win64" fn pso_get_cached_blob(
    this: *mut PsoXObject,
    pp_blob: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        if pp_blob.is_null() {
            return E_POINTER;
        }
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(pp_blob, std::ptr::null_mut()) } {
            return E_INVALIDARG;
        }
        S_OK
    })
}

/// Slot 11: Console `ID3D12PipelineState` compute scratch-size blob query
/// (`docs/d3d12_command_objects.md:554-572`).
///
/// Hands out a fresh 4-byte zero `ID3DBlob` (`GetBufferSize() == 4`, `*(u32*)GetBufferPointer() == 0`)
/// indicating zero required scratch memory. Slots 9 & 10 remain unimplemented (`E_NOTIMPL`).
unsafe extern "win64" fn pso_get_compute_scratch_blob_x(
    this: *mut PsoXObject,
    _arg0: u64,
    _arg1: u64,
    pp_blob: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(_obj) = (unsafe { checked_ref(this) }) else {
            // SAFETY: Defensively zero `*pp_blob` on error when valid.
            unsafe { checked_write(pp_blob, std::ptr::null_mut()) };
            return E_INVALIDARG;
        };
        if pp_blob.is_null() {
            return E_POINTER;
        }
        if !pp_blob.is_aligned() {
            return E_INVALIDARG;
        }
        let blob = create_d3d_blob(vec![0u8; 4]);
        // SAFETY: `pp_blob` verified non-null and aligned above.
        unsafe { pp_blob.write(Box::into_raw(blob).cast()) };
        S_OK
    })
}

/// Static vtable for [`PsoXObject`].
pub static PSO_VTABLE: PsoVtable =
    VtableBuilder::<{ pso_slots::TABLE_LEN }>::new_d3d12_object::<PsoXInner>()
        .with_slot(pso_slots::GET_DEVICE, pso_get_device as VtableSlot)
        .with_slot(pso_slots::GET_CACHED_BLOB, pso_get_cached_blob as VtableSlot)
        .with_slot(
            pso_slots::GET_COMPUTE_SCRATCH_BLOB_X,
            pso_get_compute_scratch_blob_x as VtableSlot,
        )
        .build();

// ============================================================================
// CmdSigX, QueryHeapX, RootSigX
// ============================================================================

pub type CmdSigVtable = RawVtable<16>;
pub type CmdSigXObject = ComObject<CmdSigVtable, CmdSigXInner>;

/// Payload of an Xbox `ID3D12CommandSignature` parsed for `ExecuteIndirect`.
pub struct CmdSigXInner {
    pub device: Arc<DeviceState>,
    pub id: CommandSignatureId,
    pub byte_stride: u32,
    pub kind: IndirectCommandKind,
    pub draw_arg_offset_bytes: u32,
    pub root_args: Vec<IndirectRootArg>,
}

impl ComClass for CmdSigXInner {
    const NAME: &'static str = "CmdSigX";
    const IIDS: &'static [Guid] = &[
        IID_ID3D12_COMMAND_SIGNATURE,
        IID_ID3D12_PAGEABLE,
        IID_ID3D12_DEVICE_CHILD,
        IID_ID3D12_OBJECT,
    ];
}

unsafe extern "win64" fn cmd_sig_get_device(
    this: *mut CmdSigXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&obj.inner.device);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { crate::device::hand_out_device_from_state(state, riid, ppv_out) }
    })
}

pub static CMD_SIG_VTABLE: CmdSigVtable = VtableBuilder::<16>::new_d3d12_object::<CmdSigXInner>()
    .with_slot(7, cmd_sig_get_device as VtableSlot)
    .build();

pub type QueryHeapVtable = RawVtable<16>;
pub type QueryHeapXObject = ComObject<QueryHeapVtable, QueryHeapXInner>;

/// Payload of an Xbox `ID3D12QueryHeap`.
pub struct QueryHeapXInner {
    pub device: Arc<DeviceState>,
    pub id: QueryHeapId,
    pub desc: D3d12QueryHeapDesc,
}

impl ComClass for QueryHeapXInner {
    const NAME: &'static str = "QueryHeapX";
    const IIDS: &'static [Guid] = &[
        IID_ID3D12_QUERY_HEAP,
        IID_ID3D12_PAGEABLE,
        IID_ID3D12_DEVICE_CHILD,
        IID_ID3D12_OBJECT,
    ];
}

unsafe extern "win64" fn query_heap_get_device(
    this: *mut QueryHeapXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&obj.inner.device);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { crate::device::hand_out_device_from_state(state, riid, ppv_out) }
    })
}

pub static QUERY_HEAP_VTABLE: QueryHeapVtable =
    VtableBuilder::<16>::new_d3d12_object::<QueryHeapXInner>()
        .with_slot(7, query_heap_get_device as VtableSlot)
        .build();

pub type RootSigVtable = RawVtable<16>;
pub type RootSigXObject = ComObject<RootSigVtable, RootSigXInner>;

/// Payload of an Xbox `ID3D12RootSignature`.
pub struct RootSigXInner {
    pub device: Arc<DeviceState>,
    pub id: RootSignatureId,
    pub blob: Vec<u8>,
}

impl ComClass for RootSigXInner {
    const NAME: &'static str = "RootSigX";
    const IIDS: &'static [Guid] = &[
        IID_ID3D12_ROOT_SIGNATURE,
        IID_ID3D12_DEVICE_CHILD,
        IID_ID3D12_OBJECT,
    ];
}

unsafe extern "win64" fn root_sig_get_device(
    this: *mut RootSigXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&obj.inner.device);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { crate::device::hand_out_device_from_state(state, riid, ppv_out) }
    })
}

pub static ROOT_SIG_VTABLE: RootSigVtable = VtableBuilder::<16>::new_d3d12_object::<RootSigXInner>()
    .with_slot(7, root_sig_get_device as VtableSlot)
    .build();

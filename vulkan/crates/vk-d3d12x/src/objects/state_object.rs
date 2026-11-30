//! Clean-room COM implementations of `ID3DBlob` (`D3dBlobX`), `ID3D12StateObject`
//! (`StateObjectX`), and its `ID3D12StateObjectProperties` tear-off (`StateObjectPropertiesX`).
//!
//! - **`D3dBlobX`** inherits directly from `IUnknown` (slots 0–2) with `GetBufferPointer` (slot 3)
//!   and `GetBufferSize` (slot 4), used by `PsoX` slot 11 (`GetComputeScratchBlobX`).
//! - **`StateObjectX`** inherits from `ID3D12DeviceChild` / `ID3D12Object` (slots 0–7) and answers
//!   `QueryInterface(IID_ID3D12_STATE_OBJECT_PROPERTIES)` with a [`StateObjectPropertiesXObject`]
//!   tear-off sharing the same `Arc<StateObjectShared>` state.
//! - **`StateObjectPropertiesX`** inherits directly from `IUnknown` (slots 0–2) with
//!   `GetShaderIdentifier` (slot 3), `GetShaderStackSize` (slot 4), `GetPipelineStackSize`
//!   (slot 5), and `SetPipelineStackSize` (slot 6), and supports round-trip `QueryInterface` back
//!   to `ID3D12StateObject`.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::abi::{VtableBuilder, blob_slots, state_object_props_slots, state_object_slots};
use crate::com::{ComClass, ComObject, RawVtable, VtableSlot, matches_iid};
use crate::ffi::{checked_ref, ffi_guard};
use crate::state::DeviceState;
use crate::types::{
    E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, Guid, HResult, IID_ID3D_BLOB,
    IID_ID3D12_DEVICE_CHILD, IID_ID3D12_OBJECT, IID_ID3D12_PAGEABLE, IID_ID3D12_STATE_OBJECT,
    IID_ID3D12_STATE_OBJECT_PROPERTIES, S_OK,
};

/// Default DXR shader stack size in bytes reported by `GetShaderStackSize`.
const DEFAULT_SHADER_STACK_SIZE_BYTES: u64 = 256;
/// Default DXR pipeline stack size in bytes before `SetPipelineStackSize` is called.
const DEFAULT_PIPELINE_STACK_SIZE_BYTES: u64 = 4096;
/// Maximum UTF-16 code units scanned for an export name to guard against unterminated pointers.
const MAX_EXPORT_NAME_UTF16: usize = 1024;

// ============================================================================
// D3dBlobX (ID3DBlob / ID3D10Blob)
// ============================================================================

/// Vtable type for [`D3dBlobXObject`] (`ID3DBlob`, 8 slots).
pub type BlobVtable = RawVtable<{ blob_slots::TABLE_LEN }>;
/// COM object type for `ID3DBlob`.
pub type D3dBlobXObject = ComObject<BlobVtable, D3dBlobXInner>;

/// Payload of a clean-room `ID3DBlob` owning an immutable byte buffer.
pub struct D3dBlobXInner {
    pub bytes: Box<[u8]>,
}

impl ComClass for D3dBlobXInner {
    const NAME: &'static str = "D3dBlobX";
    const IIDS: &'static [Guid] = &[IID_ID3D_BLOB];
}

/// Creates a boxed [`D3dBlobXObject`] (refcount = 1) owning `bytes`.
pub fn create_d3d_blob(bytes: Vec<u8>) -> Box<D3dBlobXObject> {
    ComObject::new_boxed(
        &BLOB_VTABLE,
        D3dBlobXInner {
            bytes: bytes.into_boxed_slice(),
        },
    )
}

/// Slot 3: `ID3DBlob::GetBufferPointer() -> *const c_void`.
unsafe extern "win64" fn blob_get_buffer_pointer(this: *mut D3dBlobXObject) -> *const c_void {
    ffi_guard(std::ptr::null(), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return std::ptr::null();
        };
        obj.inner.bytes.as_ptr().cast::<c_void>()
    })
}

/// Slot 4: `ID3DBlob::GetBufferSize() -> usize`.
unsafe extern "win64" fn blob_get_buffer_size(this: *mut D3dBlobXObject) -> usize {
    ffi_guard(0, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        obj.inner.bytes.len()
    })
}

/// Static vtable for [`D3dBlobXObject`] (`ID3DBlob`).
pub static BLOB_VTABLE: BlobVtable =
    VtableBuilder::<{ blob_slots::TABLE_LEN }>::new_iunknown::<D3dBlobXInner>()
        .with_slot(
            blob_slots::GET_BUFFER_POINTER,
            blob_get_buffer_pointer as VtableSlot,
        )
        .with_slot(
            blob_slots::GET_BUFFER_SIZE,
            blob_get_buffer_size as VtableSlot,
        )
        .build();

// ============================================================================
// StateObjectX (ID3D12StateObject) & StateObjectPropertiesX tear-off
// ============================================================================

/// Shared backing state between an `ID3D12StateObject` and any `ID3D12StateObjectProperties`
/// tear-off interfaces acquired via `QueryInterface`.
pub struct StateObjectShared {
    pub device: Arc<DeviceState>,
    pub state_object_type: u32,
    pub num_subobjects: u32,
    pipeline_stack_size: AtomicU64,
    /// Reference-counted 32-byte shader identifiers (`D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES = 32`)
    /// keyed by UTF-16 export name. Using `Arc<[u8; 32]>` instead of `Box<[u8; 32]>` guarantees
    /// previously returned raw pointers stay valid across `FxHashMap` rehash/moves without
    /// `Unique`/`noalias` retagging under Stacked Borrows.
    shader_identifiers: Mutex<FxHashMap<Vec<u16>, Arc<[u8; 32]>>>,
}

impl StateObjectShared {
    /// Creates a new shared state-object payload with default DXR pipeline stack size.
    pub fn new(device: Arc<DeviceState>, state_object_type: u32, num_subobjects: u32) -> Self {
        Self {
            device,
            state_object_type,
            num_subobjects,
            pipeline_stack_size: AtomicU64::new(DEFAULT_PIPELINE_STACK_SIZE_BYTES),
            shader_identifiers: Mutex::new(FxHashMap::default()),
        }
    }

    /// Returns a stable pointer to a deterministic 32-byte shader identifier for `export_name`.
    fn shader_identifier_ptr(&self, export_name: &[u16]) -> *const c_void {
        let mut map = self.shader_identifiers.lock();
        let entry = map
            .entry(export_name.to_vec())
            .or_insert_with(|| Arc::new(synthesize_shader_identifier(self.state_object_type, export_name)));
        Arc::as_ptr(entry).cast::<c_void>()
    }
}

/// Synthesizes a deterministic 32-byte shader identifier (`D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES`)
/// from the state object type and UTF-16 export name using splitmix-mixed FNV-1a lanes.
fn synthesize_shader_identifier(state_object_type: u32, name: &[u16]) -> [u8; 32] {
    let mut id = [0u8; 32];
    for (lane, chunk) in id.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325_u64
            ^ ((lane as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ (u64::from(state_object_type) << 32);
        for &w in name {
            h ^= u64::from(w);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        // Final avalanche so adjacent lanes and short names produce distinct 8-byte words.
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        chunk.copy_from_slice(&h.to_le_bytes());
    }
    id
}

/// Reads a bounded NUL-terminated UTF-16 export name from guest memory.
///
/// # Safety
/// Non-null `name` must point to a NUL-terminated UTF-16 string readable up to the NUL terminator.
unsafe fn read_utf16_export_name(name: *const u16) -> Option<Vec<u16>> {
    if name.is_null() || !name.is_aligned() {
        return None;
    }
    let mut len = 0usize;
    while len < MAX_EXPORT_NAME_UTF16 {
        // SAFETY: Caller guarantees readable NUL-terminated UTF-16 string.
        if unsafe { *name.add(len) } == 0 {
            break;
        }
        len += 1;
    }
    // SAFETY: `len` aligned `u16` code units were verified readable above.
    let slice = unsafe { std::slice::from_raw_parts(name, len) };
    Some(slice.to_vec())
}

/// Vtable type for [`StateObjectXObject`] (`ID3D12StateObject`, 12 slots).
pub type StateObjectVtable = RawVtable<{ state_object_slots::TABLE_LEN }>;
/// COM object type for `ID3D12StateObject`.
pub type StateObjectXObject = ComObject<StateObjectVtable, StateObjectXInner>;

/// Payload of an Xbox `ID3D12StateObject`.
pub struct StateObjectXInner {
    pub shared: Arc<StateObjectShared>,
}

impl ComClass for StateObjectXInner {
    const NAME: &'static str = "StateObjectX";
    const IIDS: &'static [Guid] = &[
        IID_ID3D12_STATE_OBJECT,
        IID_ID3D12_PAGEABLE,
        IID_ID3D12_DEVICE_CHILD,
        IID_ID3D12_OBJECT,
    ];
}

/// Vtable type for [`StateObjectPropertiesXObject`] (`ID3D12StateObjectProperties`, 8 slots).
pub type StateObjectPropsVtable = RawVtable<{ state_object_props_slots::TABLE_LEN }>;
/// COM object type for `ID3D12StateObjectProperties`.
pub type StateObjectPropertiesXObject =
    ComObject<StateObjectPropsVtable, StateObjectPropertiesXInner>;

/// Payload of the `ID3D12StateObjectProperties` COM tear-off interface.
pub struct StateObjectPropertiesXInner {
    pub shared: Arc<StateObjectShared>,
}

impl ComClass for StateObjectPropertiesXInner {
    const NAME: &'static str = "StateObjectPropertiesX";
    const IIDS: &'static [Guid] = &[IID_ID3D12_STATE_OBJECT_PROPERTIES];
}

/// Slot 0 on `StateObjectX`: `QueryInterface` supporting `ID3D12StateObjectProperties` tear-off.
unsafe extern "win64" fn state_object_query_interface(
    this: *mut StateObjectXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if ppv_out.is_null() {
            return E_POINTER;
        }
        if !ppv_out.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            // SAFETY: `ppv_out` verified non-null and aligned above.
            unsafe { ppv_out.write(std::ptr::null_mut()) };
            return E_INVALIDARG;
        };
        // SAFETY: `riid` is validated inside `checked_ref` / `matches_iid`.
        if let Some(&iid) = unsafe { checked_ref(riid) }
            && iid == IID_ID3D12_STATE_OBJECT_PROPERTIES
        {
            let tear_off = ComObject::new_boxed(
                &STATE_OBJECT_PROPS_VTABLE,
                StateObjectPropertiesXInner {
                    shared: Arc::clone(&obj.inner.shared),
                },
            );
            // SAFETY: `ppv_out` verified non-null and aligned above.
            unsafe { ppv_out.write(Box::into_raw(tear_off).cast()) };
            return S_OK;
        }
        // SAFETY: `riid` is null or readable.
        if unsafe { matches_iid(riid, StateObjectXInner::IIDS) } {
            obj.saturating_add_ref();
            // SAFETY: `ppv_out` verified non-null and aligned above.
            unsafe { ppv_out.write(this.cast()) };
            return S_OK;
        }
        // SAFETY: `ppv_out` verified non-null and aligned above.
        unsafe { ppv_out.write(std::ptr::null_mut()) };
        E_NOINTERFACE
    })
}

/// Slot 7 on `StateObjectX`: `ID3D12DeviceChild::GetDevice`.
unsafe extern "win64" fn state_object_get_device(
    this: *mut StateObjectXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&obj.inner.shared.device);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { crate::device::hand_out_device_from_state(state, riid, ppv_out) }
    })
}

/// Slot 0 on `StateObjectPropertiesX`: `QueryInterface` with round-trip back to `ID3D12StateObject`.
unsafe extern "win64" fn state_object_props_query_interface(
    this: *mut StateObjectPropertiesXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if ppv_out.is_null() {
            return E_POINTER;
        }
        if !ppv_out.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            // SAFETY: `ppv_out` verified non-null and aligned above.
            unsafe { ppv_out.write(std::ptr::null_mut()) };
            return E_INVALIDARG;
        };
        // SAFETY: `riid` is null or readable.
        if unsafe { matches_iid(riid, StateObjectPropertiesXInner::IIDS) } {
            obj.saturating_add_ref();
            // SAFETY: `ppv_out` verified non-null and aligned above.
            unsafe { ppv_out.write(this.cast()) };
            return S_OK;
        }
        // SAFETY: `riid` is null or readable.
        if unsafe { matches_iid(riid, StateObjectXInner::IIDS) } {
            let parent = ComObject::new_boxed(
                &STATE_OBJECT_VTABLE,
                StateObjectXInner {
                    shared: Arc::clone(&obj.inner.shared),
                },
            );
            // SAFETY: `ppv_out` verified non-null and aligned above.
            unsafe { ppv_out.write(Box::into_raw(parent).cast()) };
            return S_OK;
        }
        // SAFETY: `ppv_out` verified non-null and aligned above.
        unsafe { ppv_out.write(std::ptr::null_mut()) };
        E_NOINTERFACE
    })
}

/// Slot 3 on `StateObjectPropertiesX`: `GetShaderIdentifier(p_export_name) -> *const c_void`.
unsafe extern "win64" fn state_object_props_get_shader_identifier(
    this: *mut StateObjectPropertiesXObject,
    p_export_name: *const u16,
) -> *const c_void {
    ffi_guard(std::ptr::null(), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return std::ptr::null();
        };
        // SAFETY: `p_export_name` is validated for non-null/alignment and scanned boundedly.
        let Some(name) = (unsafe { read_utf16_export_name(p_export_name) }) else {
            return std::ptr::null();
        };
        if name.is_empty() {
            return std::ptr::null();
        }
        obj.inner.shared.shader_identifier_ptr(&name)
    })
}

/// Slot 4 on `StateObjectPropertiesX`: `GetShaderStackSize(p_export_name) -> u64`.
unsafe extern "win64" fn state_object_props_get_shader_stack_size(
    this: *mut StateObjectPropertiesXObject,
    p_export_name: *const u16,
) -> u64 {
    ffi_guard(0, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(_obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        // SAFETY: `p_export_name` is validated for non-null/alignment and scanned boundedly.
        let Some(name) = (unsafe { read_utf16_export_name(p_export_name) }) else {
            return 0;
        };
        if name.is_empty() {
            0
        } else {
            DEFAULT_SHADER_STACK_SIZE_BYTES
        }
    })
}

/// Slot 5 on `StateObjectPropertiesX`: `GetPipelineStackSize() -> u64`.
unsafe extern "win64" fn state_object_props_get_pipeline_stack_size(
    this: *mut StateObjectPropertiesXObject,
) -> u64 {
    ffi_guard(0, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        obj.inner.shared.pipeline_stack_size.load(Ordering::Acquire)
    })
}

/// Slot 6 on `StateObjectPropertiesX`: `SetPipelineStackSize(pipeline_stack_size_in_bytes)`.
unsafe extern "win64" fn state_object_props_set_pipeline_stack_size(
    this: *mut StateObjectPropertiesXObject,
    pipeline_stack_size_in_bytes: u64,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner
                .shared
                .pipeline_stack_size
                .store(pipeline_stack_size_in_bytes, Ordering::Release);
        }
    });
}

/// Static vtable for [`StateObjectXObject`] (`ID3D12StateObject`).
pub static STATE_OBJECT_VTABLE: StateObjectVtable =
    VtableBuilder::<{ state_object_slots::TABLE_LEN }>::new_d3d12_object::<StateObjectXInner>()
        .with_slot(0, state_object_query_interface as VtableSlot)
        .with_slot(
            state_object_slots::GET_DEVICE,
            state_object_get_device as VtableSlot,
        )
        .build();

/// Static vtable for [`StateObjectPropertiesXObject`] (`ID3D12StateObjectProperties`).
pub static STATE_OBJECT_PROPS_VTABLE: StateObjectPropsVtable =
    VtableBuilder::<{ state_object_props_slots::TABLE_LEN }>::new_iunknown::<
        StateObjectPropertiesXInner,
    >()
    .with_slot(0, state_object_props_query_interface as VtableSlot)
    .with_slot(
        state_object_props_slots::GET_SHADER_IDENTIFIER,
        state_object_props_get_shader_identifier as VtableSlot,
    )
    .with_slot(
        state_object_props_slots::GET_SHADER_STACK_SIZE,
        state_object_props_get_shader_stack_size as VtableSlot,
    )
    .with_slot(
        state_object_props_slots::GET_PIPELINE_STACK_SIZE,
        state_object_props_get_pipeline_stack_size as VtableSlot,
    )
    .with_slot(
        state_object_props_slots::SET_PIPELINE_STACK_SIZE,
        state_object_props_set_pipeline_stack_size as VtableSlot,
    )
    .build();

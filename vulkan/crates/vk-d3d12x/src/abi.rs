//! Dual-era Xbox console ABI layout definitions (`Newer` vs `Older` `-2` shift) and
//! declarative `const` vtable builder.
//!
//! Matches Plan v5.1 §3.2, v4.1 Triage §1.7, `docs/d3d12_xs_console_abi.md`, and
//! `d3d12/crates/leonida-gpu/src/{list,queue,device,fence}.rs`:
//! - **`QueueX`:** Newer layout shifts slots `>= 14` (older) by `+2` (i.e. Older is `-2` from Newer:
//!   `Signal` 16/14, `Wait` 17/15, `GetTimestampFrequency` 18/16, `CopyPageMappingsBatchX` 31/29,
//!   `PresentX` 32/30).
//! - **`ListX`:** Newer layout shifts slots `>= 59` (older) by `+2` (i.e. Older is `-2` from Newer:
//!   `ExecuteIndirect` 61/59, `CopyMemoryToMemoryX` 62/60, `OMSetDepthBounds` 70/68,
//!   `WriteValue32/64` 71-72/69-70, `WaitValue32/64` 73-74/71-72, `DispatchX` 80/78,
//!   `CopyTextureRegionX` 85/83, `CopyResourceX` 86/84, `DispatchMesh` 129/127,
//!   `FullPipelineSync` 131-132/129-130, `ResetX` 139/137), plus newer-only slots
//!   `142` (`OMSetSampleMaskX`), `146` (`Barrier`), and `148` (`AllocateUploadMemory`).

use crate::com::{
    ComClass, ComObject, RawVtable, VtableSlot, com_add_ref, com_query_interface, com_release,
    object_get_private_data, object_set_name, object_set_private_data,
    object_set_private_data_interface, unimplemented_vtable_slot,
};

/// Xbox console D3D12-X ABI era controlling queue (14+) and command list (59+) slot offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ConsoleAbiEra {
    /// Newer Xbox Series SDK layout (default for retail 2024–2026 titles / `ID3D12Device11`).
    #[default]
    Newer,
    /// Older 2020-era Xbox layout (`-2` slot shift on `QueueX` slots 14+ and `ListX` slots 59+).
    Older,
}

impl ConsoleAbiEra {
    /// Translates an **older-era** `QueueX` slot index into the slot index for `self`.
    ///
    /// Slots `< 14` are identical in both eras; slots `>= 14` shift `+2` in `Newer`.
    #[inline]
    pub const fn queue_slot(self, older_slot: usize) -> usize {
        match self {
            Self::Older => older_slot,
            Self::Newer => {
                if older_slot >= 14 {
                    older_slot + 2
                } else {
                    older_slot
                }
            }
        }
    }

    /// Translates an **older-era** `ListX` slot index into the slot index for `self`.
    ///
    /// Slots `< 57` are identical in both eras; slots `>= 57` (`SetPredication`, `EndEvent`,
    /// `ExecuteIndirect`, `CopyMemoryToMemoryX`, value ops, tail methods) shift `+2` in `Newer`.
    #[inline]
    pub const fn list_slot(self, older_slot: usize) -> usize {
        match self {
            Self::Older => older_slot,
            Self::Newer => {
                if older_slot >= 57 {
                    older_slot + 2
                } else {
                    older_slot
                }
            }
        }
    }

    /// Returns `true` for [`ConsoleAbiEra::Newer`].
    #[inline]
    pub const fn is_newer(self) -> bool {
        matches!(self, Self::Newer)
    }
}

/// Declarative compile-time vtable builder populating `IUnknown` (0–2) and `ID3D12Object` (3–6)
/// automatically with `extern "win64"` methods.
pub struct VtableBuilder<const N: usize> {
    slots: [VtableSlot; N],
}

const MAX_DIAG_VTABLE_SLOTS: usize = 160;

macro_rules! diag_unimpl_table {
    ($t:ty; $($idx:literal),* $(,)?) => {
        [$(unimplemented_vtable_slot::<$t, $idx> as VtableSlot),*]
    };
}

const fn make_diag_unimpl_table<T: ComClass>() -> [VtableSlot; MAX_DIAG_VTABLE_SLOTS] {
    diag_unimpl_table!(
        T;
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
        48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
        64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
        80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
        96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
        112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
        128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143,
        144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159
    )
}

impl<const N: usize> VtableBuilder<N> {
    /// Starts a new vtable filled with per-slot [`unimplemented_vtable_slot`] thunks and standard
    /// `IUnknown` slots 0–2 (without `ID3D12Object` slots 3–6) for COM interfaces inheriting
    /// directly from `IUnknown` (e.g. `ID3DBlob`, `ID3D12StateObjectProperties`).
    pub const fn new_iunknown<T: ComClass>() -> Self {
        assert!(N <= MAX_DIAG_VTABLE_SLOTS);
        let full = make_diag_unimpl_table::<T>();
        let mut slots = [full[0]; N];
        let mut i = 0;
        while i < N {
            slots[i] = full[i];
            i += 1;
        }
        slots[0] = com_query_interface::<RawVtable<N>, T> as VtableSlot;
        slots[1] = com_add_ref::<RawVtable<N>, T> as VtableSlot;
        slots[2] = com_release::<RawVtable<N>, T> as VtableSlot;
        Self { slots }
    }

    /// Starts a new vtable filled with per-slot [`unimplemented_vtable_slot`] thunks and standard
    /// `IUnknown` / `ID3D12Object` slots 0–6 for `ComObject<RawVtable<N>, T>`.
    pub const fn new_d3d12_object<T: ComClass>() -> Self {
        assert!(N <= MAX_DIAG_VTABLE_SLOTS);
        let full = make_diag_unimpl_table::<T>();
        let mut slots = [full[0]; N];
        let mut i = 0;
        while i < N {
            slots[i] = full[i];
            i += 1;
        }
        slots[0] = com_query_interface::<RawVtable<N>, T> as VtableSlot;
        slots[1] = com_add_ref::<RawVtable<N>, T> as VtableSlot;
        slots[2] = com_release::<RawVtable<N>, T> as VtableSlot;
        slots[3] = object_get_private_data as VtableSlot;
        slots[4] = object_set_private_data as VtableSlot;
        slots[5] = object_set_private_data_interface as VtableSlot;
        slots[6] = object_set_name as VtableSlot;
        Self { slots }
    }

    /// Sets an exact unshifted vtable slot.
    pub const fn with_slot(mut self, slot: usize, func: VtableSlot) -> Self {
        self.slots[slot] = func;
        self
    }

    /// Sets a queue vtable slot using its older-era index, automatically applying `+2` for
    /// `era == ConsoleAbiEra::Newer` when `older_slot >= 14`.
    pub const fn with_queue_slot(
        mut self,
        era: ConsoleAbiEra,
        older_slot: usize,
        func: VtableSlot,
    ) -> Self {
        self.slots[era.queue_slot(older_slot)] = func;
        self
    }

    /// Sets a command-list vtable slot using its older-era index, automatically applying `+2` for
    /// `era == ConsoleAbiEra::Newer` when `older_slot >= 59`.
    pub const fn with_list_slot(
        mut self,
        era: ConsoleAbiEra,
        older_slot: usize,
        func: VtableSlot,
    ) -> Self {
        self.slots[era.list_slot(older_slot)] = func;
        self
    }

    /// Finalizes the [`RawVtable<N>`].
    pub const fn build(self) -> RawVtable<N> {
        RawVtable(self.slots)
    }
}

/// `ID3D12DeviceX` vtable slot indices (v5.1 §3.2 & v4.1 Triage §1.7).
pub mod device_slots {
    pub const TABLE_LEN: usize = 160;
    pub const GET_NODE_COUNT: usize = 7;
    pub const CREATE_COMMAND_QUEUE: usize = 8;
    pub const CREATE_COMMAND_ALLOCATOR: usize = 9;
    pub const CREATE_GRAPHICS_PIPELINE_STATE: usize = 10;
    pub const CREATE_COMPUTE_PIPELINE_STATE: usize = 11;
    pub const CREATE_COMMAND_LIST: usize = 12;
    pub const CHECK_FEATURE_SUPPORT: usize = 13;
    pub const CREATE_DESCRIPTOR_HEAP: usize = 14;
    pub const GET_DESCRIPTOR_HANDLE_INCREMENT_SIZE: usize = 15;
    pub const CREATE_ROOT_SIGNATURE: usize = 16;
    pub const CREATE_CONSTANT_BUFFER_VIEW: usize = 17;
    pub const CREATE_SHADER_RESOURCE_VIEW: usize = 18;
    pub const CREATE_UNORDERED_ACCESS_VIEW: usize = 19;
    pub const CREATE_RENDER_TARGET_VIEW: usize = 20;
    pub const CREATE_DEPTH_STENCIL_VIEW: usize = 21;
    pub const CREATE_SAMPLER: usize = 22;
    pub const COPY_DESCRIPTORS: usize = 23;
    pub const COPY_DESCRIPTORS_SIMPLE: usize = 24;
    pub const GET_RESOURCE_ALLOCATION_INFO: usize = 25;
    pub const GET_CUSTOM_HEAP_PROPERTIES: usize = 26;
    pub const CREATE_COMMITTED_RESOURCE: usize = 27;
    pub const CREATE_HEAP: usize = 28;
    pub const CREATE_PLACED_RESOURCE: usize = 29;
    pub const CREATE_FENCE: usize = 36;
    pub const GET_DEVICE_REMOVED_REASON: usize = 37;
    pub const GET_COPYABLE_FOOTPRINTS: usize = 38;
    pub const CREATE_QUERY_HEAP: usize = 39;
    pub const CREATE_COMMAND_SIGNATURE: usize = 41;
    pub const CREATE_PLACED_RESOURCE_X: usize = 44;
    pub const CREATE_COMMAND_QUEUE_X: usize = 48;
    pub const CREATE_DERIVED_PIPELINE_STATE: usize = 55;
    pub const SERIALIZE_GRAPHICS_PIPELINE_STATE_X: usize = 56;
    pub const DESERIALIZE_GRAPHICS_PIPELINE_STATE_X: usize = 57;
    pub const CREATE_GRAPHICS_PIPELINE_STATE_X: usize = 60;
    pub const CREATE_SAMPLER_X: usize = 61;
    pub const CREATE_COMPUTE_PIPELINE_STATE_X: usize = 62;
    pub const SERIALIZE_COMPUTE_PIPELINE_STATE_X: usize = 66;
    pub const DESERIALIZE_COMPUTE_PIPELINE_STATE_X: usize = 67;
    pub const SET_DEBUG_ERROR_FILTER_X: usize = 69;
    pub const CREATE_PLACED_SHADER_RESOURCE_VIEW_X: usize = 70;
    pub const CREATE_PLACED_UNORDERED_ACCESS_VIEW_X: usize = 71;
    pub const CREATE_COMMAND_LIST_X: usize = 73;
    pub const REGISTER_PAGE_POOL_X: usize = 74;
    pub const UNREGISTER_PAGE_POOL_X: usize = 75;
    pub const CREATE_COMMITTED_RESOURCE_X: usize = 76;
    pub const SET_FRAME_INTERVAL_X: usize = 78;
    pub const SCHEDULE_FRAME_EVENT_X: usize = 79;
    pub const WAIT_FRAME_EVENT_X: usize = 80;
    pub const GET_FRAME_STATISTICS_X: usize = 81;
    pub const CREATE_PIPELINE_STATE_STREAM: usize = 86;
    pub const CREATE_STATE_OBJECT: usize = 101;
    pub const GET_RESOURCE_ALLOCATION_INFO_2: usize = 108;
    pub const CREATE_COMMITTED_RESOURCE_3: usize = 127;
    pub const DEVICE_QUERY_X: usize = 132;
    pub const CREATE_PLACED_RESOURCE_AT_ADDRESS_X: usize = 133;
}

/// `ID3D12PipelineState` console slot indices (`docs/d3d12_command_objects.md:554-572`).
pub mod pso_slots {
    pub const TABLE_LEN: usize = 16;
    pub const GET_DEVICE: usize = 7;
    pub const GET_CACHED_BLOB: usize = 8;
    /// Console compute scratch-size blob query returning a 4-byte zero `ID3DBlob`.
    pub const GET_COMPUTE_SCRATCH_BLOB_X: usize = 11;
}

/// `ID3D12StateObject` slot indices.
pub mod state_object_slots {
    pub const TABLE_LEN: usize = 12;
    pub const GET_DEVICE: usize = 7;
}

/// `ID3D12StateObjectProperties` slot indices (inherits directly from `IUnknown`,
/// matching `ID3D12StateObjectPropertiesVtbl`: GetPipelineStackSize = 5, SetPipelineStackSize = 6).
pub mod state_object_props_slots {
    pub const TABLE_LEN: usize = 8;
    pub const GET_SHADER_IDENTIFIER: usize = 3;
    pub const GET_SHADER_STACK_SIZE: usize = 4;
    pub const GET_PIPELINE_STACK_SIZE: usize = 5;
    pub const SET_PIPELINE_STACK_SIZE: usize = 6;
}

/// `ID3DBlob` / `ID3D10Blob` slot indices (inherits directly from `IUnknown`).
pub mod blob_slots {
    pub const TABLE_LEN: usize = 8;
    pub const GET_BUFFER_POINTER: usize = 3;
    pub const GET_BUFFER_SIZE: usize = 4;
}

/// `ID3D12Fence` / `ID3D12Fence1` + Console Slot 12 indices.
pub mod fence_slots {
    pub const TABLE_LEN: usize = 24;
    pub const GET_DEVICE: usize = 7;
    pub const GET_COMPLETED_VALUE: usize = 8;
    pub const SET_EVENT_ON_COMPLETION: usize = 9;
    pub const SIGNAL: usize = 10;
    pub const GET_CREATION_FLAGS: usize = 11;
    /// Console addressable `*const AtomicU64` completed value word (`0x60`).
    pub const GET_COMPLETED_VALUE_ADDRESS: usize = 12;
}

/// `ID3D12DescriptorHeap` console slot indices (scalar `RAX` handles at 9 and 10).
pub mod heap_slots {
    pub const TABLE_LEN: usize = 16;
    pub const GET_DEVICE: usize = 7;
    pub const GET_DESC: usize = 8;
    pub const GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START: usize = 9;
    pub const GET_GPU_DESCRIPTOR_HANDLE_FOR_HEAP_START: usize = 10;
}

/// `ID3D12Heap` memory heap slot indices.
pub mod heap_mem_slots {
    pub const TABLE_LEN: usize = 16;
    pub const GET_DEVICE: usize = 7;
    pub const GET_DESC: usize = 8;
}

/// `ID3D12Resource` slot indices.
pub mod resource_slots {
    pub const TABLE_LEN: usize = 24;
    pub const GET_DEVICE: usize = 7;
    pub const MAP: usize = 8;
    pub const UNMAP: usize = 9;
    pub const GET_DESC: usize = 10;
    pub const GET_GPU_VIRTUAL_ADDRESS: usize = 11;
    pub const WRITE_TO_SUBRESOURCE: usize = 12;
    pub const READ_FROM_SUBRESOURCE: usize = 13;
    pub const GET_HEAP_PROPERTIES: usize = 14;
}

/// `ID3D12CommandAllocator` slot indices.
pub mod allocator_slots {
    pub const TABLE_LEN: usize = 16;
    pub const GET_DEVICE: usize = 7;
    pub const RESET: usize = 8;
    /// Console-only `ID3D12CommandAllocator::SetAllocatorCallbackX(callback, context, ...)`.
    pub const SET_ALLOCATOR_CALLBACK_X: usize = 9;
}

/// `ID3D12CommandQueue` slot indices (older base indices; use [`ConsoleAbiEra::queue_slot`]).
pub mod queue_slots {
    pub const TABLE_LEN: usize = 40;
    pub const GET_DEVICE: usize = 7;
    pub const EXECUTE_COMMAND_LISTS: usize = 10;
    pub const SET_MARKER: usize = 11;
    pub const BEGIN_EVENT: usize = 12;
    pub const END_EVENT: usize = 13;
    // Newer-era console slots inserted at 14..=15 (causing +2 shift on slots >= 14):
    pub const NEWER_CONSOLE_NOOP_14: usize = 14;
    pub const NEWER_CONSOLE_NOOP_15: usize = 15;
    // Shifted +2 in Newer era:
    pub const OLDER_SIGNAL: usize = 14;
    pub const OLDER_WAIT: usize = 15;
    pub const OLDER_GET_TIMESTAMP_FREQUENCY: usize = 16;
    pub const OLDER_GET_CLOCK_CALIBRATION: usize = 17;
    pub const OLDER_GET_DESC: usize = 18;
    pub const OLDER_SUSPEND_X: usize = 21;
    pub const OLDER_RESUME_X: usize = 22;
    pub const OLDER_SIGNAL_X: usize = 23;
    pub const OLDER_COPY_PAGE_MAPPINGS_BATCH_X: usize = 29;
    pub const OLDER_PRESENT_X: usize = 30;
    pub const OLDER_SIGNAL2_X: usize = 32;
    pub const OLDER_EXECUTE_COMMAND_LISTS_X: usize = 33;
}

/// `ID3D12GraphicsCommandList` slot indices (older base indices; use [`ConsoleAbiEra::list_slot`]).
pub mod list_slots {
    pub const TABLE_LEN: usize = 160;
    pub const GET_DEVICE: usize = 7;
    pub const GET_TYPE: usize = 8;
    pub const CLOSE: usize = 9;
    pub const RESET: usize = 10;
    pub const CLEAR_STATE: usize = 11;
    pub const DRAW_INSTANCED: usize = 12;
    pub const DRAW_INDEXED_INSTANCED: usize = 13;
    pub const DISPATCH: usize = 14;
    pub const COPY_BUFFER_REGION: usize = 15;
    pub const COPY_TEXTURE_REGION: usize = 16;
    pub const COPY_RESOURCE: usize = 17;
    pub const RESOLVE_SUBRESOURCE: usize = 19;
    pub const IA_SET_PRIMITIVE_TOPOLOGY: usize = 20;
    pub const RS_SET_VIEWPORTS: usize = 21;
    pub const RS_SET_SCISSOR_RECTS: usize = 22;
    pub const OM_SET_BLEND_FACTOR: usize = 23;
    pub const OM_SET_STENCIL_REF: usize = 24;
    pub const SET_PIPELINE_STATE: usize = 25;
    pub const RESOURCE_BARRIER: usize = 26;
    pub const BEGIN_QUERY: usize = 28;
    pub const END_QUERY: usize = 29;
    pub const RESOLVE_QUERY_DATA: usize = 30;
    /// Xbox D3D12-X places `ExecuteBundle` at slot 31 (PC slot 27 shifted +4 after queries).
    pub const EXECUTE_BUNDLE: usize = 31;
    pub const SET_DESCRIPTOR_HEAPS: usize = 32;
    pub const SET_COMPUTE_ROOT_SIGNATURE: usize = 33;
    pub const SET_GRAPHICS_ROOT_SIGNATURE: usize = 34;
    pub const SET_COMPUTE_ROOT_DESCRIPTOR_TABLE: usize = 35;
    pub const SET_GRAPHICS_ROOT_DESCRIPTOR_TABLE: usize = 36;
    pub const SET_COMPUTE_ROOT_32BIT_CONSTANT: usize = 37;
    pub const SET_GRAPHICS_ROOT_32BIT_CONSTANT: usize = 38;
    pub const SET_COMPUTE_ROOT_32BIT_CONSTANTS: usize = 39;
    pub const SET_GRAPHICS_ROOT_32BIT_CONSTANTS: usize = 40;
    pub const SET_COMPUTE_ROOT_CBV: usize = 41;
    pub const SET_GRAPHICS_ROOT_CBV: usize = 42;
    pub const SET_COMPUTE_ROOT_SRV: usize = 43;
    pub const SET_GRAPHICS_ROOT_SRV: usize = 44;
    pub const SET_COMPUTE_ROOT_UAV: usize = 45;
    pub const SET_GRAPHICS_ROOT_UAV: usize = 46;
    pub const IA_SET_INDEX_BUFFER: usize = 47;
    pub const IA_SET_VERTEX_BUFFERS: usize = 48;
    pub const SO_SET_TARGETS: usize = 49;
    pub const OM_SET_RENDER_TARGETS: usize = 50;
    pub const CLEAR_DEPTH_STENCIL_VIEW: usize = 51;
    pub const CLEAR_RENDER_TARGET_VIEW: usize = 52;
    pub const CLEAR_UAV_UINT: usize = 53;
    pub const CLEAR_UAV_FLOAT: usize = 54;
    pub const DISCARD_RESOURCE: usize = 55;
    // Shifted +2 in Newer era (>= 57):
    pub const OLDER_SET_PREDICATION: usize = 57;
    pub const OLDER_END_EVENT: usize = 58;
    pub const OLDER_EXECUTE_INDIRECT: usize = 59;
    pub const OLDER_COPY_MEMORY_TO_MEMORY_X: usize = 60;
    pub const OLDER_OM_SET_DEPTH_BOUNDS: usize = 68;
    pub const OLDER_WRITE_VALUE_32: usize = 69;
    pub const OLDER_WRITE_VALUE_64: usize = 70;
    pub const OLDER_WAIT_VALUE_32: usize = 71;
    pub const OLDER_WAIT_VALUE_64: usize = 72;
    /// Pixel-shader depth order hint (Older 73 / Newer 75, `docs/d3d12_xs_console_abi.md` §5.5).
    pub const OLDER_PS_DEPTH_ORDER: usize = 73;
    pub const OLDER_DISPATCH_X: usize = 78;
    pub const OLDER_COPY_TEXTURE_REGION_X: usize = 83;
    pub const OLDER_COPY_RESOURCE_X: usize = 84;
    pub const OLDER_DISPATCH_MESH_X: usize = 98;
    /// Console driver optimization hint (Older 99 / Newer 101).
    pub const OLDER_DRIVER_HINT_X: usize = 99;
    /// Variable-rate shading `RSSetShadingRate` (Older 124 / Newer 126).
    pub const OLDER_RS_SET_SHADING_RATE: usize = 124;
    pub const OLDER_DISPATCH_MESH: usize = 127;
    pub const OLDER_FULL_PIPELINE_SYNC_0: usize = 129;
    pub const OLDER_FULL_PIPELINE_SYNC_1: usize = 130;
    pub const OLDER_RESET_X: usize = 137;
    // Newer-era-only console slots:
    pub const NEWER_OM_SET_SAMPLE_MASK_X: usize = 142;
    pub const NEWER_BARRIER: usize = 146;
    pub const NEWER_OM_SET_FRONT_AND_BACK_STENCIL_REF: usize = 147;
    pub const NEWER_ALLOCATE_UPLOAD_MEMORY: usize = 148;
}

// Compile-time verification of every critical Dual-Era console slot index (Plan v5.1 §3.2).
const _: () = {
    use ConsoleAbiEra::{Newer, Older};

    // QueueX slots (Newer / Older -2 shift at >= 14)
    assert!(Newer.queue_slot(queue_slots::EXECUTE_COMMAND_LISTS) == 10);
    assert!(Older.queue_slot(queue_slots::EXECUTE_COMMAND_LISTS) == 10);
    assert!(Newer.queue_slot(queue_slots::OLDER_SIGNAL) == 16);
    assert!(Older.queue_slot(queue_slots::OLDER_SIGNAL) == 14);
    assert!(Newer.queue_slot(queue_slots::OLDER_WAIT) == 17);
    assert!(Older.queue_slot(queue_slots::OLDER_WAIT) == 15);
    assert!(Newer.queue_slot(queue_slots::OLDER_GET_TIMESTAMP_FREQUENCY) == 18);
    assert!(Older.queue_slot(queue_slots::OLDER_GET_TIMESTAMP_FREQUENCY) == 16);
    assert!(Newer.queue_slot(queue_slots::OLDER_COPY_PAGE_MAPPINGS_BATCH_X) == 31);
    assert!(Older.queue_slot(queue_slots::OLDER_COPY_PAGE_MAPPINGS_BATCH_X) == 29);
    assert!(Newer.queue_slot(queue_slots::OLDER_PRESENT_X) == 32);
    assert!(Older.queue_slot(queue_slots::OLDER_PRESENT_X) == 30);

    // ListX slots (Newer / Older -2 shift at >= 57)
    assert!(list_slots::EXECUTE_BUNDLE == 31);
    assert!(list_slots::SO_SET_TARGETS == 49);
    assert!(list_slots::OM_SET_RENDER_TARGETS == 50);
    assert!(list_slots::CLEAR_DEPTH_STENCIL_VIEW == 51);
    assert!(list_slots::CLEAR_RENDER_TARGET_VIEW == 52);
    assert!(list_slots::CLEAR_UAV_UINT == 53);
    assert!(list_slots::CLEAR_UAV_FLOAT == 54);
    assert!(list_slots::DISCARD_RESOURCE == 55);
    assert!(Newer.list_slot(list_slots::OLDER_SET_PREDICATION) == 59);
    assert!(Older.list_slot(list_slots::OLDER_SET_PREDICATION) == 57);
    assert!(Newer.list_slot(list_slots::OLDER_END_EVENT) == 60);
    assert!(Older.list_slot(list_slots::OLDER_END_EVENT) == 58);
    assert!(Newer.list_slot(list_slots::OLDER_EXECUTE_INDIRECT) == 61);
    assert!(Older.list_slot(list_slots::OLDER_EXECUTE_INDIRECT) == 59);
    assert!(Newer.list_slot(list_slots::OLDER_COPY_MEMORY_TO_MEMORY_X) == 62);
    assert!(Older.list_slot(list_slots::OLDER_COPY_MEMORY_TO_MEMORY_X) == 60);
    assert!(Newer.list_slot(list_slots::OLDER_PS_DEPTH_ORDER) == 75);
    assert!(Older.list_slot(list_slots::OLDER_PS_DEPTH_ORDER) == 73);
    assert!(Newer.list_slot(list_slots::OLDER_DRIVER_HINT_X) == 101);
    assert!(Older.list_slot(list_slots::OLDER_DRIVER_HINT_X) == 99);
    assert!(Newer.list_slot(list_slots::OLDER_RS_SET_SHADING_RATE) == 126);
    assert!(Older.list_slot(list_slots::OLDER_RS_SET_SHADING_RATE) == 124);
    assert!(Newer.list_slot(list_slots::OLDER_OM_SET_DEPTH_BOUNDS) == 70);
    assert!(Older.list_slot(list_slots::OLDER_OM_SET_DEPTH_BOUNDS) == 68);
    assert!(Newer.list_slot(list_slots::OLDER_WRITE_VALUE_32) == 71);
    assert!(Older.list_slot(list_slots::OLDER_WRITE_VALUE_32) == 69);
    assert!(Newer.list_slot(list_slots::OLDER_WRITE_VALUE_64) == 72);
    assert!(Older.list_slot(list_slots::OLDER_WRITE_VALUE_64) == 70);
    assert!(Newer.list_slot(list_slots::OLDER_WAIT_VALUE_32) == 73);
    assert!(Older.list_slot(list_slots::OLDER_WAIT_VALUE_32) == 71);
    assert!(Newer.list_slot(list_slots::OLDER_WAIT_VALUE_64) == 74);
    assert!(Older.list_slot(list_slots::OLDER_WAIT_VALUE_64) == 72);
    assert!(Newer.list_slot(list_slots::OLDER_DISPATCH_X) == 80);
    assert!(Older.list_slot(list_slots::OLDER_DISPATCH_X) == 78);
    assert!(Newer.list_slot(list_slots::OLDER_COPY_TEXTURE_REGION_X) == 85);
    assert!(Older.list_slot(list_slots::OLDER_COPY_TEXTURE_REGION_X) == 83);
    assert!(Newer.list_slot(list_slots::OLDER_COPY_RESOURCE_X) == 86);
    assert!(Older.list_slot(list_slots::OLDER_COPY_RESOURCE_X) == 84);
    assert!(Newer.list_slot(list_slots::OLDER_DISPATCH_MESH) == 129);
    assert!(Older.list_slot(list_slots::OLDER_DISPATCH_MESH) == 127);
    assert!(Newer.list_slot(list_slots::OLDER_FULL_PIPELINE_SYNC_0) == 131);
    assert!(Older.list_slot(list_slots::OLDER_FULL_PIPELINE_SYNC_0) == 129);
    assert!(Newer.list_slot(list_slots::OLDER_FULL_PIPELINE_SYNC_1) == 132);
    assert!(Older.list_slot(list_slots::OLDER_FULL_PIPELINE_SYNC_1) == 130);
    assert!(Newer.list_slot(list_slots::OLDER_RESET_X) == 139);
    assert!(Older.list_slot(list_slots::OLDER_RESET_X) == 137);
    assert!(list_slots::NEWER_OM_SET_SAMPLE_MASK_X == 142);
    assert!(list_slots::NEWER_BARRIER == 146);
    assert!(list_slots::NEWER_OM_SET_FRONT_AND_BACK_STENCIL_REF == 147);
    assert!(list_slots::NEWER_ALLOCATE_UPLOAD_MEMORY == 148);
};

/// Helper to call an `extern "win64"` vtable slot on a [`ComObject`] in tests.
///
/// # Safety
/// Caller must ensure `obj` is valid, `slot_idx` is in bounds, and `F` matches the exact
/// `extern "win64"` function signature at `slot_idx`.
#[inline]
pub unsafe fn vtable_fn<const N: usize, T, F: Copy>(
    obj: *mut ComObject<RawVtable<N>, T>,
    slot_idx: usize,
) -> F {
    const {
        assert!(
            std::mem::size_of::<F>() == std::mem::size_of::<*const ()>(),
            "vtable_fn target type F must be a thin function pointer",
        );
    }
    // SAFETY: Caller guarantees `obj` is valid and `F` matches the slot's function signature.
    let ptr = unsafe { (*obj).vtable.0[slot_idx] };
    // SAFETY: Verified at compile time that `size_of::<F>() == size_of::<*const ()>()`.
    unsafe { std::mem::transmute_copy::<*const (), F>(&ptr) }
}

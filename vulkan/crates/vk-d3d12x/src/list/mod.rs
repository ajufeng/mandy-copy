//! `ListX` (`ID3D12GraphicsCommandList`) console inline header (`+0x18..+0x544` plus 1024 B tail
//! guard past `+0x564`), [`vk_cmd_ir::CommandRecorder`] state bridge, allocator-owned upload slab
//! lifetime management, and dual-era (`Newer` / `Older`) vtables.

pub(crate) mod transfers;
pub(crate) mod vtable_console;
pub(crate) mod vtable_core;

pub use vtable_console::{LIST_VTABLE_NEWER, LIST_VTABLE_OLDER, list_vtable_for_era};

use std::mem::offset_of;
use std::sync::Arc;

use parking_lot::Mutex;
use vk_cmd_ir::{
    CommandListType, CommandRecorder, CompareOp, DepthStencilView, DescriptorHeapBinding,
    DescriptorHeapsBinding, ExecuteIndirectDesc, GpuVa, IndexBufferView, IndexFormat,
    PipelineBindPoint, PipelineId, PipelineSyncFlags, PredicationOp, PrimitiveTopology,
    QueryHeapId, QueryKind, RecordedCommandList, RenderTargetView, ResolveQueryDesc,
    RootSignatureId, ScissorRect, ValueSize, VertexBufferView, Viewport, WriteValueFlags,
};

use crate::abi::list_slots;
use crate::com::{ComClass, ComObject, ComPtr, RawVtable};
use crate::ffi::{checked_ref, checked_slice};
use crate::objects::{
    AllocatorVtable, AllocatorXInner, AllocatorXObject, CmdSigXObject, HeapXObject, PsoXObject,
    QueryHeapXObject, ResourceXObject, RootSigXObject, UploadSlabPool,
};
use crate::state::DeviceState;
use crate::types::{
    D3d12CpuDescriptorHandle, D3d12IndexBufferView, D3d12Rect, D3d12VertexBufferView,
    D3d12Viewport, E_FAIL, E_INVALIDARG, GRAPHICS_COMMAND_LIST_IIDS, Guid, HResult, S_OK,
};

/// Consistent non-colliding dword stride per root parameter index across root tables, root
/// CBV/SRV/UAV views, root 32-bit constants, and indirect command signatures.
pub const ROOT_PARAM_STRIDE_DWORDS: u32 = 4;

/// Xbox `DispatchX` flag indicating `(x, y, z)` specify total thread dimensions rather than
/// threadgroup counts (`D3D12XBOX_DISPATCH_FLAG_THREAD_DIMENSIONS = 0x20`).
pub const DISPATCH_X_FLAG_THREAD_DIMENSIONS: u32 = 0x20;

/// Type alias for the `ListX` vtable (`160` slots).
pub type ListVtable = RawVtable<{ list_slots::TABLE_LEN }>;
/// Type alias for a `ListX` COM object.
pub type ListXObject = ComObject<ListVtable, ListXInner>;

/// Console inline header fields placed immediately at `+0x10` inside [`ListXObject`].
///
/// Matches measured Xbox Series offsets (`docs/d3d12_xs_console_abi.md` §5.1 and
/// `d3d12/crates/leonida-gpu/src/list.rs:100-148`):
/// `+0x18` `write_ptr == buffer_end` (`+0x30`), `+0x28` `dispatch_limit`,
/// `+0x140` `dirty_flag`, `+0x141` `pipeline_flag`, `+0x143` `runtime_flag`,
/// `+0x344` `compute_root_headers`, `+0x544` `pipeline_record`, followed by a 1024-byte
/// `newer_reserved` tail guard (`+0x564..+0x964`) protecting Rust-owned fields from newer Xbox
/// SDK inline helpers that touch offsets past `+0x564`.
#[repr(C)]
pub struct ConsoleListInlineHeader {
    pub list_type: u32,
    pub _pad0: u32,
    pub write_ptr: u64,
    pub plain_limit: u64,
    pub dispatch_limit: u64,
    pub buffer_end: u64,
    pub api_limit: u64,
    pub reserved_state: [u8; 0x100],
    pub dirty_flag: u8,
    pub pipeline_flag: u8,
    pub _pad_flag: u8,
    pub runtime_flag: u8,
    pub graphics_root_headers: [u32; 128],
    pub compute_root_headers: [u32; 128],
    pub pipeline_record: [u32; 8],
    /// 1024-byte tail guard (`+0x564..+0x964`) insulating Rust-owned fields from newer console
    /// inline SDK writes past `+0x564`.
    pub newer_reserved: [u32; 256],
    pub _pad_tail: u32,
}

impl ConsoleListInlineHeader {
    /// Creates a zeroed console inline header with the `write_ptr == buffer_end == 0` sentinel.
    pub fn new(list_type: CommandListType) -> Self {
        Self {
            list_type: list_type as u32,
            _pad0: 0,
            write_ptr: 0,
            plain_limit: 0,
            dispatch_limit: 0,
            buffer_end: 0,
            api_limit: 0,
            reserved_state: [0; 0x100],
            dirty_flag: 0,
            pipeline_flag: 0,
            _pad_flag: 0,
            runtime_flag: 0,
            graphics_root_headers: [0; 128],
            compute_root_headers: [0; 128],
            pipeline_record: [0; 8],
            newer_reserved: [0; 256],
            _pad_tail: 0,
        }
    }
}

type ClosedSnapshotEntry = (
    Arc<RecordedCommandList>,
    Option<ComPtr<AllocatorVtable, AllocatorXInner>>,
);

/// Payload of a `ListX` COM object (`#[repr(C)]` with [`ConsoleListInlineHeader`] first).
#[repr(C)]
pub struct ListXInner {
    /// Console SDK inline writer header (`+0x10..+0x968`).
    pub header: ConsoleListInlineHeader,
    pub device: Arc<DeviceState>,
    pub list_type: CommandListType,
    pub recorder: Mutex<CommandRecorder>,
    pub active_allocator: Mutex<Option<ComPtr<AllocatorVtable, AllocatorXInner>>>,
    pub last_closed: Mutex<Option<ClosedSnapshotEntry>>,
    /// Fallback upload slab pool used only when a caller passes a null `AllocatorX`.
    /// Retired (never reset in place) on `ListX::Reset` so in-flight GPU uploads remain valid.
    pub fallback_uploads: Mutex<UploadSlabPool>,
    retired_fallback_uploads: Mutex<Vec<UploadSlabPool>>,
    /// Bound compute PSO local workgroup size `[x, y, z]` used by `DispatchX` when
    /// [`DISPATCH_X_FLAG_THREAD_DIMENSIONS`] (`0x20`) is set (defaults to `[1, 1, 1]`).
    bound_compute_workgroup_size: Mutex<[u32; 3]>,
    /// Currently bound graphics root signature (`SetGraphicsRootSignature`, slot 34).
    bound_graphics_root_sig: Mutex<Option<RootSignatureId>>,
    /// Currently bound compute root signature (`SetComputeRootSignature`, slot 33).
    bound_compute_root_sig: Mutex<Option<RootSignatureId>>,
}

// Compile-time assertions verifying EVERY measured Xbox console inline header offset!
const _: () = {
    assert!(offset_of!(ListXObject, vtable) == 0x00);
    assert!(offset_of!(ListXObject, object_flags) == 0x08);
    assert!(offset_of!(ListXObject, ref_count) == 0x0C);
    assert!(offset_of!(ListXObject, inner) == 0x10);
    let base = offset_of!(ListXObject, inner) + offset_of!(ListXInner, header);
    assert!(base + offset_of!(ConsoleListInlineHeader, list_type) == 0x10);
    assert!(base + offset_of!(ConsoleListInlineHeader, write_ptr) == 0x18);
    assert!(base + offset_of!(ConsoleListInlineHeader, plain_limit) == 0x20);
    assert!(base + offset_of!(ConsoleListInlineHeader, dispatch_limit) == 0x28);
    assert!(base + offset_of!(ConsoleListInlineHeader, buffer_end) == 0x30);
    assert!(base + offset_of!(ConsoleListInlineHeader, api_limit) == 0x38);
    assert!(base + offset_of!(ConsoleListInlineHeader, dirty_flag) == 0x140);
    assert!(base + offset_of!(ConsoleListInlineHeader, pipeline_flag) == 0x141);
    assert!(base + offset_of!(ConsoleListInlineHeader, runtime_flag) == 0x143);
    assert!(base + offset_of!(ConsoleListInlineHeader, graphics_root_headers) == 0x144);
    assert!(base + offset_of!(ConsoleListInlineHeader, compute_root_headers) == 0x344);
    assert!(base + offset_of!(ConsoleListInlineHeader, pipeline_record) == 0x544);
    assert!(base + offset_of!(ConsoleListInlineHeader, newer_reserved) == 0x564);
    assert!(offset_of!(ListXObject, inner) + offset_of!(ListXInner, device) >= 0x964);
};

impl ComClass for ListXInner {
    const NAME: &'static str = "ListX";
    const IIDS: &'static [Guid] = GRAPHICS_COMMAND_LIST_IIDS;
}

impl Drop for ListXInner {
    fn drop(&mut self) {
        if self.recorder.get_mut().is_open()
            && let Some(ref alloc) = *self.active_allocator.get_mut()
        {
            alloc.inner.on_list_closed();
        }
    }
}

impl ListXInner {
    /// Creates an open [`ListXInner`] backed by `vk_cmd_ir::CommandRecorder` and optionally bound
    /// to `allocator` (retaining a COM reference and incrementing its open-list count).
    ///
    /// # Safety
    /// `allocator` must be null or point to a valid live [`AllocatorXObject`].
    pub unsafe fn new(
        device: Arc<DeviceState>,
        list_type: CommandListType,
        allocator: *mut AllocatorXObject,
        initial_pso: Option<PipelineId>,
    ) -> Result<Self, HResult> {
        let active_allocator = if allocator.is_null() {
            None
        } else {
            // SAFETY: Validated for non-null and alignment.
            let Some(alloc_ref) = (unsafe { checked_ref(allocator) }) else {
                return Err(E_INVALIDARG);
            };
            if alloc_ref.inner.list_type != list_type {
                return Err(E_INVALIDARG);
            }
            // SAFETY: Validated live `AllocatorXObject`; acquires a COM reference.
            let ptr = unsafe { ComPtr::from_raw_addref(allocator) }.ok_or(E_INVALIDARG)?;
            ptr.inner.on_list_opened();
            Some(ptr)
        };
        let mut recorder = CommandRecorder::new(list_type);
        if let Some(pso) = initial_pso
            && recorder.reset_with_pipeline(Some(pso)).is_err()
        {
            if let Some(ref alloc) = active_allocator {
                alloc.inner.on_list_closed();
            }
            return Err(E_INVALIDARG);
        }
        Ok(Self {
            header: ConsoleListInlineHeader::new(list_type),
            device,
            list_type,
            recorder: Mutex::new(recorder),
            active_allocator: Mutex::new(active_allocator),
            last_closed: Mutex::new(None),
            fallback_uploads: Mutex::new(UploadSlabPool::default()),
            retired_fallback_uploads: Mutex::new(Vec::new()),
            bound_compute_workgroup_size: Mutex::new([1, 1, 1]),
            bound_graphics_root_sig: Mutex::new(None),
            bound_compute_root_sig: Mutex::new(None),
        })
    }

    /// Returns the currently bound graphics root signature ID, if any.
    #[inline]
    pub fn bound_graphics_root_signature(&self) -> Option<RootSignatureId> {
        *self.bound_graphics_root_sig.lock()
    }

    /// Returns the currently bound compute root signature ID, if any.
    #[inline]
    pub fn bound_compute_root_signature(&self) -> Option<RootSignatureId> {
        *self.bound_compute_root_sig.lock()
    }

    /// Resolves the push-constant user-SGPR dword offset for `root_parameter_index`.
    pub(crate) fn resolve_root_param_offset(&self, is_compute: bool, root_parameter_index: u32) -> u32 {
        let console = self
            .device
            .console_extended_descriptor_heap
            .load(std::sync::atomic::Ordering::Acquire);
        let rs_id = if is_compute { *self.bound_compute_root_sig.lock() } else { *self.bound_graphics_root_sig.lock() };
        let layouts = self.device.root_sig_layouts.lock();
        crate::root_sig_layout::resolve_param_sgpr_offset(
            console,
            is_compute,
            rs_id.and_then(|id| layouts.get(&id)).map(|v| v.as_ref()),
            root_parameter_index,
            ROOT_PARAM_STRIDE_DWORDS,
        )
    }

    /// Updates the tracked bound compute workgroup size (sanitizing zero lanes to `1`).
    #[inline]
    pub(crate) fn set_compute_workgroup_size(&self, wg: [u32; 3]) {
        *self.bound_compute_workgroup_size.lock() = [wg[0].max(1), wg[1].max(1), wg[2].max(1)];
    }

    /// Returns the most recently closed immutable [`RecordedCommandList`] snapshot, if any.
    pub fn closed_snapshot(&self) -> Option<Arc<RecordedCommandList>> {
        self.last_closed.lock().as_ref().map(|(s, _)| Arc::clone(s))
    }

    /// Returns the most recently closed snapshot paired with the `AllocatorX` that owns its
    /// upload slab memory (for `QueueX::ExecuteCommandLists` submission lifetime tracking).
    pub(crate) fn closed_snapshot_with_allocator(&self) -> Option<ClosedSnapshotEntry> {
        self.last_closed
            .lock()
            .as_ref()
            .map(|(s, a)| (Arc::clone(s), a.clone()))
    }

    /// Seals the open recorder and caches the resulting `Arc<RecordedCommandList>`.
    pub fn close(&self) -> HResult {
        let mut rec = self.recorder.lock();
        match rec.close() {
            Ok(snapshot) => {
                let alloc = self.active_allocator.lock().clone();
                if let Some(ref a) = alloc {
                    a.inner.on_list_closed();
                }
                *self.last_closed.lock() = Some((snapshot, alloc));
                S_OK
            }
            Err(_) => E_FAIL,
        }
    }

    /// Resets a **closed** recorder for a new command stream (optionally switching `allocator`
    /// and binding `initial_pso`).
    ///
    /// Rejects already-open lists with `E_FAIL`, clears stale `last_closed`, and NEVER resets the
    /// prior allocator's upload slabs (preserving in-flight GPU uploads until `AllocatorX::Reset`).
    pub(crate) fn reset(&self, allocator: *mut AllocatorXObject, pso: *mut PsoXObject) -> HResult {
        let (initial_pso, next_compute_wg) = if pso.is_null() {
            (None, [1, 1, 1])
        } else {
            // SAFETY: Validated for non-null and alignment.
            let Some(p) = (unsafe { checked_ref(pso) }) else {
                return E_INVALIDARG;
            };
            let wg = if p.inner.bind_point == PipelineBindPoint::Compute {
                p.inner.compute_workgroup_size
            } else {
                [1, 1, 1]
            };
            (Some(p.inner.id), wg)
        };
        let new_alloc = if allocator.is_null() {
            None
        } else {
            // SAFETY: Validated for non-null and alignment.
            let Some(alloc_ref) = (unsafe { checked_ref(allocator) }) else {
                return E_INVALIDARG;
            };
            if alloc_ref.inner.list_type != self.list_type {
                return E_INVALIDARG;
            }
            // SAFETY: Validated live `AllocatorXObject`; acquires a COM reference.
            let Some(ptr) = (unsafe { ComPtr::from_raw_addref(allocator) }) else {
                return E_INVALIDARG;
            };
            Some(ptr)
        };

        let mut rec = self.recorder.lock();
        if rec.is_open() {
            return E_FAIL;
        }
        if self.list_type == CommandListType::Copy && initial_pso.is_some() {
            return E_INVALIDARG;
        }
        // Clear `last_closed` BEFORE `rec.reset_with_pipeline(...)` so `CommandAllocator::acquire`
        // sees a unique `Arc` reference and recycles the slab on the very first `Reset` after `Close`.
        *self.last_closed.lock() = None;
        if rec.reset_with_pipeline(initial_pso).is_err() {
            return E_INVALIDARG;
        }
        if let Some(ref a) = new_alloc {
            a.inner.on_list_opened();
        } else {
            // Retain prior non-empty fallback upload slabs untouched so previously submitted
            // commands keep reading valid bytes until this `ListX` drops.
            let mut fb = self.fallback_uploads.lock();
            if !fb.is_empty() {
                let old = std::mem::take(&mut *fb);
                self.retired_fallback_uploads.lock().push(old);
            }
        }
        *self.active_allocator.lock() = new_alloc;
        self.set_compute_workgroup_size(next_compute_wg);
        *self.bound_graphics_root_sig.lock() = None;
        *self.bound_compute_root_sig.lock() = None;
        S_OK
    }

    /// Resets dynamic pipeline state mid-recording (`ID3D12GraphicsCommandList::ClearState`,
    /// slot 11) WITHOUT discarding previously recorded commands or upload slabs.
    pub(crate) fn clear_state(&self, pso: *mut PsoXObject) {
        let mut rec = self.recorder.lock();
        if !rec.is_open() {
            return;
        }
        let _ = rec.set_sample_mask_raw(u64::MAX);
        let _ = rec.set_predication(GpuVa::NULL, PredicationOp::EqualZero);
        let _ = rec.set_render_targets(&[], None);
        // D3D12 spec (`ID3D12GraphicsCommandList::ClearState`): blend factor defaults to `[1.0; 4]`.
        let _ = rec.set_blend_factor([1.0; 4]);
        let _ = rec.set_stencil_ref(0);
        let _ = rec.set_depth_bounds(0.0, 1.0);
        let _ = rec.set_graphics_root_signature(RootSignatureId(0));
        let _ = rec.set_compute_root_signature(RootSignatureId(0));
        *self.bound_graphics_root_sig.lock() = None;
        *self.bound_compute_root_sig.lock() = None;
        self.set_compute_workgroup_size([1, 1, 1]);
        // SAFETY: Validated for non-null and alignment.
        if let Some(p) = unsafe { checked_ref(pso) } {
            match p.inner.bind_point {
                PipelineBindPoint::Graphics => {
                    let _ = rec.set_graphics_pipeline(p.inner.id);
                }
                PipelineBindPoint::Compute => {
                    self.set_compute_workgroup_size(p.inner.compute_workgroup_size);
                    let _ = rec.set_compute_pipeline(p.inner.id);
                }
            }
        }
    }

    /// Allocates host-visible upload memory from the currently bound `AllocatorX`'s slab pool
    /// (or an isolated fallback pool if created without an allocator).
    pub(crate) fn allocate_upload_memory(&self, size_bytes: usize, alignment: usize) -> *mut u8 {
        if size_bytes == 0 {
            return std::ptr::null_mut();
        }
        if let Some(alloc) = self.active_allocator.lock().clone() {
            alloc.inner.uploads.lock().allocate(size_bytes, alignment)
        } else {
            self.fallback_uploads.lock().allocate(size_bytes, alignment)
        }
    }

    /// Records `SetPipelineState` (dispatching graphics vs compute by PSO bind point).
    pub(crate) fn record_set_pipeline(&self, pso: *mut PsoXObject) {
        // SAFETY: Validated for non-null and alignment.
        let Some(p) = (unsafe { checked_ref(pso) }) else {
            return;
        };
        let (id, bind_point, wg) = (p.inner.id, p.inner.bind_point, p.inner.compute_workgroup_size);
        let mut rec = self.recorder.lock();
        match bind_point {
            PipelineBindPoint::Graphics => {
                let _ = rec.set_graphics_pipeline(id);
            }
            PipelineBindPoint::Compute => {
                self.set_compute_workgroup_size(wg);
                let _ = rec.set_compute_pipeline(id);
            }
        }
    }

    /// Records console `DispatchX(x, y, z, flags)` (Newer slot 80 / Older slot 78).
    ///
    /// When `flags & DISPATCH_X_FLAG_THREAD_DIMENSIONS (0x20) != 0`, `(x, y, z)` represent total
    /// thread counts and are ceiling-divided (`div_ceil`) by the currently bound compute PSO's
    /// local workgroup size (falling back to `[1, 1, 1]` when unknown).
    pub(crate) fn record_dispatch_x(&self, x: u32, y: u32, z: u32, flags: u32) {
        let (gx, gy, gz) = if (flags & DISPATCH_X_FLAG_THREAD_DIMENSIONS) != 0 {
            let [wx, wy, wz] = *self.bound_compute_workgroup_size.lock();
            (
                x.div_ceil(wx.max(1)),
                y.div_ceil(wy.max(1)),
                z.div_ceil(wz.max(1)),
            )
        } else {
            (x, y, z)
        };
        let _ = self.recorder.lock().dispatch(gx, gy, gz);
    }

    /// Records `SetComputeRootSignature` (slot 33) or `SetGraphicsRootSignature` (slot 34).
    pub(crate) fn record_set_root_signature(&self, is_compute: bool, root_sig: *mut RootSigXObject) {
        let id = if root_sig.is_null() {
            None
        } else {
            // SAFETY: Validated for non-null and alignment.
            let Some(rs) = (unsafe { checked_ref(root_sig) }) else {
                return;
            };
            Some(rs.inner.id)
        };
        let raw_id = id.unwrap_or(RootSignatureId(0));
        let mut rec = self.recorder.lock();
        if !rec.is_open() {
            return;
        }
        if is_compute {
            *self.bound_compute_root_sig.lock() = id;
            let _ = rec.set_compute_root_signature(raw_id);
        } else {
            *self.bound_graphics_root_sig.lock() = id;
            let _ = rec.set_graphics_root_signature(raw_id);
        }
    }

    /// Records `SetDescriptorHeaps` (slot 32).
    pub(crate) fn record_set_descriptor_heaps(&self, count: u32, pp_heaps: *const *mut HeapXObject) {
        // SAFETY: Validated for non-null, alignment, and bounds.
        let Some(slice) = (unsafe { checked_slice(pp_heaps, count as usize) }) else {
            return;
        };
        if slice.is_empty() {
            return;
        }
        let mut binding = DescriptorHeapsBinding::default();
        for &ptr in slice {
            // SAFETY: Validated for non-null and alignment.
            let Some(h_obj) = (unsafe { checked_ref(ptr) }) else {
                continue;
            };
            let h = &h_obj.inner;
            if let Some(kind) = h.shader_kind() {
                let entry = DescriptorHeapBinding {
                    heap: h.id,
                    kind,
                    gpu_va: GpuVa(h.start_va),
                    num_descriptors: h.desc.num_descriptors,
                    stride_bytes: h.stride_bytes,
                };
                match kind {
                    vk_cmd_ir::DescriptorHeapKind::CbvSrvUav => binding.cbv_srv_uav = Some(entry),
                    vk_cmd_ir::DescriptorHeapKind::Sampler => binding.sampler = Some(entry),
                }
            }
        }
        let _ = self.recorder.lock().set_descriptor_heaps(binding);
    }

    /// Records `OMSetRenderTargets` (slot 50), synchronously snapshotting CPU descriptors.
    pub(crate) fn record_om_set_render_targets(
        &self,
        num_rtvs: u32,
        p_rtvs: *const D3d12CpuDescriptorHandle,
        rts_single_handle: i32,
        p_dsv: *const D3d12CpuDescriptorHandle,
    ) {
        let views = self.device.views.lock();
        let mut rtv_list = Vec::with_capacity((num_rtvs as usize).min(8));
        if num_rtvs > 0 && !p_rtvs.is_null() {
            let clamped = (num_rtvs as usize).min(8);
            if rts_single_handle != 0 {
                // SAFETY: Validated for non-null and alignment.
                if let Some(base_h) = unsafe { checked_ref(p_rtvs) } {
                    let step = u64::from(crate::types::XBOX_RTV_DESCRIPTOR_SIZE);
                    for i in 0..clamped {
                        let va = base_h.ptr.saturating_add((i as u64) * step);
                        rtv_list.push(views.get_rtv(va).unwrap_or(RenderTargetView {
                            base_va: GpuVa(va),
                            ..RenderTargetView::default()
                        }));
                    }
                }
            } else {
                // SAFETY: Validated for non-null, alignment, and `isize::MAX` bounds.
                if let Some(slice) = unsafe { checked_slice(p_rtvs, clamped) } {
                    for h in slice {
                        rtv_list.push(views.get_rtv(h.ptr).unwrap_or(RenderTargetView {
                            base_va: GpuVa(h.ptr),
                            ..RenderTargetView::default()
                        }));
                    }
                }
            }
        }
        // SAFETY: Validated for non-null and alignment.
        let dsv = unsafe { checked_ref(p_dsv) }.map(|h| {
            views.get_dsv(h.ptr).unwrap_or(DepthStencilView {
                base_va: GpuVa(h.ptr),
                ..DepthStencilView::default()
            })
        });
        drop(views);
        let _ = self.recorder.lock().set_render_targets(&rtv_list, dsv);
    }

    /// Records `ExecuteIndirect` (slot 61 / older 59).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_execute_indirect(
        &self,
        cmd_sig: *mut CmdSigXObject,
        max_command_count: u32,
        arg_buffer: *mut ResourceXObject,
        arg_buffer_offset: u64,
        count_buffer: *mut ResourceXObject,
        count_buffer_offset: u64,
    ) {
        if max_command_count == 0 {
            return;
        }
        // SAFETY: Validated for non-null and alignment.
        let (Some(sig_obj), Some(arg_obj)) = (
            unsafe { checked_ref(cmd_sig) },
            unsafe { checked_ref(arg_buffer) },
        ) else {
            return;
        };
        let sig = &sig_obj.inner;
        let arg_va = GpuVa(arg_obj.inner.gpu_va.0.saturating_add(arg_buffer_offset));
        // SAFETY: Validated for non-null and alignment.
        let count_va = unsafe { checked_ref(count_buffer) }
            .map(|c| GpuVa(c.inner.gpu_va.0.saturating_add(count_buffer_offset)));
        let desc = ExecuteIndirectDesc {
            signature: sig.id,
            kind: sig.kind,
            max_command_count,
            arg_buffer_va: arg_va,
            arg_stride_bytes: sig.byte_stride,
            draw_arg_offset_bytes: sig.draw_arg_offset_bytes,
            count_buffer_va: count_va,
            root_args: vk_cmd_ir::SliceRef::EMPTY,
        };
        let _ = self.recorder.lock().execute_indirect(desc, &sig.root_args);
    }

    /// Records `ExecuteBundle` (slot 27).
    pub(crate) fn record_execute_bundle(&self, bundle: *mut ListXObject) {
        // SAFETY: Validated for non-null and alignment.
        let Some(bundle_obj) = (unsafe { checked_ref(bundle) }) else {
            return;
        };
        let Some(snapshot) = bundle_obj.inner.closed_snapshot() else {
            return;
        };
        let _ = self.recorder.lock().execute_bundle(&snapshot);
    }

    /// Records `ResolveQueryData` (slot 30).
    pub(crate) fn record_resolve_query_data(
        &self,
        heap: *mut QueryHeapXObject,
        query_type: u32,
        start_index: u32,
        num_queries: u32,
        dst_buffer: *mut ResourceXObject,
        aligned_offset: u64,
    ) {
        if num_queries == 0 {
            return;
        }
        // SAFETY: Validated for non-null and alignment.
        let (Some(h_obj), Some(dst_obj)) = (
            unsafe { checked_ref(heap) },
            unsafe { checked_ref(dst_buffer) },
        ) else {
            return;
        };
        let dst_va = GpuVa(dst_obj.inner.gpu_va.0.saturating_add(aligned_offset));
        let _ = self.recorder.lock().resolve_query_data(ResolveQueryDesc {
            heap: h_obj.inner.id,
            kind: decode_query_kind(query_type),
            start_index,
            count: num_queries,
            dst_va,
        });
    }

    /// Records `BeginQuery` / `EndQuery` (slots 28–29).
    pub(crate) fn record_query_mark(
        &self,
        begin: bool,
        heap: *mut QueryHeapXObject,
        query_type: u32,
        index: u32,
    ) {
        // SAFETY: Validated for non-null and alignment.
        let heap_id = unsafe { checked_ref(heap) }.map_or(QueryHeapId(0), |h| h.inner.id);
        let kind = decode_query_kind(query_type);
        let mut rec = self.recorder.lock();
        if begin {
            let _ = rec.begin_query(heap_id, kind, index);
        } else {
            let _ = rec.end_query(heap_id, kind, index);
        }
    }

    /// Records `SetPredication` (slot 31).
    pub(crate) fn record_set_predication(&self, buffer: *mut ResourceXObject, offset: u64, op: u32) {
        // SAFETY: Validated for non-null and alignment.
        let va = unsafe { checked_ref(buffer) }
            .map_or(GpuVa::NULL, |b| GpuVa(b.inner.gpu_va.0.saturating_add(offset)));
        let pred_op = match op {
            1 => PredicationOp::NotEqualZero,
            _ => PredicationOp::EqualZero,
        };
        let _ = self.recorder.lock().set_predication(va, pred_op);
    }

    /// Records `WriteValue32` / `WriteValue64` (slots 71–72 / older 69–70).
    pub(crate) fn record_write_value(&self, va: u64, value: u64, size: ValueSize, flags: u32) {
        let ir_flags = if size == ValueSize::U64 {
            match flags {
                1 => WriteValueFlags::GpuTimestamp,
                2 => WriteValueFlags::QpcTimestamp,
                _ => WriteValueFlags::Immediate,
            }
        } else {
            WriteValueFlags::Immediate
        };
        let _ = self
            .recorder
            .lock()
            .write_value(GpuVa(va), value, size, ir_flags);
    }

    /// Records `WaitValue32` / `WaitValue64` (slots 73–74 / older 71–72).
    ///
    /// Skips `D3D12_COMPARISON_FUNC_ALWAYS` (`8`, always satisfied) and warns+skips `NEVER` (`1`).
    pub(crate) fn record_wait_value(&self, va: u64, comparison: u32, reference: u64, size: ValueSize) {
        if comparison == 8 {
            return;
        }
        if comparison == 1 {
            tracing::warn!(va = format_args!("{va:#x}"), "WaitValue called with D3D12_COMPARISON_FUNC_NEVER; skipping");
            return;
        }
        let op = decode_d3d_comparison(comparison);
        let mask = match size {
            ValueSize::U32 => u32::MAX as u64,
            ValueSize::U64 => u64::MAX,
        };
        let _ = self
            .recorder
            .lock()
            .wait_value(GpuVa(va), reference, mask, op, size);
    }

    /// Records `FullPipelineSync` (slots 131–132 / older 129–130).
    pub(crate) fn record_full_pipeline_sync(&self, raw_mask: u32) {
        let flags = PipelineSyncFlags {
            raw_mask,
            sync_indirect_args: true,
        };
        let _ = self.recorder.lock().global_pipeline_sync(flags);
    }

    /// Records `RSSetViewports` (slot 21).
    pub(crate) fn record_viewports(&self, count: u32, p_viewports: *const D3d12Viewport) {
        // SAFETY: Validated for non-null, alignment, and bounds.
        let Some(slice) = (unsafe { checked_slice(p_viewports, count as usize) }) else {
            return;
        };
        if slice.is_empty() {
            return;
        }
        let vps: Vec<Viewport> = slice
            .iter()
            .map(|v| Viewport {
                x: v.top_left_x,
                y: v.top_left_y,
                width: v.width,
                height: v.height,
                min_depth: v.min_depth,
                max_depth: v.max_depth,
            })
            .collect();
        let _ = self.recorder.lock().set_viewports(&vps);
    }

    /// Records `RSSetScissorRects` (slot 22).
    pub(crate) fn record_scissors(&self, count: u32, p_rects: *const D3d12Rect) {
        // SAFETY: Validated for non-null, alignment, and bounds.
        let Some(slice) = (unsafe { checked_slice(p_rects, count as usize) }) else {
            return;
        };
        if slice.is_empty() {
            return;
        }
        let rects: Vec<ScissorRect> = slice.iter().map(convert_rect).collect();
        let _ = self.recorder.lock().set_scissors(&rects);
    }

    /// Records `IASetIndexBuffer` (slot 47).
    pub(crate) fn record_index_buffer(&self, view: *const D3d12IndexBufferView) {
        // SAFETY: Validated for non-null and alignment.
        let Some(&v) = (unsafe { checked_ref(view) }) else {
            return;
        };
        let format = match v.format {
            57 => IndexFormat::U16,
            _ => IndexFormat::U32,
        };
        let _ = self.recorder.lock().set_index_buffer(IndexBufferView {
            va: GpuVa(v.buffer_location),
            size_bytes: v.size_in_bytes,
            format,
        });
    }

    /// Records `IASetVertexBuffers` (slot 48).
    pub(crate) fn record_vertex_buffers(
        &self,
        start_slot: u32,
        num_views: u32,
        p_views: *const D3d12VertexBufferView,
    ) {
        // SAFETY: Validated for non-null, alignment, and bounds.
        let Some(slice) = (unsafe { checked_slice(p_views, num_views as usize) }) else { return; };
        if slice.is_empty() { return; }
        let vbs: Vec<VertexBufferView> = slice.iter().map(|v| VertexBufferView {
            va: GpuVa(v.buffer_location),
            size_bytes: v.size_in_bytes,
            stride_bytes: v.stride_in_bytes,
        }).collect();
        let _ = self.recorder.lock().set_vertex_buffers(start_slot, &vbs);
    }

    /// Records `IASetPrimitiveTopology` (slot 20).
    pub(crate) fn record_topology(&self, raw: u32) {
        if let Some(topo) = PrimitiveTopology::from_d3d_raw(raw) {
            let _ = self.recorder.lock().set_primitive_topology(topo);
        }
    }
}

/// Converts a `D3d12Rect` to `vk_cmd_ir::ScissorRect`.
#[inline]
pub fn convert_rect(r: &D3d12Rect) -> ScissorRect {
    ScissorRect { left: r.left, top: r.top, right: r.right, bottom: r.bottom }
}

fn decode_query_kind(raw: u32) -> QueryKind {
    match raw { 0 => QueryKind::Occlusion, 1 => QueryKind::BinaryOcclusion, 2 => QueryKind::Timestamp, _ => QueryKind::PipelineStatistics }
}

/// Maps `D3D12_COMPARISON_FUNC` (`2..=7`) to [`vk_cmd_ir::CompareOp`].
pub const fn decode_d3d_comparison(raw: u32) -> CompareOp {
    match raw { 2 => CompareOp::Lt, 3 => CompareOp::Eq, 4 => CompareOp::Le, 5 => CompareOp::Gt, 6 => CompareOp::Ne, _ => CompareOp::Ge }
}

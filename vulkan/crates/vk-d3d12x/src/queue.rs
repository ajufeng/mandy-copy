//! `QueueX` (`ID3D12CommandQueue`) supporting both `Newer` and `Older` (`-2` shift at slot 14+)
//! console vtable layouts, submission-point [`vk_memory::SubmissionSnapshot`] capture under
//! a single pre-lock [`vk_memory::SubmitCredits`] permit (even across multi-segment `WaitValue`
//! lists), and non-blocking enqueue into [`vk_scheduler`].

use std::ffi::c_void;
use std::mem::offset_of;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use smallvec::SmallVec;
use vk_backend::QueueRole;
use vk_cmd_ir::{CommandListType, RecordedCommandList};
use vk_memory::{FrameHandle, MAP_FLAG_IS_MEM_MAPPED, PAGE_SIZE};
use vk_present::{PresentSync, decide_present_sync};
use vk_scheduler::{LogicalQueueId, SchedulerHandle};

use crate::abi::{ConsoleAbiEra, VtableBuilder, queue_slots};
use crate::com::{ComClass, ComObject, ComPtr, RawVtable, VtableSlot};
use crate::fence::FenceXObject;
use crate::ffi::{checked_ref, checked_slice, checked_write, ffi_guard};
use crate::list::ListXObject;
use crate::objects::{AllocatorVtable, AllocatorXInner};
use crate::state::{DeviceState, PresentEvent};
use crate::types::{
    D3d12CommandQueueDesc, D3d12XboxPageMappingBatch, D3d12XboxPresentParameters,
    D3d12XboxPresentPlaneParameters, DXGI_ERROR_DEVICE_REMOVED, E_FAIL, E_INVALIDARG, Guid,
    HResult, IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_DEVICE_CHILD, IID_ID3D12_OBJECT,
    IID_ID3D12_PAGEABLE, S_OK,
};

/// Defensive cap on total pages processed in a single `CopyPageMappingsBatchX` call (64 GiB).
const MAX_BATCH_PAGES: u64 = 1 << 20;

/// Type alias for a recorded list paired with its owning `AllocatorX` (for lifetime tracking).
type SubmittedListItem = (
    Arc<RecordedCommandList>,
    Option<ComPtr<AllocatorVtable, AllocatorXInner>>,
);

/// Type alias for the `QueueX` vtable (`40` slots).
pub type QueueVtable = RawVtable<{ queue_slots::TABLE_LEN }>;
/// Type alias for a `QueueX` COM object.
pub type QueueXObject = ComObject<QueueVtable, QueueXInner>;

/// Payload of an Xbox `ID3D12CommandQueue` (`#[repr(C)]` placing `queue_type` at `+0x10`).
#[repr(C)]
pub struct QueueXInner {
    /// Console titles read the queue's command list type directly at `+0x10`.
    pub queue_type: u32,
    pub _pad0: u32,
    pub desc: D3d12CommandQueueDesc,
    pub role: QueueRole,
    /// Independent logical gate lane ID so distinct `QueueX` instances of the same `QueueRole`
    /// (e.g., multiple compute queues) never block each other's `WaitValue` gates.
    pub logical_queue_id: LogicalQueueId,
    pub device: Arc<DeviceState>,
    pub submitted_lists: AtomicU64,
    pub presents: AtomicU64,
}

// Console binary layout check: `queue_type` MUST sit at `+0x10`.
const _: () = {
    assert!(offset_of!(QueueXObject, vtable) == 0x00);
    assert!(offset_of!(QueueXObject, inner) == 0x10);
    assert!(offset_of!(QueueXObject, inner) + offset_of!(QueueXInner, queue_type) == 0x10);
};

impl ComClass for QueueXInner {
    const NAME: &'static str = "QueueX";
    const IIDS: &'static [Guid] = &[
        IID_ID3D12_COMMAND_QUEUE,
        IID_ID3D12_PAGEABLE,
        IID_ID3D12_DEVICE_CHILD,
        IID_ID3D12_OBJECT,
    ];
}

impl QueueXInner {
    /// Creates a new [`QueueXInner`] for `desc`.
    pub fn new(device: Arc<DeviceState>, desc: D3d12CommandQueueDesc) -> Self {
        let list_type = match desc.queue_type {
            2 => CommandListType::Compute,
            3 => CommandListType::Copy,
            _ => CommandListType::Direct,
        };
        let role = QueueRole::from_command_list_type(list_type);
        let logical_queue_id = device.alloc_logical_queue_id();
        Self {
            queue_type: desc.queue_type,
            _pad0: 0,
            desc,
            role,
            logical_queue_id,
            device,
            submitted_lists: AtomicU64::new(0),
            presents: AtomicU64::new(0),
        }
    }

    /// Executes `lists` non-blockingly under a single pre-lock `SubmitCredits` permit per list
    /// (covering all `WaitValue` segments without self-deadlock), capturing an immutable host-RAM
    /// `SubmissionSnapshot` via `vk-memory` when attached.
    pub fn execute_lists(&self, lists: &[Arc<RecordedCommandList>]) {
        let pairs: Vec<SubmittedListItem> = lists.iter().map(|l| (Arc::clone(l), None)).collect();
        self.execute_lists_with_allocators(&pairs);
    }

    pub(crate) fn execute_lists_with_allocators(&self, lists: &[SubmittedListItem]) {
        if lists.is_empty() || self.device.is_device_lost() {
            return;
        }
        if self.device.command_replay.is_none() && self.device.scheduler.is_none() {
            self.submitted_lists
                .fetch_add(lists.len() as u64, Ordering::Relaxed);
            return;
        }

        for (list, alloc_opt) in lists {
            self.submitted_lists.fetch_add(1, Ordering::Relaxed);
            let snapshot = if let Some(ref addr_space) = self.device.address_space {
                // Step 1: Acquire ONE pre-lock credit for the entire (possibly multi-segment) list.
                let Ok(permit) = addr_space.submit_credits().acquire() else {
                    self.device.mark_device_lost();
                    return;
                };
                // Step 2: Capture immutable SubmissionSnapshot under L3 (zero GPU waits).
                let Ok(snap) = addr_space.capture_submission_snapshot(permit) else {
                    self.device.mark_device_lost();
                    return;
                };
                Some(snap)
            } else {
                None
            };

            // Step 3: Replay into live Vulkan command buffers when `command_replay` is wired,
            // otherwise fall back to pure scheduler enqueue (standalone `vk-d3d12x` tests).
            let submit_res = if let Some(ref replay) = self.device.command_replay {
                replay.submit_recorded_list_on_lane(
                    self.role,
                    self.logical_queue_id,
                    Arc::clone(list),
                    snapshot,
                )
            } else if let Some(ref sched) = self.device.scheduler {
                sched
                    .submit_recorded_list_on_lane(
                        self.role,
                        self.logical_queue_id,
                        Arc::clone(list),
                        SmallVec::new(),
                        snapshot,
                    )
                    .map(|sv| sv.into_vec())
            } else {
                return;
            };

            match submit_res {
                Ok(receipts) => {
                    if let Some(alloc) = alloc_opt {
                        alloc.inner.track_submissions(receipts);
                    }
                }
                Err(err) if err.is_device_lost() => {
                    self.device.mark_device_lost();
                    return;
                }
                Err(_) => return,
            }
        }
    }
}

/// Returns the static `QueueX` vtable for `era`.
#[inline]
pub fn queue_vtable_for_era(era: ConsoleAbiEra) -> &'static QueueVtable {
    match era {
        ConsoleAbiEra::Newer => &QUEUE_VTABLE_NEWER,
        ConsoleAbiEra::Older => &QUEUE_VTABLE_OLDER,
    }
}

unsafe extern "win64" fn queue_get_device(
    this: *mut QueueXObject,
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

/// Slot 10: `ID3D12CommandQueue::ExecuteCommandLists`.
unsafe extern "win64" fn queue_execute_command_lists(
    this: *mut QueueXObject,
    num_lists: u32,
    pp_lists: *const *mut ListXObject,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(queue_obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        // SAFETY: Validated for non-null, alignment, and `isize::MAX` bounds.
        let Some(ptrs) = (unsafe { checked_slice(pp_lists, num_lists as usize) }) else {
            return;
        };
        if ptrs.is_empty() {
            return;
        }
        let mut items = Vec::with_capacity(ptrs.len());
        for &p in ptrs {
            // SAFETY: Validated for non-null and alignment.
            if let Some(list_obj) = unsafe { checked_ref(p) }
                && let Some(pair) = list_obj.inner.closed_snapshot_with_allocator()
            {
                items.push(pair);
            }
        }
        crate::d3d12_trace_v!(
            "QueueX({:?})::ExecuteCommandLists count={} valid={}",
            queue_obj.inner.role,
            num_lists,
            items.len()
        );
        queue_obj.inner.execute_lists_with_allocators(&items);
    });
}

/// Slot 35 (Older 33): `ExecuteCommandListsX(num_lists, pp_lists, frame_token, flags)`.
unsafe extern "win64" fn queue_execute_command_lists_x(
    this: *mut QueueXObject,
    num_lists: u32,
    pp_lists: *const *mut ListXObject,
    _frame_token: u64,
    _flags: u32,
) {
    // SAFETY: Forwards validated pointers to `queue_execute_command_lists` (which has `ffi_guard`).
    unsafe { queue_execute_command_lists(this, num_lists, pp_lists) };
}

unsafe extern "win64" fn queue_debug_marker(
    _this: *mut QueueXObject,
    _metadata: u32,
    _p_data: *const c_void,
    _size: u32,
) {
}

unsafe extern "win64" fn queue_end_event(_this: *mut QueueXObject) {}

/// Slot 16 (Older 14): `ID3D12CommandQueue::Signal`.
unsafe extern "win64" fn queue_signal(
    this: *mut QueueXObject,
    fence: *mut FenceXObject,
    value: u64,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(q), Some(f)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(fence) })
        else {
            return E_INVALIDARG;
        };
        let (inner, fence_inner) = (&q.inner, &f.inner);
        if inner.device.is_device_lost() {
            return DXGI_ERROR_DEVICE_REMOVED;
        }
        if let Some(ref sched) = inner.device.scheduler {
            match sched.enqueue_fence_signal_on_lane(
                inner.role,
                inner.logical_queue_id,
                fence_inner.id,
                value,
            ) {
                Ok(_receipt) => {
                    fence_inner.notify_gpu_signal_queued();
                    S_OK
                }
                Err(err) if err.is_device_lost() => {
                    inner.device.mark_device_lost();
                    DXGI_ERROR_DEVICE_REMOVED
                }
                Err(_) => DXGI_ERROR_DEVICE_REMOVED,
            }
        } else {
            fence_inner.signal_cpu(value)
        }
    })
}

/// Slot 25 (Older 23): `SignalX(fence, value, flags)`.
unsafe extern "win64" fn queue_signal_x(
    this: *mut QueueXObject,
    fence: *mut FenceXObject,
    value: u64,
    _flags: u32,
) -> HResult {
    // SAFETY: Forwards validated pointers to `queue_signal`.
    unsafe { queue_signal(this, fence, value) }
}

/// Slot 34 (Older 32): `Signal2X(fence, value, bottom, top)` matching
/// `d3d12/crates/leonida-gpu/src/queue.rs:881-887`.
unsafe extern "win64" fn queue_signal2_x(
    this: *mut QueueXObject,
    fence: *mut FenceXObject,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HResult {
    // SAFETY: Forwards validated pointers and signal value to `queue_signal`.
    unsafe { queue_signal(this, fence, value) }
}

/// Slot 17 (Older 15): `ID3D12CommandQueue::Wait`.
unsafe extern "win64" fn queue_wait(
    this: *mut QueueXObject,
    fence: *mut FenceXObject,
    value: u64,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(q), Some(f)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(fence) })
        else {
            return E_INVALIDARG;
        };
        let (inner, fence_inner) = (&q.inner, &f.inner);
        if inner.device.is_device_lost() {
            return DXGI_ERROR_DEVICE_REMOVED;
        }
        if let Some(ref sched) = inner.device.scheduler {
            match sched.enqueue_fence_wait_on_lane(
                inner.role,
                inner.logical_queue_id,
                fence_inner.id,
                value,
            ) {
                Ok(_receipt) => S_OK,
                Err(err) if err.is_device_lost() => {
                    inner.device.mark_device_lost();
                    DXGI_ERROR_DEVICE_REMOVED
                }
                Err(_) => DXGI_ERROR_DEVICE_REMOVED,
            }
        } else {
            S_OK
        }
    })
}

/// Slot 18 (Older 16): `ID3D12CommandQueue::GetTimestampFrequency`.
unsafe extern "win64" fn queue_get_timestamp_frequency(
    this: *mut QueueXObject,
    p_frequency: *mut u64,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(q) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_frequency, q.inner.device.timestamp_frequency_hz) } {
            return E_INVALIDARG;
        }
        S_OK
    })
}

/// Process-wide monotonic clock epoch for `GetClockCalibration`.
fn clock_calibration_epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// Slot 19 (Older 17): `ID3D12CommandQueue::GetClockCalibration`.
unsafe extern "win64" fn queue_get_clock_calibration(
    this: *mut QueueXObject,
    p_gpu_timestamp: *mut u64,
    p_cpu_timestamp: *mut u64,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(q) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let (gpu_ticks, cpu_ticks) = if let Some((gpu, cpu)) = q
            .inner
            .device
            .command_replay
            .as_ref()
            .and_then(|replay| replay.query_clock_calibration())
        {
            (gpu, cpu)
        } else {
            let elapsed_ns = clock_calibration_epoch().elapsed().as_nanos();
            // Fallback when `VK_KHR/EXT_calibrated_timestamps` is unavailable:
            // QPC runs at 10 MHz (`10_000_000` ticks/sec); GPU ticks scale by `timestamp_frequency_hz`.
            let cpu = ((elapsed_ns / 100) as u64).max(1);
            let freq = u128::from(q.inner.device.timestamp_frequency_hz.max(1));
            let gpu = ((elapsed_ns.saturating_mul(freq) / 1_000_000_000) as u64).max(1);
            (gpu, cpu)
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_gpu_timestamp, gpu_ticks) } {
            return E_INVALIDARG;
        }
        // SAFETY: `checked_write` validates non-null and alignment.
        if !unsafe { checked_write(p_cpu_timestamp, cpu_ticks) } {
            return E_INVALIDARG;
        }
        S_OK
    })
}

/// Console-only queue control no-op returning `S_OK` (Newer slots 14/15, `SuspendX` 23/21,
/// `ResumeX` 24/22 — `docs/d3d12_xs_console_abi.md` §4).
unsafe extern "win64" fn queue_console_noop_ok(
    this: *mut QueueXObject,
    _a0: usize,
    _a1: usize,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        S_OK
    })
}

/// Slot 20 (Older 18): `ID3D12CommandQueue::GetDesc`.
unsafe extern "win64" fn queue_get_desc(
    this: *mut QueueXObject,
    out: *mut D3d12CommandQueueDesc,
) -> *mut D3d12CommandQueueDesc {
    ffi_guard(out, || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(q) = unsafe { checked_ref(this) } {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(out, q.inner.desc) };
        }
        out
    })
}

/// Compact representation of synchronously captured `CopyPageMappingsBatchX` operations.
///
/// Source [`FrameHandle`]s are captured via `AddressSpace::capture_lease` at enqueue time so
/// later guest mutations to the source pool cannot alter deferred mappings, and constant-fill
/// ranges (`kind == 1`) store a single handle instead of expanding per page.
enum PageMappingKind {
    Contiguous(Vec<Option<FrameHandle>>),
    Constant(Option<FrameHandle>),
    Unmap,
}

struct CapturedPageOp {
    dst_va: u64,
    pages: u32,
    kind: PageMappingKind,
}

/// Slot 31 (Older 29): `CopyPageMappingsBatchX(count, batches, pool_va, pool_pages, flags)`.
unsafe extern "win64" fn queue_copy_page_mappings_batch_x(
    this: *mut QueueXObject,
    count: u32,
    p_batches: *const D3d12XboxPageMappingBatch,
    pool_va: u64,
    pool_pages: u32,
    _flags: u32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(q) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let inner = &q.inner;
        if inner.device.is_device_lost() {
            return DXGI_ERROR_DEVICE_REMOVED;
        }
        if count == 0 {
            return S_OK;
        }
        // SAFETY: Validated for non-null, alignment, and `isize::MAX` bounds.
        let Some(batches) = (unsafe { checked_slice(p_batches, count as usize) }) else {
            return E_INVALIDARG;
        };

        let space_ref = inner.device.address_space.as_deref();
        let mut ops = Vec::new();
        let mut total_pages = 0u64;

        for b in batches {
            if b.num_ranges == 0 {
                continue;
            }
            // SAFETY: Validated for non-null, alignment, and `isize::MAX` bounds.
            let Some(ranges) = (unsafe { checked_slice(b.p_ranges, b.num_ranges as usize) }) else {
                return E_INVALIDARG;
            };
            let mut dst = b.destination_va;
            for r in ranges {
                let Some(next_total) = total_pages.checked_add(u64::from(r.page_count)) else {
                    return E_INVALIDARG;
                };
                if next_total > MAX_BATCH_PAGES {
                    return E_INVALIDARG;
                }
                total_pages = next_total;

                let bytes = u64::from(r.page_count).saturating_mul(PAGE_SIZE);
                match r.kind {
                    0 => {
                        // Contiguous pool pages `[start_page .. start_page + page_count)`
                        let Some(end_page) = r.start_page.checked_add(r.page_count) else {
                            return E_INVALIDARG;
                        };
                        if end_page <= pool_pages && r.page_count > 0 {
                            let mut handles = Vec::with_capacity(r.page_count as usize);
                            for k in 0..r.page_count {
                                let src = pool_va
                                    .saturating_add(u64::from(r.start_page + k) * PAGE_SIZE);
                                let h = space_ref.and_then(|s| {
                                    s.capture_lease(src)
                                        .map(|l| FrameHandle::new(l.frame_id, l.frame_gen))
                                });
                                handles.push(h);
                            }
                            ops.push(CapturedPageOp {
                                dst_va: dst,
                                pages: r.page_count,
                                kind: PageMappingKind::Contiguous(handles),
                            });
                        }
                    }
                    1 => {
                        // Constant single pool page repeated `page_count` times (compact, O(1) memory).
                        if r.start_page < pool_pages && r.page_count > 0 {
                            let src = pool_va.saturating_add(u64::from(r.start_page) * PAGE_SIZE);
                            let h = space_ref.and_then(|s| {
                                s.capture_lease(src)
                                    .map(|l| FrameHandle::new(l.frame_id, l.frame_gen))
                            });
                            ops.push(CapturedPageOp {
                                dst_va: dst,
                                pages: r.page_count,
                                kind: PageMappingKind::Constant(h),
                            });
                        }
                    }
                    2 => {
                        // Unmap destination range.
                        if r.page_count > 0 {
                            ops.push(CapturedPageOp {
                                dst_va: dst,
                                pages: r.page_count,
                                kind: PageMappingKind::Unmap,
                            });
                        }
                    }
                    _ => {} // kind == 3: skip
                }
                dst = dst.saturating_add(bytes);
            }
        }

        // Queue behind held work on this queue in strict FIFO order via `vk-scheduler`.
        if let Some(ref sched) = inner.device.scheduler {
            let addr_space = inner.device.address_space.clone();
            let _ = sched.enqueue_deferred_callback_on_lane(
                inner.role,
                inner.logical_queue_id,
                Box::new(move || {
                    apply_page_mapping_ops(addr_space.as_deref(), &ops);
                }),
            );
        } else {
            apply_page_mapping_ops(inner.device.address_space.as_deref(), &ops);
        }
        S_OK
    })
}

fn apply_page_mapping_ops(addr_space: Option<&vk_memory::AddressSpace>, ops: &[CapturedPageOp]) {
    let Some(space) = addr_space else {
        return;
    };
    for op in ops {
        match &op.kind {
            PageMappingKind::Contiguous(handles) => {
                for (p, h_opt) in handles.iter().enumerate() {
                    if let Some(handle) = *h_opt {
                        let dst = op.dst_va.saturating_add((p as u64) * PAGE_SIZE);
                        let _ = space.map_va(dst, handle, 0, MAP_FLAG_IS_MEM_MAPPED);
                    }
                }
            }
            PageMappingKind::Constant(h_opt) => {
                if let Some(handle) = *h_opt {
                    for p in 0..op.pages {
                        let dst = op.dst_va.saturating_add(u64::from(p) * PAGE_SIZE);
                        let _ = space.map_va(dst, handle, 0, MAP_FLAG_IS_MEM_MAPPED);
                    }
                }
            }
            PageMappingKind::Unmap => {
                for p in 0..op.pages {
                    let dst = op.dst_va.saturating_add(u64::from(p) * PAGE_SIZE);
                    let _ = space.unmap_va(dst);
                }
            }
        }
    }
}

/// Slot 32 (Older 30): `PresentX(plane_count, p_planes, p_present_params)`.
///
/// Uses exact retail Xbox 72-byte `D3D12XBOX_PRESENT_PLANE_PARAMETERS` (`token` at `+0x00`,
/// `resource_count` at `+0x08`, `pp_resources` at `+0x10`, `p_src_view_rects` at `+0x18`,
/// `p_dest_placement_base` at `+0x20`, `color_space` at `+0x28`, `scale_filter` at `+0x2C`,
/// `flags` at `+0x40`) and 32-byte `D3D12XBOX_PRESENT_PARAMETERS`.
unsafe extern "win64" fn queue_present_x(
    this: *mut QueueXObject,
    plane_count: u32,
    p_planes: *const D3d12XboxPresentPlaneParameters,
    p_present_params: *const D3d12XboxPresentParameters,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(q) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let inner = &q.inner;
        if inner.device.is_device_lost() {
            return DXGI_ERROR_DEVICE_REMOVED;
        }
        let (frame_token, primary_plane, overlay_plane) = if plane_count > 0 {
            // SAFETY: Validated for non-null, alignment, and `isize::MAX` bounds.
            let Some(planes) = (unsafe { checked_slice(p_planes, plane_count as usize) }) else {
                return E_INVALIDARG;
            };
            let p0 = match planes[0].decode() {
                Ok(info) => info,
                Err(hr) => return hr,
            };
            let p1 = if planes.len() >= 2 {
                match planes[1].decode() {
                    Ok(info) => Some(info),
                    Err(hr) => return hr,
                }
            } else {
                None
            };
            (planes[0].token, Some(p0), p1)
        } else {
            (0, None, None)
        };
        let primary_resource = primary_plane.and_then(|p| p.resource);

        let threshold_pct = if p_present_params.is_null() {
            0.0f32
        } else {
            // SAFETY: Validated for non-null and alignment.
            let Some(params) = (unsafe { checked_ref(p_present_params) }) else {
                return E_INVALIDARG;
            };
            params.immediate_threshold_percent
        };

        let presents = inner.presents.fetch_add(1, Ordering::Relaxed) + 1;
        crate::d3d12_trace!(
            "QueueX({:?})::PresentX #{presents} planes={plane_count} primary={primary_resource:?} overlay={:?} token={frame_token}",
            inner.role,
            overlay_plane.and_then(|p| p.resource)
        );
        let sync = if frame_token != 0 {
            let timing = inner.device.frame_pacer.present_timing(frame_token);
            let decision = decide_present_sync(timing.late_us, timing.period_us, threshold_pct);
            inner
                .device
                .frame_pacer
                .commit_present_token(frame_token, decision);
            decision
        } else {
            inner.device.frame_pacer.note_untokened_present();
            PresentSync::Vblank
        };
        if let Some(ref cb) = inner.device.on_present {
            // RAII guard: mark Present queued strictly while `on_present` is actively waiting on
            // the Direct chain, and always clear `present_queued = false` when it returns so
            // subsequent frames' `WaitValue` gates are never falsely force-released after 50 ms.
            struct PresentNotifyGuard<'a>(&'a SchedulerHandle);
            impl Drop for PresentNotifyGuard<'_> {
                fn drop(&mut self) {
                    let _ = self.0.notify_present(false);
                }
            }
            let _present_guard = inner.device.scheduler.as_ref().map(|sched| {
                let _ = sched.notify_present(true);
                PresentNotifyGuard(sched)
            });
            cb(PresentEvent {
                plane_count,
                primary_resource,
                primary_plane,
                overlay_plane,
                frame_token,
                sync,
            });
        }
        S_OK
    })
}

/// Declarative `const` builder generating both `Newer` and `Older` (`-2` at slot 14+) `QueueX` vtables.
const fn build_queue_vtable(era: ConsoleAbiEra) -> QueueVtable {
    let mut b = VtableBuilder::<{ queue_slots::TABLE_LEN }>::new_d3d12_object::<QueueXInner>()
        .with_slot(queue_slots::GET_DEVICE, queue_get_device as VtableSlot)
        .with_slot(queue_slots::EXECUTE_COMMAND_LISTS, queue_execute_command_lists as VtableSlot)
        .with_slot(queue_slots::SET_MARKER, queue_debug_marker as VtableSlot)
        .with_slot(queue_slots::BEGIN_EVENT, queue_debug_marker as VtableSlot)
        .with_slot(queue_slots::END_EVENT, queue_end_event as VtableSlot);
    if era.is_newer() {
        b = b
            .with_slot(queue_slots::NEWER_CONSOLE_NOOP_14, queue_console_noop_ok as VtableSlot)
            .with_slot(queue_slots::NEWER_CONSOLE_NOOP_15, queue_console_noop_ok as VtableSlot);
    }
    // Shifted slots (>= 14 in Older -> +2 in Newer):
    b.with_queue_slot(era, queue_slots::OLDER_SIGNAL, queue_signal as VtableSlot)
        .with_queue_slot(era, queue_slots::OLDER_WAIT, queue_wait as VtableSlot)
        .with_queue_slot(era, queue_slots::OLDER_GET_TIMESTAMP_FREQUENCY, queue_get_timestamp_frequency as VtableSlot)
        .with_queue_slot(era, queue_slots::OLDER_GET_CLOCK_CALIBRATION, queue_get_clock_calibration as VtableSlot)
        .with_queue_slot(era, queue_slots::OLDER_GET_DESC, queue_get_desc as VtableSlot)
        .with_queue_slot(era, queue_slots::OLDER_SUSPEND_X, queue_console_noop_ok as VtableSlot)
        .with_queue_slot(era, queue_slots::OLDER_RESUME_X, queue_console_noop_ok as VtableSlot)
        .with_queue_slot(era, queue_slots::OLDER_SIGNAL_X, queue_signal_x as VtableSlot)
        .with_queue_slot(era, queue_slots::OLDER_COPY_PAGE_MAPPINGS_BATCH_X, queue_copy_page_mappings_batch_x as VtableSlot)
        .with_queue_slot(era, queue_slots::OLDER_PRESENT_X, queue_present_x as VtableSlot)
        .with_queue_slot(era, queue_slots::OLDER_SIGNAL2_X, queue_signal2_x as VtableSlot)
        .with_queue_slot(era, queue_slots::OLDER_EXECUTE_COMMAND_LISTS_X, queue_execute_command_lists_x as VtableSlot)
        .build()
}

/// Static `QueueX` vtable for the newer Xbox Series ABI layout.
pub static QUEUE_VTABLE_NEWER: QueueVtable = build_queue_vtable(ConsoleAbiEra::Newer);
/// Static `QueueX` vtable for the older 2020-era Xbox ABI layout (`-2` shift at slot 14+).
pub static QUEUE_VTABLE_OLDER: QueueVtable = build_queue_vtable(ConsoleAbiEra::Older);

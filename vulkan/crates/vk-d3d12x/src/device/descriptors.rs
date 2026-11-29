//! `DeviceX` descriptor creation and copying methods (slots 17–24, 61), mirroring CPU RTV/DSV
//! metadata in [`crate::state::ViewDescriptorTable`].

use std::ffi::c_void;

use vk_cmd_ir::{DepthStencilView, DepthStencilViewFlags, GpuVa, RenderTargetView};

use crate::device::DeviceXObject;
use crate::ffi::{checked_ref, checked_slice, ffi_guard};
use crate::objects::{ResourceXObject, descriptor_increment_size};
use crate::state::DeviceState;
use crate::types::{
    D3d12CpuDescriptorHandle, D3d12DepthStencilViewDesc, D3d12RenderTargetViewDesc,
};

/// Slot 17: `CreateConstantBufferView`.
pub(crate) unsafe extern "win64" fn dev_create_cbv(
    _this: *mut DeviceXObject,
    _desc: *const c_void,
    _dest: D3d12CpuDescriptorHandle,
) {
}

/// Slot 18: `CreateShaderResourceView`.
pub(crate) unsafe extern "win64" fn dev_create_srv(
    _this: *mut DeviceXObject,
    _resource: *mut ResourceXObject,
    _desc: *const c_void,
    _dest: D3d12CpuDescriptorHandle,
) {
}

/// Slot 19: `CreateUnorderedAccessView`.
pub(crate) unsafe extern "win64" fn dev_create_uav(
    _this: *mut DeviceXObject,
    _resource: *mut ResourceXObject,
    _counter: *mut ResourceXObject,
    _desc: *const c_void,
    _dest: D3d12CpuDescriptorHandle,
) {
}

/// Slot 20: `CreateRenderTargetView` (records CPU-side snapshot in `DeviceState::views`).
pub(crate) unsafe extern "win64" fn dev_create_rtv(
    this: *mut DeviceXObject,
    resource: *mut ResourceXObject,
    desc: *const D3d12RenderTargetViewDesc,
    dest: D3d12CpuDescriptorHandle,
) {
    ffi_guard((), || {
        if dest.ptr == 0 {
            return;
        }
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return;
        };
        // SAFETY: Validated for non-null and alignment.
        let (res_id, base_va, default_fmt) = match unsafe { checked_ref(resource) } {
            Some(r) => (r.inner.id, r.inner.gpu_va, r.inner.desc.format),
            None => (vk_cmd_ir::ResourceId(0), GpuVa::NULL, 0),
        };
        // SAFETY: Validated for non-null and alignment.
        let (dxgi_format, mip_slice, first_array_slice, array_size) = match unsafe {
            checked_ref(desc)
        } {
                Some(d) => {
                    let fmt = if d.format == 0 { default_fmt } else { d.format };
                    (fmt, d.param0, d.param1, d.param2.max(1))
                }
                None => (default_fmt, 0, 0, 1),
            };
        dev.inner.state.views.lock().insert_rtv(
            dest.ptr,
            RenderTargetView {
                resource: res_id,
                base_va,
                dxgi_format,
                mip_slice,
                first_array_slice,
                array_size,
            },
        );
    });
}

/// Slot 21: `CreateDepthStencilView` (records CPU-side snapshot in `DeviceState::views`).
pub(crate) unsafe extern "win64" fn dev_create_dsv(
    this: *mut DeviceXObject,
    resource: *mut ResourceXObject,
    desc: *const D3d12DepthStencilViewDesc,
    dest: D3d12CpuDescriptorHandle,
) {
    ffi_guard((), || {
        if dest.ptr == 0 {
            return;
        }
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return;
        };
        // SAFETY: Validated for non-null and alignment.
        let (res_id, base_va, default_fmt) = match unsafe { checked_ref(resource) } {
            Some(r) => (r.inner.id, r.inner.gpu_va, r.inner.desc.format),
            None => (vk_cmd_ir::ResourceId(0), GpuVa::NULL, 0),
        };
        // SAFETY: Validated for non-null and alignment.
        let (dxgi_format, flags, mip_slice, first_array_slice, array_size) = match unsafe {
            checked_ref(desc)
        } {
                Some(d) => {
                    let fmt = if d.format == 0 { default_fmt } else { d.format };
                    let f = DepthStencilViewFlags {
                        read_only_depth: (d.flags & 1) != 0,
                        read_only_stencil: (d.flags & 2) != 0,
                    };
                    (fmt, f, d.param0, d.param1, d.param2.max(1))
                }
                None => (default_fmt, DepthStencilViewFlags::default(), 0, 0, 1),
            };
        dev.inner.state.views.lock().insert_dsv(
            dest.ptr,
            DepthStencilView {
                resource: res_id,
                base_va,
                dxgi_format,
                mip_slice,
                first_array_slice,
                array_size,
                flags,
            },
        );
    });
}

/// Slots 22 & 61: `CreateSampler` / `CreateSamplerX`.
pub(crate) unsafe extern "win64" fn dev_create_sampler(
    _this: *mut DeviceXObject,
    _desc: *const c_void,
    _dest: D3d12CpuDescriptorHandle,
) {
}

/// Copies `count` contiguous descriptors between `dst_va` and `src_va`, mirroring `DeviceState::views`
/// for RTV (`heap_type == 2`) and DSV (`heap_type == 3`) heaps.
fn copy_descriptor_run(
    state: &DeviceState,
    dst_va: u64,
    src_va: u64,
    count: u32,
    heap_type: u32,
    stride: usize,
) {
    if count == 0 || stride == 0 || dst_va == 0 || src_va == 0 {
        return;
    }
    let Some(bytes) = (count as usize).checked_mul(stride) else {
        return;
    };
    if bytes > isize::MAX as usize {
        return;
    }
    // SAFETY: Caller supplies valid unified descriptor handle addresses spanning `bytes`.
    unsafe {
        std::ptr::copy(src_va as *const u8, dst_va as *mut u8, bytes);
    }
    if heap_type == 2 || heap_type == 3 {
        let mut views = state.views.lock();
        let step = stride as u64;
        // Handle overlapping ranges safely: copy backwards when `dst > src`.
        if dst_va > src_va {
            for i in (0..count).rev() {
                let d = dst_va.saturating_add(u64::from(i) * step);
                let s = src_va.saturating_add(u64::from(i) * step);
                if heap_type == 2 {
                    views.copy_rtv(d, s);
                } else {
                    views.copy_dsv(d, s);
                }
            }
        } else {
            for i in 0..count {
                let d = dst_va.saturating_add(u64::from(i) * step);
                let s = src_va.saturating_add(u64::from(i) * step);
                if heap_type == 2 {
                    views.copy_rtv(d, s);
                } else {
                    views.copy_dsv(d, s);
                }
            }
        }
    }
}

/// Slot 23: `CopyDescriptors` (supports arbitrary range splits and mirrors RTV/DSV CPU views).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_copy_descriptors(
    this: *mut DeviceXObject,
    num_dst_ranges: u32,
    p_dst_starts: *const D3d12CpuDescriptorHandle,
    p_dst_sizes: *const u32,
    num_src_ranges: u32,
    p_src_starts: *const D3d12CpuDescriptorHandle,
    p_src_sizes: *const u32,
    heap_type: u32,
) {
    ffi_guard((), || {
        let stride = descriptor_increment_size(heap_type) as usize;
        if stride == 0 || num_dst_ranges == 0 || num_src_ranges == 0 {
            return;
        }
        // SAFETY: Validated for non-null, alignment, and bounds.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return;
        };
        // SAFETY: Validated for non-null, alignment, and bounds.
        let Some(dst_starts) = (unsafe { checked_slice(p_dst_starts, num_dst_ranges as usize) })
        else {
            return;
        };
        // SAFETY: Validated for non-null, alignment, and bounds.
        let Some(src_starts) = (unsafe { checked_slice(p_src_starts, num_src_ranges as usize) })
        else {
            return;
        };
        let dst_sizes = if p_dst_sizes.is_null() {
            None
        } else {
            // SAFETY: Validated for non-null, alignment, and bounds.
            match unsafe { checked_slice(p_dst_sizes, num_dst_ranges as usize) } {
                Some(s) => Some(s),
                None => return,
            }
        };
        let src_sizes = if p_src_sizes.is_null() {
            None
        } else {
            // SAFETY: Validated for non-null, alignment, and bounds.
            match unsafe { checked_slice(p_src_sizes, num_src_ranges as usize) } {
                Some(s) => Some(s),
                None => return,
            }
        };

        let step = stride as u64;
        let (mut di, mut d_off) = (0usize, 0u32);
        let (mut si, mut s_off) = (0usize, 0u32);
        while di < dst_starts.len() && si < src_starts.len() {
            let d_len = dst_sizes.map_or(1, |s| s[di]);
            let s_len = src_sizes.map_or(1, |s| s[si]);
            if d_off >= d_len {
                di += 1;
                d_off = 0;
                continue;
            }
            if s_off >= s_len {
                si += 1;
                s_off = 0;
                continue;
            }
            let chunk = (d_len - d_off).min(s_len - s_off);
            let dst_va = dst_starts[di].ptr.saturating_add(u64::from(d_off) * step);
            let src_va = src_starts[si].ptr.saturating_add(u64::from(s_off) * step);
            copy_descriptor_run(&dev.inner.state, dst_va, src_va, chunk, heap_type, stride);
            d_off += chunk;
            s_off += chunk;
        }
    });
}

/// Slot 24: `CopyDescriptorsSimple` (mirrors RTV/DSV CPU views when `heap_type` is 2 or 3).
pub(crate) unsafe extern "win64" fn dev_copy_descriptors_simple(
    this: *mut DeviceXObject,
    num_descriptors: u32,
    dst_start: D3d12CpuDescriptorHandle,
    src_start: D3d12CpuDescriptorHandle,
    heap_type: u32,
) {
    ffi_guard((), || {
        let stride = descriptor_increment_size(heap_type) as usize;
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return;
        };
        copy_descriptor_run(
            &dev.inner.state,
            dst_start.ptr,
            src_start.ptr,
            num_descriptors,
            heap_type,
            stride,
        );
    });
}

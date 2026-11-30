//! `DeviceX::CheckFeatureSupport` (slot 13) matching Xbox Series / D3D12-X feature query layouts
//! (`OPTIONS = 0`, `ARCHITECTURE = 1`, `FEATURE_LEVELS = 2`, `FORMAT_SUPPORT = 3`,
//! `MULTISAMPLE_QUALITY_LEVELS = 4`, returning `E_NOTIMPL` for unsupported feature tags).

use std::ffi::c_void;
use std::mem::{offset_of, size_of};

use vk_cmd_ir::dxgi_format_element;
use vk_present::{FrameEventKind, FrameStatMask, FrameWaitFlags};

use crate::device::DeviceXObject;
use crate::ffi::{checked_mut, checked_ref, checked_slice, checked_write, ffi_guard};
use crate::state::{PagePoolRegistration, pacer_status_to_hresult};
use crate::types::{
    D3d12FrameStatisticsX, DXGI_ERROR_MORE_DATA, DXGI_ERROR_UNSUPPORTED, E_FAIL, E_INVALIDARG,
    E_NOTIMPL, E_POINTER, HResult, S_OK,
};

/// Xbox Series console `D3D12_FEATURE_DATA_D3D12_OPTIONS` (exact **64 bytes** = 16 `u32`s,
/// matching `d3d12/crates/leonida-gpu/src/device.rs:246-263` with console-only index 11 at `+0x2C`).
#[repr(C)]
struct FeatureDataD3d12Options {
    double_precision_float_shader_ops: i32,
    output_merger_logic_op: i32,
    min_precision_support: u32,
    tiled_resources_tier: u32,
    resource_binding_tier: u32,
    ps_specified_stencil_ref_supported: i32,
    typed_uav_load_additional_formats: i32,
    rovs_supported: i32,
    conservative_rasterization_tier: u32,
    max_gpu_virtual_address_bits_per_resource: u32,
    standard_swizzle_64kb_supported: i32,
    /// Console-only Xbox field at `+0x2C` (shifts indices 12–15 by +4 bytes vs PC D3D12).
    console_only_reserved: u32,
    cross_node_sharing_tier: u32,
    cross_adapter_row_major_texture_supported: i32,
    vp_and_rt_array_index_from_any_shader_feeding_rasterizer_supported_without_gs_emulation: i32,
    resource_heap_tier: u32,
}

const _: () = {
    assert!(size_of::<FeatureDataD3d12Options>() == 64);
    assert!(offset_of!(FeatureDataD3d12Options, console_only_reserved) == 0x2C);
    assert!(offset_of!(FeatureDataD3d12Options, cross_node_sharing_tier) == 0x30);
    assert!(offset_of!(FeatureDataD3d12Options, resource_heap_tier) == 0x3C);
};

#[repr(C)]
struct FeatureDataArchitecture {
    node_index: u32,
    tile_based_renderer: i32,
    uma: i32,
    cache_coherent_uma: i32,
}

#[repr(C)]
struct FeatureDataFeatureLevels {
    num_feature_levels: u32,
    p_feature_levels_requested: *const u32,
    max_supported_feature_level: u32,
}

#[repr(C)]
struct FeatureDataFormatSupport {
    format: u32,
    support1: u32,
    support2: u32,
}

#[repr(C)]
struct FeatureDataMultisampleQualityLevels {
    format: u32,
    sample_count: u32,
    flags: u32,
    num_quality_levels: u32,
}

const FEATURE_D3D12_OPTIONS: u32 = 0;
const FEATURE_ARCHITECTURE: u32 = 1;
const FEATURE_FEATURE_LEVELS: u32 = 2;
const FEATURE_FORMAT_SUPPORT: u32 = 3;
const FEATURE_MULTISAMPLE_QUALITY_LEVELS: u32 = 4;

const D3D_FEATURE_LEVEL_12_2: u32 = 0xC200;

/// Slot 13: `ID3D12Device::CheckFeatureSupport`.
pub(crate) unsafe extern "win64" fn dev_check_feature_support(
    this: *mut DeviceXObject,
    feature: u32,
    p_data: *mut c_void,
    data_size: u32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() || p_data.is_null() {
            return E_INVALIDARG;
        }
        let size = data_size as usize;
        match feature {
            FEATURE_D3D12_OPTIONS => {
                if size < size_of::<FeatureDataD3d12Options>() {
                    return E_INVALIDARG;
                }
                // SAFETY: Caller passed a writable buffer of at least `size_of::<FeatureDataD3d12Options>()`.
                let Some(out) = (unsafe { checked_mut(p_data.cast::<FeatureDataD3d12Options>()) })
                else {
                    return E_INVALIDARG;
                };
                *out = FeatureDataD3d12Options {
                    double_precision_float_shader_ops: 1,
                    output_merger_logic_op: 1,
                    min_precision_support: 2, // 16-bit
                    tiled_resources_tier: 3,
                    resource_binding_tier: 3,
                    ps_specified_stencil_ref_supported: 1,
                    typed_uav_load_additional_formats: 1,
                    rovs_supported: 1,
                    conservative_rasterization_tier: 3,
                    max_gpu_virtual_address_bits_per_resource: 40,
                    standard_swizzle_64kb_supported: 0,
                    console_only_reserved: 0,
                    cross_node_sharing_tier: 0,
                    cross_adapter_row_major_texture_supported: 0,
                    vp_and_rt_array_index_from_any_shader_feeding_rasterizer_supported_without_gs_emulation: 1,
                    resource_heap_tier: 2,
                };
                S_OK
            }
            FEATURE_ARCHITECTURE => {
                if size < size_of::<FeatureDataArchitecture>() {
                    return E_INVALIDARG;
                }
                // SAFETY: Validated size and alignment.
                let Some(out) = (unsafe { checked_mut(p_data.cast::<FeatureDataArchitecture>()) })
                else {
                    return E_INVALIDARG;
                };
                if out.node_index != 0 {
                    return E_INVALIDARG;
                }
                out.tile_based_renderer = 0;
                out.uma = 1;
                out.cache_coherent_uma = 1;
                S_OK
            }
            FEATURE_FEATURE_LEVELS => {
                if size < size_of::<FeatureDataFeatureLevels>() {
                    return E_INVALIDARG;
                }
                // SAFETY: Validated size and alignment.
                let Some(out) =
                    (unsafe { checked_mut(p_data.cast::<FeatureDataFeatureLevels>()) })
                else {
                    return E_INVALIDARG;
                };
                if out.num_feature_levels == 0 || out.p_feature_levels_requested.is_null() {
                    return E_INVALIDARG;
                }
                // SAFETY: Checked non-null, alignment, and bounds.
                let Some(req) = (unsafe {
                    checked_slice(
                        out.p_feature_levels_requested,
                        out.num_feature_levels as usize,
                    )
                }) else {
                    return E_INVALIDARG;
                };
                let max_supported = req
                    .iter()
                    .copied()
                    .filter(|&fl| fl <= D3D_FEATURE_LEVEL_12_2)
                    .max();
                match max_supported {
                    Some(fl) => {
                        out.max_supported_feature_level = fl;
                        S_OK
                    }
                    None => DXGI_ERROR_UNSUPPORTED,
                }
            }
            FEATURE_FORMAT_SUPPORT => {
                if size < size_of::<FeatureDataFormatSupport>() {
                    return E_INVALIDARG;
                }
                // SAFETY: Validated size and alignment.
                let Some(out) = (unsafe { checked_mut(p_data.cast::<FeatureDataFormatSupport>()) })
                else {
                    return E_INVALIDARG;
                };
                if dxgi_format_element(out.format).is_none() {
                    out.support1 = 0;
                    out.support2 = 0;
                    return E_INVALIDARG;
                }
                let is_depth = matches!(out.format, 20 | 40 | 45 | 55 | 118..=120);
                out.support1 = if is_depth {
                    // TEXTURE2D | DEPTH_STENCIL | SHADER_LOAD | SHADER_SAMPLE | MULTISAMPLE_LOAD
                    0x0001_0000 | 0x0000_0020 | 0x0000_0080 | 0x0000_0100 | 0x0010_0000
                } else {
                    // BUFFER | TEXTURE1D/2D/3D/CUBE | SHADER_LOAD/SAMPLE | MIP | RENDER_TARGET | BLENDABLE | MULTISAMPLE_RT/RESOLVE/LOAD
                    0x0000_0001
                        | 0x0000_0010
                        | 0x0000_0020
                        | 0x0000_0040
                        | 0x0000_0080
                        | 0x0000_0100
                        | 0x0000_1000
                        | 0x0000_4000
                        | 0x0000_8000
                        | 0x0004_0000
                        | 0x0008_0000
                        | 0x0010_0000
                };
                out.support2 = 0x0000_0040 | 0x0000_0080; // UAV_TYPED_LOAD | UAV_TYPED_STORE
                S_OK
            }
            FEATURE_MULTISAMPLE_QUALITY_LEVELS => {
                if size < size_of::<FeatureDataMultisampleQualityLevels>() {
                    return E_INVALIDARG;
                }
                // SAFETY: Validated size and alignment.
                let Some(out) = (unsafe {
                    checked_mut(p_data.cast::<FeatureDataMultisampleQualityLevels>())
                }) else {
                    return E_INVALIDARG;
                };
                out.num_quality_levels = match out.sample_count {
                    1 | 2 | 4 | 8 if dxgi_format_element(out.format).is_some() => 1,
                    _ => 0,
                };
                S_OK
            }
            _ => {
                crate::d3d12_trace!(
                    "CheckFeatureSupport UNSUPPORTED feature={feature} size={data_size} -> E_NOTIMPL"
                );
                E_NOTIMPL
            }
        }
    })
}

/// Slot 69: `SetDebugErrorFilterX` (console debug filter no-op returning `S_OK`).
pub(crate) unsafe extern "win64" fn dev_set_debug_error_filter_x(
    this: *mut DeviceXObject,
    _filter_arg0: usize,
    _filter_arg1: usize,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        S_OK
    })
}

/// Slot 74: `RegisterPagePoolX(address, page_count, p_handle_out)` (exact retail Xbox ABI,
/// `leonida-gpu/src/resource.rs:3254-3274`).
pub(crate) unsafe extern "win64" fn dev_register_page_pool_x(
    this: *mut DeviceXObject,
    address: u64,
    page_count: u32,
    p_handle_out: *mut usize,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(handle_out)) = (unsafe { checked_ref(this) }, unsafe {
            checked_mut(p_handle_out)
        }) else {
            return E_INVALIDARG;
        };
        if address == 0 || !address.is_multiple_of(vk_memory::PAGE_SIZE) || page_count == 0 {
            return E_INVALIDARG;
        }
        let handle = dev.inner.state.alloc_page_pool_handle();
        dev.inner.state.page_pools.lock().insert(
            handle,
            PagePoolRegistration {
                handle,
                base_va: address,
                page_count,
            },
        );
        *handle_out = handle;
        S_OK
    })
}

/// Slot 75: `UnregisterPagePoolX(handle)` (exact retail Xbox ABI,
/// `leonida-gpu/src/resource.rs:3276-3281`).
pub(crate) unsafe extern "win64" fn dev_unregister_page_pool_x(
    this: *mut DeviceXObject,
    handle: usize,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if handle == 0 {
            return E_INVALIDARG;
        }
        if dev.inner.state.page_pools.lock().remove(&handle).is_some() {
            S_OK
        } else {
            E_INVALIDARG
        }
    })
}

/// Slot 78: `SetFrameIntervalX(output, period_us, latency, flags)` -> `vk-present::FramePacer`.
pub(crate) unsafe extern "win64" fn dev_set_frame_interval_x(
    this: *mut DeviceXObject,
    _output: *const c_void,
    period_us: u32,
    latency: u32,
    _flags: u32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        pacer_status_to_hresult(
            dev.inner
                .state
                .frame_pacer
                .set_frame_interval(period_us, latency),
        )
    })
}

/// Slot 79: `ScheduleFrameEventX(event_kind, offset_us, list, flags)` -> `vk-present::FramePacer`.
pub(crate) unsafe extern "win64" fn dev_schedule_frame_event_x(
    this: *mut DeviceXObject,
    event_kind: u32,
    offset_us: u32,
    _list: *const c_void,
    _flags: u32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let Some(kind) = FrameEventKind::from_u32(event_kind) else {
            return E_INVALIDARG;
        };
        pacer_status_to_hresult(
            dev.inner
                .state
                .frame_pacer
                .schedule_frame_event(kind, offset_us),
        )
    })
}

/// Slot 80: `WaitFrameEventX(event_kind, timeout_ms, list, flags, p_token)` -> `vk-present::FramePacer`.
pub(crate) unsafe extern "win64" fn dev_wait_frame_event_x(
    this: *mut DeviceXObject,
    event_kind: u32,
    timeout_ms: u32,
    _list: *const c_void,
    flags: u32,
    p_token: *mut u64,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let Some(kind) = FrameEventKind::from_u32(event_kind) else {
            return E_INVALIDARG;
        };
        let outcome =
            dev.inner
                .state
                .frame_pacer
                .wait_frame_event(kind, timeout_ms, FrameWaitFlags(flags));
        if let Some(tok) = outcome.token {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(p_token, tok) };
        }
        pacer_status_to_hresult(outcome.status)
    })
}

/// Slot 81: `GetFrameStatisticsX(token, stat_mask, p_count, p_out)` -> `vk-present::FramePacer`.
pub(crate) unsafe extern "win64" fn dev_get_frame_statistics_x(
    this: *mut DeviceXObject,
    token: u64,
    stat_mask: u32,
    p_count: *mut u32,
    p_out: *mut D3d12FrameStatisticsX,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(dev) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if p_count.is_null() {
            return E_POINTER;
        }
        // SAFETY: Checked non-null and alignment.
        let Some(count_ref) = (unsafe { checked_mut(p_count) }) else {
            return E_INVALIDARG;
        };
        let cap = *count_ref as usize;
        let (_complete, entries) = dev
            .inner
            .state
            .frame_pacer
            .get_frame_statistics(token, FrameStatMask(stat_mask));
        if p_out.is_null() {
            *count_ref = entries.len() as u32;
            return S_OK;
        }
        if !p_out.is_aligned() {
            return E_INVALIDARG;
        }
        let n = entries.len().min(cap);
        for (i, e) in entries.iter().take(n).enumerate() {
            // SAFETY: Caller supplied `cap >= n` aligned writable entries at `p_out`.
            unsafe {
                p_out.add(i).write(D3d12FrameStatisticsX {
                    stat_type: e.stat_type,
                    plane_index: e.plane_index,
                    frame_token: e.token,
                    time_us: e.time_us,
                    percent_scanned: e.percent_scanned,
                    _pad: 0,
                });
            }
        }
        *count_ref = entries.len() as u32;
        if cap < entries.len() {
            DXGI_ERROR_MORE_DATA
        } else {
            S_OK
        }
    })
}

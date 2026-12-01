//! `DeviceX` descriptor creation and copying methods (slots 17–24, 61):
//! - Writes real GFX10/RDNA2 `V#` / `T#` / `S#` hardware descriptor words into guest descriptor
//!   heaps (`32 B` CBV/SRV/UAV, `16 B` Sampler) and propagates updates via [`crate::DescriptorHook`]
//!   into live Vulkan Bindless Set 0 (`BINDING_DESCRIPTOR_TABLE` + `BindlessAllocator`).
//! - Mirrors CPU RTV/DSV metadata in [`crate::state::ViewDescriptorTable`].

use std::ffi::c_void;

use vk_cmd_ir::{DepthStencilView, DepthStencilViewFlags, GpuVa, RenderTargetView};
use vk_textures::Gfx10ImageType;

use crate::device::DeviceXObject;
use crate::device::descriptor_enc::{encode_ssharp, encode_tsharp, encode_vsharp};
use crate::ffi::{checked_ref, checked_slice, ffi_guard};
use crate::hooks::DescriptorUpdate;
use crate::objects::{ResourceXObject, descriptor_increment_size};
use crate::state::DeviceState;
use crate::types::{
    D3d12ConstantBufferViewDesc, D3d12CpuDescriptorHandle, D3d12DepthStencilViewDesc,
    D3d12RenderTargetViewDesc, D3d12SamplerDesc, D3d12ShaderResourceViewDesc,
    D3d12UnorderedAccessViewDesc,
};

pub(crate) fn commit_descriptor_write<const N: usize>(
    state: &DeviceState,
    dest_va: u64,
    mut words: [u32; N],
    update: DescriptorUpdate,
    stamp_word_idx: usize,
) {
    let bytes = N * std::mem::size_of::<u32>();
    let Some(shader_visible) = state.descriptor_dest_kind(dest_va, bytes) else {
        return;
    };
    state.cpu_descriptors.lock().insert(dest_va, update.clone());
    // Notify `DescriptorHook` on shader-visible heaps, and on all heaps in Xbox console-extended
    // unified-memory mode (where descriptors created in CPU heaps are copied into GPU rings via
    // raw guest `memcpy` without calling `CopyDescriptors`).
    let should_bind = shader_visible
        || state
            .console_extended_descriptor_heap
            .load(std::sync::atomic::Ordering::Acquire);
    if should_bind
        && let Some(ref hook) = state.descriptor_hook
        && let Some(stamped) = hook.on_descriptor_write(update)
    {
        words[stamp_word_idx] = stamped;
    }
    // SAFETY: `descriptor_dest_kind` verified `dest_va` is 4-byte aligned and `[dest_va,
    // dest_va + bytes)` lies strictly inside a live `HeapX` backing allocation owned by `state`.
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr(), dest_va as *mut u32, N);
    }
}

fn infer_image_type_from_resource(res: &ResourceXObject, view_dim: u32) -> Gfx10ImageType {
    match view_dim {
        2 => Gfx10ImageType::Image1d,
        3 => Gfx10ImageType::Image1dArray,
        4 => Gfx10ImageType::Image2d,
        5 => Gfx10ImageType::Image2dArray,
        6 => Gfx10ImageType::Image2dMsaa,
        7 => Gfx10ImageType::Image2dMsaaArray,
        8 => Gfx10ImageType::Image3d,
        9 | 10 => Gfx10ImageType::Cube,
        _ => match res.inner.desc.dimension {
            2 => Gfx10ImageType::Image1d,
            4 => Gfx10ImageType::Image3d,
            _ if res.inner.desc.sample_desc.count > 1 => Gfx10ImageType::Image2dMsaa,
            _ if res.inner.desc.depth_or_array_size > 1 => Gfx10ImageType::Image2dArray,
            _ => Gfx10ImageType::Image2d,
        },
    }
}

/// Slot 17: `CreateConstantBufferView` (writes GFX10 `V#` descriptor and notifies `DescriptorHook`).
pub(crate) unsafe extern "win64" fn dev_create_cbv(
    this: *mut DeviceXObject,
    desc: *const c_void,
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
        // SAFETY: Validated for non-null and alignment (`desc` may be null for a null CBV).
        let (buffer_va, size_bytes) = match unsafe {
            checked_ref(desc.cast::<D3d12ConstantBufferViewDesc>())
        } {
            Some(d) => (d.buffer_location, d.size_in_bytes),
            None => (0, 0),
        };
        let words = encode_vsharp(buffer_va, size_bytes, 0);
        commit_descriptor_write(
            &dev.inner.state,
            dest.ptr,
            words,
            DescriptorUpdate::Cbv {
                dest_va: dest.ptr,
                buffer_va,
                size_bytes,
                words,
            },
            6,
        );
    });
}

/// Slot 18: `CreateShaderResourceView` (writes GFX10 `T#`/`V#` and notifies `DescriptorHook`).
pub(crate) unsafe extern "win64" fn dev_create_srv(
    this: *mut DeviceXObject,
    resource: *mut ResourceXObject,
    desc: *const c_void,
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
        // SAFETY: Validated for non-null and alignment (`resource` and `desc` may be null).
        let res_opt = unsafe { checked_ref(resource) };
        // SAFETY: Validated for non-null and alignment.
        let desc_opt = unsafe { checked_ref(desc.cast::<D3d12ShaderResourceViewDesc>()) };

        let default_fmt = res_opt.map_or(0, |r| r.inner.desc.format);
        let dxgi_format = desc_opt
            .map(|d| if d.format == 0 { default_fmt } else { d.format })
            .unwrap_or(default_fmt);
        let view_dimension = desc_opt.map_or(0, |d| d.view_dimension);
        let is_buffer = view_dimension == 1 || res_opt.is_some_and(|r| r.inner.is_buffer());

        let words = if is_buffer {
            let base_va = res_opt.map_or(0, |r| r.inner.gpu_va.0);
            let default_size = res_opt.map_or(0, |r| r.inner.size_bytes.min(u64::from(u32::MAX)) as u32);
            let (offset_bytes, num_bytes, stride) = match desc_opt {
                Some(d) => {
                    let first_elem = u64::from(d.param0) | (u64::from(d.param1) << 32);
                    let num_elems = d.param2;
                    let elem_stride = d.param3.max(4);
                    let off = first_elem.saturating_mul(u64::from(elem_stride));
                    let bytes = if num_elems > 0 {
                        num_elems.saturating_mul(elem_stride)
                    } else {
                        default_size
                    };
                    (off, bytes, d.param3)
                }
                None => (0, default_size, 0),
            };
            encode_vsharp(base_va.saturating_add(offset_bytes), num_bytes, stride)
        } else if let Some(res) = res_opt {
            let img_type = infer_image_type_from_resource(res, view_dimension);
            let res_mips = super::resource_layout::effective_mip_levels(&res.inner.desc);
            let res_layers = u32::from(res.inner.desc.depth_or_array_size).max(1);
            let rem_mips = |first_mip: u32, requested: u32| {
                if requested == 0 || requested == u32::MAX {
                    res_mips.saturating_sub(first_mip).max(1)
                } else {
                    requested
                }
            };
            let (first_mip, mip_count, first_layer, layer_count) = match (desc_opt, view_dimension) {
                (Some(d), 2 | 4) => (d.param0, rem_mips(d.param0, d.param1), 0, 1),
                (Some(d), 3 | 5) => {
                    let l = if d.param3 == 0 || d.param3 == u32::MAX {
                        res_layers.saturating_sub(d.param2).max(1)
                    } else {
                        d.param3
                    };
                    (d.param0, rem_mips(d.param0, d.param1), d.param2, l)
                }
                (Some(_), 6) => (0, 1, 0, 1),
                (Some(d), 7) => {
                    let l = if d.param1 == 0 || d.param1 == u32::MAX {
                        res_layers.saturating_sub(d.param0).max(1)
                    } else {
                        d.param1
                    };
                    (0, 1, d.param0, l)
                }
                (Some(d), 8) => (d.param0, rem_mips(d.param0, d.param1), 0, res_layers),
                // `TextureCube` (9): `param2` is `ResourceMinLODClamp: f32` (not an array slice!).
                (Some(d), 9) => (d.param0, rem_mips(d.param0, d.param1), 0, 6),
                // `TextureCubeArray` (10): `param2 = First2DArrayFace`, `param3 = NumCubes`.
                (Some(d), 10) => {
                    let c = if d.param3 == 0 || d.param3 == u32::MAX {
                        (res_layers.saturating_sub(d.param2) / 6).max(1)
                    } else {
                        d.param3
                    };
                    (
                        d.param0,
                        rem_mips(d.param0, d.param1),
                        d.param2,
                        c.saturating_mul(6),
                    )
                }
                _ => (0, res_mips, 0, res_layers),
            };
            let comp_map = desc_opt.map_or(0, |d| d.shader_4_component_mapping);
            encode_tsharp(
                res.inner.gpu_va.0,
                dxgi_format,
                img_type,
                res.inner.desc.width.min(u64::from(u32::MAX)) as u32,
                res.inner.desc.height,
                res_layers,
                first_mip,
                mip_count,
                res_mips,
                first_layer,
                layer_count,
                res.inner.desc.sample_desc.count.max(1),
                comp_map,
            )
        } else {
            [0u32; 8]
        };

        commit_descriptor_write(
            &dev.inner.state,
            dest.ptr,
            words,
            DescriptorUpdate::Srv {
                dest_va: dest.ptr,
                resource_id: res_opt.map(|r| r.inner.id),
                dxgi_format,
                view_dimension,
                is_buffer,
                words,
                placed_desc: None,
            },
            6,
        );
    });
}

/// Slot 19: `CreateUnorderedAccessView` (writes GFX10 `T#`/`V#` and notifies `DescriptorHook`).
pub(crate) unsafe extern "win64" fn dev_create_uav(
    this: *mut DeviceXObject,
    resource: *mut ResourceXObject,
    _counter: *mut ResourceXObject,
    desc: *const c_void,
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
        let res_opt = unsafe { checked_ref(resource) };
        // SAFETY: Validated for non-null and alignment.
        let desc_opt = unsafe { checked_ref(desc.cast::<D3d12UnorderedAccessViewDesc>()) };

        let default_fmt = res_opt.map_or(0, |r| r.inner.desc.format);
        let dxgi_format = desc_opt
            .map(|d| if d.format == 0 { default_fmt } else { d.format })
            .unwrap_or(default_fmt);
        let view_dimension = desc_opt.map_or(0, |d| d.view_dimension);
        let is_buffer = view_dimension == 1 || res_opt.is_some_and(|r| r.inner.is_buffer());

        let words = if is_buffer {
            let base_va = res_opt.map_or(0, |r| r.inner.gpu_va.0);
            let default_size = res_opt.map_or(0, |r| r.inner.size_bytes.min(u64::from(u32::MAX)) as u32);
            let (offset_bytes, num_bytes, stride) = match desc_opt {
                Some(d) => {
                    let first_elem = u64::from(d.param0) | (u64::from(d.param1) << 32);
                    let num_elems = d.param2;
                    let elem_stride = d.param3.max(4);
                    let off = first_elem.saturating_mul(u64::from(elem_stride));
                    let bytes = if num_elems > 0 {
                        num_elems.saturating_mul(elem_stride)
                    } else {
                        default_size
                    };
                    (off, bytes, d.param3)
                }
                None => (0, default_size, 0),
            };
            encode_vsharp(base_va.saturating_add(offset_bytes), num_bytes, stride)
        } else if let Some(res) = res_opt {
            let img_type = infer_image_type_from_resource(res, view_dimension);
            let res_mips = super::resource_layout::effective_mip_levels(&res.inner.desc);
            let res_layers = u32::from(res.inner.desc.depth_or_array_size).max(1);
            // `Texture2D` (4) has `PlaneSlice` at `param1`, NOT `FirstArraySlice`.
            let (mip_slice, first_layer, layer_count) = match (desc_opt, view_dimension) {
                (Some(d), 2 | 4) => (d.param0, 0, 1),
                (Some(d), 3 | 5 | 8) => (d.param0, d.param1, d.param2.max(1)),
                _ => (0, 0, res_layers),
            };
            encode_tsharp(
                res.inner.gpu_va.0,
                dxgi_format,
                img_type,
                res.inner.desc.width.min(u64::from(u32::MAX)) as u32,
                res.inner.desc.height,
                res_layers,
                mip_slice,
                1,
                res_mips,
                first_layer,
                layer_count,
                1,
                0,
            )
        } else {
            [0u32; 8]
        };

        commit_descriptor_write(
            &dev.inner.state,
            dest.ptr,
            words,
            DescriptorUpdate::Uav {
                dest_va: dest.ptr,
                resource_id: res_opt.map(|r| r.inner.id),
                dxgi_format,
                view_dimension,
                is_buffer,
                words,
            },
            6,
        );
    });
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
                // Decode union parameters strictly per `D3D12_RTV_DIMENSION` so stack padding
                // bytes in `Texture2D` (where `param1 = PlaneSlice`) never corrupt array slices.
                let (mip, first, count) = match d.view_dimension {
                    2 | 4 => (d.param0, 0, 1),                      // Texture1D / Texture2D
                    3 | 5 | 8 => (d.param0, d.param1, d.param2),    // 1DArray / 2DArray / 3D
                    6 => (0, 0, 1),                                 // Texture2DMS
                    7 => (0, d.param0, d.param1),                   // Texture2DMSArray
                    _ => (0, 0, 1),
                };
                (fmt, mip, first, if count == u32::MAX { 0 } else { count.max(1) })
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
                // Decode union parameters strictly per `D3D12_DSV_DIMENSION`.
                let (mip, first, count) = match d.view_dimension {
                    1 | 3 => (d.param0, 0, 1),                      // Texture1D / Texture2D
                    2 | 4 => (d.param0, d.param1, d.param2),        // 1DArray / 2DArray
                    5 => (0, 0, 1),                                 // Texture2DMS
                    6 => (0, d.param0, d.param1),                   // Texture2DMSArray
                    _ => (0, 0, 1),
                };
                (fmt, f, mip, first, if count == u32::MAX { 0 } else { count.max(1) })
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

/// Decodes a 27-dword (108-byte) Xbox console `CreateSamplerX` descriptor into a standard
/// 52-byte [`D3d12SamplerDesc`].
///
/// Layout matches `d3d12/crates/leonida-gpu/src/sampler.rs`:
/// `w[1]=mag`, `w[2]=min`, `w[3]=mip`, `w[5]=mode`, `w[6..9]=addrUVW`, `w[9]=minLOD`,
/// `w[10]=maxLOD`, `w[11]=bias`, `w[13]=aniso`, `w[16]=compare`, `w[17..21]=borderColor`.
pub fn decode_console_sampler_desc(words: &[u32; 27]) -> D3d12SamplerDesc {
    let mag = words[1];
    let min = words[2];
    let mip = words[3];
    let mode = words[5];
    let linear = |f: u32| u32::from(f == 1 || f == 3);
    let aniso = mag >= 2 || min >= 2;
    let compare = words[16];
    let compares = (2..=7).contains(&compare);
    let reduction = match mode {
        1 => 2,
        2 => 3,
        _ => u32::from(compares),
    };
    let filter_bits = if aniso {
        0x54 | u32::from(mip == 2)
    } else {
        (linear(min) << 4) | (linear(mag) << 2) | u32::from(mip == 2)
    };
    let addr = |m: u32| if (1..=5).contains(&m) { m } else { 3 };
    let finite_lod = |v: f32, fallback: f32| {
        if v.is_nan() {
            fallback
        } else {
            v.clamp(-f32::MAX, f32::MAX)
        }
    };
    let min_lod = finite_lod(f32::from_bits(words[9]), 0.0);
    let max_lod = if mip == 0 {
        min_lod
    } else {
        finite_lod(f32::from_bits(words[10]), min_lod).max(min_lod)
    };
    let raw_bias = f32::from_bits(words[11]);
    let mip_lod_bias = if raw_bias.is_nan() {
        0.0
    } else {
        raw_bias.clamp(-16.0, 15.99)
    };
    D3d12SamplerDesc {
        filter: (reduction << 7) | filter_bits,
        address_u: addr(words[6]),
        address_v: addr(words[7]),
        address_w: addr(words[8]),
        mip_lod_bias,
        max_anisotropy: if aniso { words[13].clamp(1, 16) } else { 1 },
        comparison_func: if reduction == 1 { compare } else { 1 },
        border_color: [
            f32::from_bits(words[17]),
            f32::from_bits(words[18]),
            f32::from_bits(words[19]),
            f32::from_bits(words[20]),
        ],
        min_lod,
        max_lod,
    }
}

fn write_sampler_desc(state: &DeviceState, dest_va: u64, sampler_desc: &D3d12SamplerDesc) {
    let words = encode_ssharp(sampler_desc);
    commit_descriptor_write(
        state,
        dest_va,
        words,
        DescriptorUpdate::Sampler {
            dest_va,
            filter: sampler_desc.filter,
            address_u: sampler_desc.address_u,
            address_v: sampler_desc.address_v,
            address_w: sampler_desc.address_w,
            mip_lod_bias: sampler_desc.mip_lod_bias,
            max_anisotropy: sampler_desc.max_anisotropy,
            comparison_func: sampler_desc.comparison_func,
            border_color: sampler_desc.border_color,
            min_lod: sampler_desc.min_lod,
            max_lod: sampler_desc.max_lod,
            words,
        },
        3,
    );
}

/// Slot 22: `CreateSampler` (52-byte PC `D3D12_SAMPLER_DESC`).
pub(crate) unsafe extern "win64" fn dev_create_sampler(
    this: *mut DeviceXObject,
    desc: *const c_void,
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
        // SAFETY: Validated for non-null and alignment (`desc` may be null for default sampler).
        let sampler_desc = unsafe { checked_ref(desc.cast::<D3d12SamplerDesc>()) }
            .copied()
            .unwrap_or_default();
        write_sampler_desc(&dev.inner.state, dest.ptr, &sampler_desc);
    });
}

/// Slot 61: `CreateSamplerX` (108-byte 27-dword Xbox console sampler struct when
/// `console_extended_descriptor_heap` is enabled; falls back to 52-byte PC `D3D12_SAMPLER_DESC`
/// for PC callers).
pub(crate) unsafe extern "win64" fn dev_create_sampler_x(
    this: *mut DeviceXObject,
    desc: *const c_void,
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
        let sampler_desc = if dev
            .inner
            .state
            .console_extended_descriptor_heap
            .load(std::sync::atomic::Ordering::Acquire)
        {
            // SAFETY: Console-extended mode guarantees 108-byte 27-dword sampler struct when non-null.
            unsafe { checked_ref(desc.cast::<[u32; 27]>()) }
                .map(decode_console_sampler_desc)
                .unwrap_or_default()
        } else {
            // SAFETY: PC caller supplies 52-byte `D3D12_SAMPLER_DESC` when non-null.
            unsafe { checked_ref(desc.cast::<D3d12SamplerDesc>()) }
                .copied()
                .unwrap_or_default()
        };
        write_sampler_desc(&dev.inner.state, dest.ptr, &sampler_desc);
    });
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
    if heap_type == 0 || heap_type == 1 {
        let step = stride as u64;
        let dst_shader_visible = state.descriptor_dest_kind(dst_va, bytes) == Some(true);
        let stamp_off = if heap_type == 1 { 12usize } else { 24usize };
        let indices: Vec<u32> = if dst_va > src_va {
            (0..count).rev().collect()
        } else {
            (0..count).collect()
        };
        let mut updates = Vec::new();
        {
            let mut map = state.cpu_descriptors.lock();
            for i in indices {
                let d = dst_va.saturating_add(u64::from(i) * step);
                let s = src_va.saturating_add(u64::from(i) * step);
                if let Some(upd) = map.get(&s).cloned() {
                    let redirected = upd.with_dest_va(d);
                    map.insert(d, redirected.clone());
                    if dst_shader_visible {
                        updates.push((d, redirected));
                    }
                }
            }
        }
        if dst_shader_visible && let Some(ref hook) = state.descriptor_hook {
            for (d, upd) in updates {
                if let Some(word) = hook.on_descriptor_write(upd)
                    && stamp_off + 4 <= stride
                {
                    // SAFETY: `descriptor_dest_kind` verified `[dst_va..dst_va+bytes)` is 4-byte
                    // aligned inside a live `HeapX`, and `d + stamp_off + 4 <= dst_va + bytes`.
                    unsafe {
                        ((d as usize + stamp_off) as *mut u32).write(word);
                    }
                }
            }
        }
    } else if heap_type == 2 || heap_type == 3 {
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

//! Live Vulkan 1.3 + VVL + SyncVal end-to-end GPU tests for Pass 2C through `VulkanRuntimeHost`:
//! 1. Standard (`CreateGraphicsPipelineState`), Stream (`CreatePipelineState`), and Derived
//!    (`CreateDerivedPipelineState` slot 55) PSO fixed-function overrides take real effect on GPU.
//! 2. `VK_EXT_custom_border_color` sampler via `DeviceX::CreateSampler` -> `BridgeDescriptorManager`
//!    samples exact arbitrary RGBA border color on GPU.
//! 3. 2-plane `QueueX::PresentX` (slot 32) preserves plane 1 HUD overlay + `p_dest_placement_base`
//!    through `PresentBridge` -> `PresentComposer` -> `PresentWorker` readback.

use std::ffi::c_void;
use std::time::Duration;

use ash::vk;
use vk_backend::{DeviceSelection, QueueRole, SurfaceMode, ValidationMode};
use vk_cmd_ir::{
    CommandListType, CommandRecorder, GpuVa, PipelineBindPoint, PrimitiveTopology, RenderTargetView,
    ResourceId, ScissorRect, Viewport,
};
use vk_d3d12x::abi::{ConsoleAbiEra, device_slots, heap_slots, queue_slots, vtable_fn};
use vk_d3d12x::com::ComPtr;
use vk_d3d12x::device::DeviceXObject;
use vk_d3d12x::device::pso_types::{
    D3d12BlendDesc, D3d12GraphicsPipelineStateDesc, D3d12RtFormatArray, D3d12StreamOutputDesc,
};
use vk_d3d12x::objects::{HeapXObject, PsoXObject, ResourceXObject};
use vk_d3d12x::queue::QueueXObject;
use vk_d3d12x::types::{
    D3d12CommandQueueDesc, D3d12CpuDescriptorHandle, D3d12DescriptorHeapDesc,
    D3d12PipelineStateStreamDesc, D3d12ResourceDesc, D3d12SamplerDesc, D3d12ShaderBytecode,
    D3d12ShaderResourceViewDesc, D3d12XboxPresentParameters, D3d12XboxPresentPlaneParameters,
    DxgiSampleDesc, Guid, HResult, IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_DESCRIPTOR_HEAP,
    IID_ID3D12_PIPELINE_STATE, IID_ID3D12_RESOURCE, S_OK,
};
use vk_hle_bridge::{BridgeError, RuntimeConfig, VulkanRuntimeHost};
use vk_present::{PresentSync, SurfaceExtent};
use vk_scheduler::WaitSet;

fn try_boot_vvl_host(mut cfg: RuntimeConfig) -> Option<VulkanRuntimeHost> {
    cfg.surface_mode = SurfaceMode::Headless;
    cfg.validation = ValidationMode::Enabled;
    cfg.synchronization_validation = true;
    cfg.device_selection = DeviceSelection::from_env();
    match VulkanRuntimeHost::new_headless(cfg) {
        Ok(host) => Some(host),
        Err(BridgeError::Backend(_)) => None,
        Err(err) => panic!("VulkanRuntimeHost boot failed unexpectedly: {err}"),
    }
}

#[rustfmt::skip]
const FS_TRI_VS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000018, 0x0000001c, 0x00030047,
    0x00000016, 0x00000002, 0x00050048, 0x00000016, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x00000016, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000016, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x00000016, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x0000001c,
    0x0000000b, 0x0000002a, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x00000008,
    0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000003, 0x0004001c, 0x0000000a,
    0x00000007, 0x00000009, 0x00040020, 0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006,
    0x0000000d, 0xbf800000, 0x0005002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b,
    0x00000006, 0x0000000f, 0x40400000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d,
    0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012,
    0x0000000e, 0x00000010, 0x00000011, 0x00040017, 0x00000013, 0x00000006, 0x00000004, 0x0004002b,
    0x00000008, 0x00000014, 0x00000001, 0x0004001c, 0x00000015, 0x00000006, 0x00000014, 0x0006001e,
    0x00000016, 0x00000013, 0x00000006, 0x00000015, 0x00000015, 0x00040020, 0x00000017, 0x00000003,
    0x00000016, 0x0004003b, 0x00000017, 0x00000018, 0x00000003, 0x00040015, 0x00000019, 0x00000020,
    0x00000001, 0x0004002b, 0x00000019, 0x0000001a, 0x00000000, 0x00040020, 0x0000001b, 0x00000001,
    0x00000019, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000001, 0x0004002b, 0x00000019, 0x0000001e,
    0x00000003, 0x00040020, 0x00000020, 0x00000007, 0x00000007, 0x0004002b, 0x00000006, 0x00000023,
    0x00000000, 0x0004002b, 0x00000006, 0x00000024, 0x3f800000, 0x00040020, 0x00000028, 0x00000003,
    0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x0000000b, 0x0000000c, 0x00000007, 0x0003003e, 0x0000000c, 0x00000012, 0x0004003d,
    0x00000019, 0x0000001d, 0x0000001c, 0x0005008b, 0x00000019, 0x0000001f, 0x0000001d, 0x0000001e,
    0x00050041, 0x00000020, 0x00000021, 0x0000000c, 0x0000001f, 0x0004003d, 0x00000007, 0x00000022,
    0x00000021, 0x00050051, 0x00000006, 0x00000025, 0x00000022, 0x00000000, 0x00050051, 0x00000006,
    0x00000026, 0x00000022, 0x00000001, 0x00070050, 0x00000013, 0x00000027, 0x00000025, 0x00000026,
    0x00000023, 0x00000024, 0x00050041, 0x00000028, 0x00000029, 0x00000018, 0x0000001a, 0x0003003e,
    0x00000029, 0x00000027, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const COLOR_FS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000a,
    0x00000002, 0x00050048, 0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008,
    0x00000009, 0x00000003, 0x0003001e, 0x0000000a, 0x00000007, 0x00040020, 0x0000000b, 0x00000009,
    0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000009, 0x00040015, 0x0000000d, 0x00000020,
    0x00000001, 0x0004002b, 0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000009,
    0x00000007, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x00050041, 0x0000000f, 0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000007, 0x00000011,
    0x00000010, 0x0003003e, 0x00000009, 0x00000011, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const BORDER_SAMPLE_FS_SPIRV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000002c, 0x00000000, 0x00020011, 0x00000001, 0x00020011, 0x000014b5, 0x00020011,
    0x000014b6, 0x00020011, 0x000014bb, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x00000000, 0x00000001, 0x0009000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000d, 0x00000011,
    0x0000001e, 0x00030010, 0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x0000000d,
    0x00000021, 0x00000000, 0x00040047, 0x0000000d, 0x00000022, 0x00000000, 0x00030047, 0x0000000f, 0x00000002, 0x00050048,
    0x0000000f, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000f, 0x00000001, 0x00000023, 0x00000004, 0x00030047,
    0x00000017, 0x000014b4, 0x00030047, 0x00000019, 0x000014b4, 0x00030047, 0x0000001a, 0x000014b4, 0x00040047, 0x0000001e,
    0x00000021, 0x00000001, 0x00040047, 0x0000001e, 0x00000022, 0x00000000, 0x00030047, 0x00000022, 0x000014b4, 0x00030047,
    0x00000024, 0x000014b4, 0x00030047, 0x00000025, 0x000014b4, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003,
    0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00090019, 0x0000000a, 0x00000006, 0x00000001, 0x00000000,
    0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001d, 0x0000000b, 0x0000000a, 0x00040020, 0x0000000c, 0x00000000,
    0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000000, 0x00040015, 0x0000000e, 0x00000020, 0x00000000, 0x0004001e,
    0x0000000f, 0x0000000e, 0x0000000e, 0x00040020, 0x00000010, 0x00000009, 0x0000000f, 0x0004003b, 0x00000010, 0x00000011,
    0x00000009, 0x00040015, 0x00000012, 0x00000020, 0x00000001, 0x0004002b, 0x00000012, 0x00000013, 0x00000000, 0x00040020,
    0x00000014, 0x00000009, 0x0000000e, 0x00040020, 0x00000018, 0x00000000, 0x0000000a, 0x0002001a, 0x0000001b, 0x0003001d,
    0x0000001c, 0x0000001b, 0x00040020, 0x0000001d, 0x00000000, 0x0000001c, 0x0004003b, 0x0000001d, 0x0000001e, 0x00000000,
    0x0004002b, 0x00000012, 0x0000001f, 0x00000001, 0x00040020, 0x00000023, 0x00000000, 0x0000001b, 0x0003001b, 0x00000026,
    0x0000000a, 0x00040017, 0x00000028, 0x00000006, 0x00000002, 0x0004002b, 0x00000006, 0x00000029, 0x40200000, 0x0005002c,
    0x00000028, 0x0000002a, 0x00000029, 0x00000029, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x00050041, 0x00000014, 0x00000015, 0x00000011, 0x00000013, 0x0004003d, 0x0000000e, 0x00000016, 0x00000015,
    0x00040053, 0x0000000e, 0x00000017, 0x00000016, 0x00050041, 0x00000018, 0x00000019, 0x0000000d, 0x00000017, 0x0004003d,
    0x0000000a, 0x0000001a, 0x00000019, 0x00050041, 0x00000014, 0x00000020, 0x00000011, 0x0000001f, 0x0004003d, 0x0000000e,
    0x00000021, 0x00000020, 0x00040053, 0x0000000e, 0x00000022, 0x00000021, 0x00050041, 0x00000023, 0x00000024, 0x0000001e,
    0x00000022, 0x0004003d, 0x0000001b, 0x00000025, 0x00000024, 0x00050056, 0x00000026, 0x00000027, 0x0000001a, 0x00000025,
    0x00050057, 0x00000007, 0x0000002b, 0x00000027, 0x0000002a, 0x0003003e, 0x00000009, 0x0000002b, 0x000100fd, 0x00010038,
];

fn push_subobject<T: Copy>(buf: &mut Vec<u8>, tag: u32, payload: &T) {
    while !buf.len().is_multiple_of(8) {
        buf.push(0);
    }
    let align = std::mem::align_of::<T>().max(4);
    buf.extend_from_slice(&tag.to_le_bytes());
    while !buf.len().is_multiple_of(align) {
        buf.push(0);
    }
    // SAFETY: `T` is a `Copy` `#[repr(C)]` struct with initialized bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts((payload as *const T).cast::<u8>(), std::mem::size_of::<T>())
    };
    buf.extend_from_slice(bytes);
}

#[test]
fn vvl_standard_stream_and_derived_pso_overrides_take_effect_on_gpu() {
    let cfg = RuntimeConfig {
        surface_extent: SurfaceExtent::new(16, 16),
        ..RuntimeConfig::default()
    };
    let Some(host) = try_boot_vvl_host(cfg) else {
        return;
    };
    let dev = host.device_x().as_raw();

    type CreateGfxFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12GraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreateStreamFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12PipelineStateStreamDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreateDerivedFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *mut PsoXObject,
        u32,
        *const u8,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;

    // 1. Standard PSO: full RGBA write mask.
    let mut base_desc = D3d12GraphicsPipelineStateDesc {
        vs: D3d12ShaderBytecode {
            p_shader_bytecode: FS_TRI_VS_SPIRV.as_ptr().cast(),
            byte_length: std::mem::size_of_val(FS_TRI_VS_SPIRV),
        },
        ps: D3d12ShaderBytecode {
            p_shader_bytecode: COLOR_FS_SPIRV.as_ptr().cast(),
            byte_length: std::mem::size_of_val(COLOR_FS_SPIRV),
        },
        stream_output: D3d12StreamOutputDesc::default(),
        num_render_targets: 1,
        primitive_topology_type: 3,
        ..Default::default()
    };
    base_desc.rtv_formats[0] = 28;
    base_desc.rasterizer_state.cull_mode = 1; // NONE

    // SAFETY: Exercising valid `DeviceX` vtable entrypoints with live descriptors.
    let (base_pso, derived_pso, stream_pso) = unsafe {
        let create_gfx: CreateGfxFn = vtable_fn(dev, device_slots::CREATE_GRAPHICS_PIPELINE_STATE);
        let create_derived: CreateDerivedFn =
            vtable_fn(dev, device_slots::CREATE_DERIVED_PIPELINE_STATE);
        let create_stream: CreateStreamFn =
            vtable_fn(dev, device_slots::CREATE_PIPELINE_STATE_STREAM);

        let mut raw_base = std::ptr::null_mut();
        assert_eq!(
            create_gfx(dev, &base_desc, &IID_ID3D12_PIPELINE_STATE, &mut raw_base),
            S_OK
        );
        let base_pso = ComPtr::from_raw_owned(raw_base.cast::<PsoXObject>()).unwrap();

        // 2. Derived PSO (slot 55): 1 fixed 0x14c-byte (332 B) Tag 2 Blend override setting GREEN-only (0x2)!
        let mut derived_blend = D3d12BlendDesc::default();
        derived_blend.render_target[0].render_target_write_mask = 0x2; // GREEN only!
        let blend_bytes = std::slice::from_raw_parts(
            (&derived_blend as *const D3d12BlendDesc).cast::<u8>(),
            std::mem::size_of::<D3d12BlendDesc>(),
        );
        assert_eq!(blend_bytes.len(), 328);
        let mut rec_buf = vec![0u8; 0x14c];
        rec_buf[0..4].copy_from_slice(&2u32.to_le_bytes()); // tag = 2 (Blend)
        rec_buf[4..4 + blend_bytes.len()].copy_from_slice(blend_bytes);

        let mut raw_derived = std::ptr::null_mut();
        assert_eq!(
            create_derived(
                dev,
                base_pso.as_raw(),
                1,
                rec_buf.as_ptr(),
                &IID_ID3D12_PIPELINE_STATE,
                &mut raw_derived
            ),
            S_OK
        );
        let derived_pso = ComPtr::from_raw_owned(raw_derived.cast::<PsoXObject>()).unwrap();

        // 3. Stream PSO: VS + PS + BLEND with BLUE-only mask (0x4) + RTV_FORMATS.
        let mut stream_blend = D3d12BlendDesc::default();
        stream_blend.render_target[0].render_target_write_mask = 0x4; // BLUE only!
        let mut rt_arr = D3d12RtFormatArray {
            rt_formats: [0; 8],
            num_render_targets: 1,
        };
        rt_arr.rt_formats[0] = 28;
        let mut stream_bytes = Vec::new();
        push_subobject(&mut stream_bytes, 1, &base_desc.vs);
        push_subobject(&mut stream_bytes, 2, &base_desc.ps);
        push_subobject(&mut stream_bytes, 8, &stream_blend);
        push_subobject(&mut stream_bytes, 10, &base_desc.rasterizer_state);
        push_subobject(&mut stream_bytes, 15, &rt_arr);
        let sdesc = D3d12PipelineStateStreamDesc {
            size_in_bytes: stream_bytes.len(),
            p_pipeline_state_subobject_stream: stream_bytes.as_ptr().cast(),
        };
        let mut raw_stream = std::ptr::null_mut();
        assert_eq!(
            create_stream(dev, &sdesc, &IID_ID3D12_PIPELINE_STATE, &mut raw_stream),
            S_OK
        );
        let stream_pso = ComPtr::from_raw_owned(raw_stream.cast::<PsoXObject>()).unwrap();
        (base_pso, derived_pso, stream_pso)
    };

    let rtv_id = ResourceId(0x9001);
    host.submitter()
        .create_render_target_texture(rtv_id, 16, 16, vk::Format::R8G8B8A8_UNORM, 28)
        .unwrap();
    let rtv = RenderTargetView {
        resource: rtv_id,
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };

    let draw_white_and_read = |pso_id, token| -> [u8; 4] {
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.set_render_targets(&[rtv], None).unwrap();
        rec.clear_render_target(rtv, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
        rec.set_viewports(&[Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }]).unwrap();
        rec.set_scissors(&[ScissorRect { left: 0, top: 0, right: 16, bottom: 16 }]).unwrap();
        rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
        rec.set_graphics_pipeline(pso_id).unwrap();
        rec.set_root_data(
            PipelineBindPoint::Graphics,
            0,
            &[1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()],
        )
        .unwrap();
        rec.draw(3, 1, 0, 0).unwrap();
        let list = rec.close().unwrap();
        host.submitter()
            .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
            .unwrap();
        let on_present = host.device_x().inner.state.on_present.as_ref().unwrap();
        on_present(vk_d3d12x::PresentEvent {
            plane_count: 1,
            primary_resource: Some(rtv_id),
            primary_plane: None,
            overlay_plane: None,
            frame_token: token,
            sync: PresentSync::Immediate,
        });
        let _ = host.flush_present().unwrap();
        let frame = host.headless_host().unwrap().last_captured_frame().unwrap();
        [frame.pixels[0], frame.pixels[1], frame.pixels[2], frame.pixels[3]]
    };

    let base_px = draw_white_and_read(base_pso.inner.id, 1);
    let derived_px = draw_white_and_read(derived_pso.inner.id, 2);
    let stream_px = draw_white_and_read(stream_pso.inner.id, 3);

    assert!(base_px[0] >= 250 && base_px[1] >= 250 && base_px[2] >= 250, "base PSO writes white: {base_px:?}");
    assert!(derived_px[0] <= 2 && derived_px[1] >= 250 && derived_px[2] <= 2, "derived PSO tag-2 blend mask writes GREEN only: {derived_px:?}");
    assert!(stream_px[0] <= 2 && stream_px[1] <= 2 && stream_px[2] >= 250, "stream PSO blend mask writes BLUE only: {stream_px:?}");
    host.wait_idle(Duration::from_secs(5)).unwrap();
    let vvl_errors = host.validation_errors();
    assert!(vvl_errors.is_empty(), "expected 0 VVL errors, got: {vvl_errors:#?}");
}

#[test]
fn vvl_custom_border_color_sampler_samples_arbitrary_rgba_on_gpu() {
    let cfg = RuntimeConfig {
        surface_extent: SurfaceExtent::new(16, 16),
        ..RuntimeConfig::default()
    };
    let Some(host) = try_boot_vvl_host(cfg) else {
        return;
    };
    assert!(
        host.device().caps().custom_border_color
            && host.device().caps().custom_border_color_without_format,
        "Raphael must support VK_EXT_custom_border_color"
    );
    let dev = host.device_x().as_raw();

    type CreateGfxFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12GraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreateAtAddrFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u64,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreateDescHeapFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type HeapCpuStartFn = unsafe extern "win64" fn(*mut HeapXObject) -> u64;
    type CreateSrvFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *mut ResourceXObject,
        *const D3d12ShaderResourceViewDesc,
        D3d12CpuDescriptorHandle,
    );
    type CreateSmpFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12SamplerDesc,
        D3d12CpuDescriptorHandle,
    );

    // Create a 4x4 texture + shader-visible SRV & Sampler descriptor heaps + custom-border sampler!
    let tex_desc = D3d12ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 4,
        height: 4,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 1,
    };

    // SAFETY: Exercising valid `DeviceX` vtable entrypoints with live `HeapX` descriptor memory.
    let (tex_obj, pso_obj, _srv_heap, _smp_heap, srv_slot_mem, smp_slot_mem) = unsafe {
        let create_res: CreateAtAddrFn =
            vtable_fn(dev, device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X);
        let create_desc_heap: CreateDescHeapFn =
            vtable_fn(dev, device_slots::CREATE_DESCRIPTOR_HEAP);
        let create_srv: CreateSrvFn = vtable_fn(dev, device_slots::CREATE_SHADER_RESOURCE_VIEW);
        let create_smp: CreateSmpFn = vtable_fn(dev, device_slots::CREATE_SAMPLER);
        let create_gfx: CreateGfxFn = vtable_fn(dev, device_slots::CREATE_GRAPHICS_PIPELINE_STATE);

        let mut raw_srv_heap = std::ptr::null_mut();
        assert_eq!(
            create_desc_heap(
                dev,
                &D3d12DescriptorHeapDesc {
                    heap_type: 0,
                    num_descriptors: 4,
                    flags: 1,
                    node_mask: 0,
                },
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut raw_srv_heap,
            ),
            S_OK
        );
        let srv_heap = ComPtr::from_raw_owned(raw_srv_heap.cast::<HeapXObject>()).unwrap();

        let mut raw_smp_heap = std::ptr::null_mut();
        assert_eq!(
            create_desc_heap(
                dev,
                &D3d12DescriptorHeapDesc {
                    heap_type: 1,
                    num_descriptors: 4,
                    flags: 1,
                    node_mask: 0,
                },
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut raw_smp_heap,
            ),
            S_OK
        );
        let smp_heap = ComPtr::from_raw_owned(raw_smp_heap.cast::<HeapXObject>()).unwrap();

        let heap_cpu_start: HeapCpuStartFn = vtable_fn(
            srv_heap.as_raw(),
            heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START,
        );
        let srv_va = heap_cpu_start(srv_heap.as_raw());
        let smp_va = heap_cpu_start(smp_heap.as_raw());

        let mut raw_tex = std::ptr::null_mut();
        assert_eq!(
            create_res(
                dev,
                0x2_3000_0000,
                &tex_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_tex
            ),
            S_OK
        );
        let tex_obj = ComPtr::from_raw_owned(raw_tex.cast::<ResourceXObject>()).unwrap();

        let srv_desc = D3d12ShaderResourceViewDesc {
            format: 28,
            view_dimension: 4, // TEXTURE2D
            shader_4_component_mapping: 0x1688,
            param0: 0,
            param1: 1,
            ..Default::default()
        };
        create_srv(dev, tex_obj.as_raw(), &srv_desc, D3d12CpuDescriptorHandle { ptr: srv_va });

        let smp_desc = D3d12SamplerDesc {
            filter: 0x0, // MIN_MAG_MIP_POINT
            address_u: 4, // CLAMP_TO_BORDER
            address_v: 4,
            address_w: 4,
            border_color: [0.25, 0.5, 0.75, 1.0],
            ..Default::default()
        };
        create_smp(dev, &smp_desc, D3d12CpuDescriptorHandle { ptr: smp_va });

        let mut srv_slot_mem = [0u32; 8];
        let mut smp_slot_mem = [0u32; 4];
        std::ptr::copy_nonoverlapping(srv_va as *const u32, srv_slot_mem.as_mut_ptr(), 8);
        std::ptr::copy_nonoverlapping(smp_va as *const u32, smp_slot_mem.as_mut_ptr(), 4);

        let mut pso_desc = D3d12GraphicsPipelineStateDesc {
            vs: D3d12ShaderBytecode {
                p_shader_bytecode: FS_TRI_VS_SPIRV.as_ptr().cast(),
                byte_length: std::mem::size_of_val(FS_TRI_VS_SPIRV),
            },
            ps: D3d12ShaderBytecode {
                p_shader_bytecode: BORDER_SAMPLE_FS_SPIRV.as_ptr().cast(),
                byte_length: std::mem::size_of_val(BORDER_SAMPLE_FS_SPIRV),
            },
            stream_output: D3d12StreamOutputDesc::default(),
            num_render_targets: 1,
            primitive_topology_type: 3,
            ..Default::default()
        };
        pso_desc.rtv_formats[0] = 28;
        pso_desc.rasterizer_state.cull_mode = 1;
        let mut raw_pso = std::ptr::null_mut();
        assert_eq!(
            create_gfx(dev, &pso_desc, &IID_ID3D12_PIPELINE_STATE, &mut raw_pso),
            S_OK
        );
        let pso_obj = ComPtr::from_raw_owned(raw_pso.cast::<PsoXObject>()).unwrap();
        (tex_obj, pso_obj, srv_heap, smp_heap, srv_slot_mem, smp_slot_mem)
    };

    // T# dword 6 encodes `(0xA << 28) | (kind << 16) | (slot_index & 0xFFFF)`.
    let tex_slot = srv_slot_mem[6] & 0xFFFF;
    assert_ne!(tex_slot, 0, "CreateSRV must stamp non-zero bindless slot in T# dword 6");
    let smp_slot = host
        .descriptor_manager()
        .lookup_sampler_slot(smp_slot_mem, [0.25, 0.5, 0.75, 1.0])
        .expect("bindless custom border sampler slot");
    assert!(
        host.descriptor_manager().custom_border_samplers_allocated() >= 1,
        "custom border color sampler should allocate a VK_EXT_custom_border_color sampler"
    );

    let rtv_id = ResourceId(0x9100);
    host.submitter()
        .create_render_target_texture(rtv_id, 16, 16, vk::Format::R8G8B8A8_UNORM, 28)
        .unwrap();
    let tex_rtv = RenderTargetView {
        resource: tex_obj.inner.id,
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let out_rtv = RenderTargetView {
        resource: rtv_id,
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    // Transition source texture from UNDEFINED -> RENDER_TARGET -> SHADER_RESOURCE cleanly.
    rec.clear_render_target(tex_rtv, [1.0, 0.0, 0.0, 1.0], &[]).unwrap();
    rec.resource_barriers(&[vk_cmd_ir::ResourceBarrier::Transition {
        resource: tex_obj.inner.id,
        subresource: u32::MAX,
        before: vk_cmd_ir::ResourceStates(0x4), // RENDER_TARGET
        after: vk_cmd_ir::ResourceStates(0x80), // PIXEL_SHADER_RESOURCE
    }])
    .unwrap();
    rec.set_render_targets(&[out_rtv], None).unwrap();
    rec.clear_render_target(out_rtv, [0.0, 0.0, 0.0, 1.0], &[]).unwrap();
    rec.set_viewports(&[Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }]).unwrap();
    rec.set_scissors(&[ScissorRect { left: 0, top: 0, right: 16, bottom: 16 }]).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
    rec.set_graphics_pipeline(pso_obj.inner.id).unwrap();
    rec.set_root_data(PipelineBindPoint::Graphics, 0, &[tex_slot, smp_slot]).unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    let list = rec.close().unwrap();

    host.submitter()
        .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
        .unwrap();
    let on_present = host.device_x().inner.state.on_present.as_ref().unwrap();
    on_present(vk_d3d12x::PresentEvent {
        plane_count: 1,
        primary_resource: Some(rtv_id),
        primary_plane: None,
        overlay_plane: None,
        frame_token: 1,
        sync: PresentSync::Immediate,
    });
    let _ = host.flush_present().unwrap();
    let frame = host.headless_host().unwrap().last_captured_frame().unwrap();
    // Custom border color [0.25, 0.5, 0.75, 1.0] -> bytes ~[64, 128, 191, 255]!
    assert!(frame.pixels[0].abs_diff(64) <= 2, "R got {}, expected ~64", frame.pixels[0]);
    assert!(frame.pixels[1].abs_diff(128) <= 2, "G got {}, expected ~128", frame.pixels[1]);
    assert!(frame.pixels[2].abs_diff(191) <= 2, "B got {}, expected ~191", frame.pixels[2]);

    host.wait_idle(Duration::from_secs(5)).unwrap();
    let vvl_errors = host.validation_errors();
    assert!(vvl_errors.is_empty(), "expected 0 VVL errors, got: {vvl_errors:#?}");
}

#[test]
fn vvl_two_plane_present_x_blends_overlay_with_dest_rect_on_gpu() {
    let cfg = RuntimeConfig {
        surface_extent: SurfaceExtent::new(32, 32),
        ..RuntimeConfig::default()
    };
    let Some(host) = try_boot_vvl_host(cfg) else {
        return;
    };
    let dev = host.device_x().as_raw();

    type CreateQueueFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreateAtAddrFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u64,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type PresentXFn = unsafe extern "win64" fn(
        *mut QueueXObject,
        u32,
        *const D3d12XboxPresentPlaneParameters,
        *const D3d12XboxPresentParameters,
    ) -> HResult;

    let rdesc = D3d12ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 32,
        height: 32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 1,
    };

    // SAFETY: Exercising valid `DeviceX` & `QueueX::PresentX` vtable entrypoints.
    let (queue, p0_obj, p1_obj) = unsafe {
        let create_q: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);
        let create_res: CreateAtAddrFn =
            vtable_fn(dev, device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X);
        let mut raw_q = std::ptr::null_mut();
        assert_eq!(
            create_q(dev, &D3d12CommandQueueDesc::default(), &IID_ID3D12_COMMAND_QUEUE, &mut raw_q),
            S_OK
        );
        let queue = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();
        let mut raw_p0 = std::ptr::null_mut();
        let mut raw_p1 = std::ptr::null_mut();
        assert_eq!(
            create_res(dev, 0x2_4000_0000, &rdesc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_p0),
            S_OK
        );
        assert_eq!(
            create_res(dev, 0x2_4100_0000, &rdesc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_p1),
            S_OK
        );
        (
            queue,
            ComPtr::from_raw_owned(raw_p0.cast::<ResourceXObject>()).unwrap(),
            ComPtr::from_raw_owned(raw_p1.cast::<ResourceXObject>()).unwrap(),
        )
    };

    // Clear plane 0 to RED and plane 1 (HUD overlay) to opaque BLUE.
    let rtv0 = RenderTargetView {
        resource: p0_obj.inner.id,
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let rtv1 = RenderTargetView {
        resource: p1_obj.inner.id,
        base_va: GpuVa(0),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.clear_render_target(rtv0, [1.0, 0.0, 0.0, 1.0], &[]).unwrap();
    rec.clear_render_target(rtv1, [0.0, 0.0, 1.0, 1.0], &[]).unwrap();
    let list = rec.close().unwrap();
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
        .unwrap();

    // Present 2 planes through real QueueX::PresentX: plane 1 placed on right half [0.5, 0.0, 1.0, 1.0]!
    let p0_ptrs = [p0_obj.as_void_ptr()];
    let p1_ptrs = [p1_obj.as_void_ptr()];
    let right_half = [0.5f32, 0.0, 1.0, 1.0];
    let planes = [
        D3d12XboxPresentPlaneParameters {
            token: 0,
            resource_count: 1,
            pp_resources: p0_ptrs.as_ptr(),
            ..Default::default()
        },
        D3d12XboxPresentPlaneParameters {
            token: 0,
            resource_count: 1,
            pp_resources: p1_ptrs.as_ptr(),
            p_dest_placement_base: &right_half,
            flags: 1, // overlay
            ..Default::default()
        },
    ];
    // SAFETY: `planes` and `queue` are live across `PresentX`.
    unsafe {
        let present_x: PresentXFn = vtable_fn(
            queue.as_raw(),
            ConsoleAbiEra::Newer.queue_slot(queue_slots::OLDER_PRESENT_X),
        );
        assert_eq!(present_x(queue.as_raw(), 2, planes.as_ptr(), std::ptr::null()), S_OK);
    }

    let _ = host.flush_present().unwrap();
    let frame = host.headless_host().unwrap().last_captured_frame().unwrap();
    assert_eq!(frame.extent, SurfaceExtent::new(32, 32));
    let px = |x: usize, y: usize| -> [u8; 4] {
        let off = (y * 32 + x) * 4;
        frame.pixels[off..off + 4].try_into().unwrap()
    };
    let left = px(4, 16);
    let right = px(24, 16);
    assert!(left[0] >= 250 && left[1] <= 2 && left[2] <= 2, "left half must show plane 0 RED: {left:?}");
    assert!(right[0] <= 2 && right[1] <= 2 && right[2] >= 250, "right half must show plane 1 BLUE overlay: {right:?}");

    host.wait_idle(Duration::from_secs(5)).unwrap();
    let vvl_errors = host.validation_errors();
    assert!(vvl_errors.is_empty(), "expected 0 VVL errors, got: {vvl_errors:#?}");
}

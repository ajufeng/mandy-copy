//! Clean-room unit tests for Pass 2C `vk-d3d12x` parity:
//! 1. Standard 656 B `CreateGraphicsPipelineState` full fixed-function decode.
//! 2. `CreatePipelineState` subobject stream (PC + Xbox console enum remapping, AS/MS, DS2/Raster2).
//! 3. `CreateDerivedPipelineState` (slot 55) override record decoding (tags 0/1/2/3/5).
//! 4. `ListX` slot 147 `OMSetFrontAndBackStencilRef` IR recording & `WaitValue` split restore.
//! 5. `QueueX::PresentX` 2-plane overlay + rects + color space + scale filter + flags preservation.

use std::ffi::c_void;
use std::sync::Arc;

use parking_lot::Mutex;
use vk_cmd_ir::{Command, PipelineId, ResourceId, RestoreOp};
use vk_d3d12x::abi::{ConsoleAbiEra, device_slots, list_slots, queue_slots, vtable_fn};
use vk_d3d12x::com::ComPtr;
use vk_d3d12x::device::pso_types::{
    D3d12DepthStencilDesc2, D3d12DepthStencilOpDesc1, D3d12GraphicsPipelineStateDesc,
    D3d12InputElementDesc, D3d12RasterizerDesc2, D3d12RtFormatArray, D3d12StreamOutputDesc,
};
use vk_d3d12x::device::{DeviceXObject, create_device_x};
use vk_d3d12x::hooks::{
    GuestComputePsoRequest, GuestGraphicsPsoRequest, PipelineCreationHook,
};
use vk_pipelines::DerivedPsoOverride;
use vk_d3d12x::list::ListXObject;
use vk_d3d12x::objects::{AllocatorXObject, PsoXObject, ResourceXObject};
use vk_d3d12x::queue::QueueXObject;
use vk_d3d12x::state::{DeviceRuntimeConfig, PresentEvent};
use vk_d3d12x::types::{
    D3d12CommandQueueDesc, D3d12PipelineStateStreamDesc, D3d12Rect, D3d12ResourceDesc,
    D3d12ShaderBytecode, D3d12XboxPresentParameters, D3d12XboxPresentPlaneParameters,
    DxgiSampleDesc, Guid, HResult, IID_ID3D12_COMMAND_ALLOCATOR, IID_ID3D12_COMMAND_QUEUE,
    IID_ID3D12_GRAPHICS_COMMAND_LIST, IID_ID3D12_PIPELINE_STATE, IID_ID3D12_RESOURCE, S_OK,
};

#[derive(Default)]
struct CapturePipelineHook {
    gfx_reqs: Mutex<Vec<GuestGraphicsPsoRequest>>,
    derived: Mutex<Vec<(PipelineId, PipelineId, Vec<DerivedPsoOverride>)>>,
}

impl PipelineCreationHook for CapturePipelineHook {
    fn on_create_graphics_pso(&self, req: GuestGraphicsPsoRequest) {
        self.gfx_reqs.lock().push(req);
    }
    fn on_create_compute_pso(&self, _req: GuestComputePsoRequest) {}
    fn on_create_derived_pso(
        &self,
        derived_id: PipelineId,
        base_id: PipelineId,
        overrides: &[DerivedPsoOverride],
    ) {
        self.derived
            .lock()
            .push((derived_id, base_id, overrides.to_vec()));
    }
}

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
fn standard_stream_and_derived_pso_decode_full_fixed_function_state() {
    let hook = Arc::new(CapturePipelineHook::default());
    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        pipeline_hook: Some(Arc::clone(&hook) as Arc<dyn PipelineCreationHook>),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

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

    let dummy_vs = [0x0723_0203u32, 0x0001_0500, 0, 1, 0];
    let dummy_ps = [0x0723_0203u32, 0x0001_0500, 0, 2, 0];
    let dummy_as = [0x0723_0203u32, 0x0001_0500, 0, 3, 0];
    let dummy_ms = [0x0723_0203u32, 0x0001_0500, 0, 4, 0];

    let input_elems = [
        D3d12InputElementDesc {
            semantic_name: c"POSITION".as_ptr().cast(),
            semantic_index: 0,
            format: 6, // R32G32B32_FLOAT
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: 0, // PER_VERTEX
            instance_data_step_rate: 0,
        },
        D3d12InputElementDesc {
            semantic_name: c"COLOR".as_ptr().cast(),
            semantic_index: 0,
            format: 2, // R32G32B32A32_FLOAT
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: 1, // PER_INSTANCE
            instance_data_step_rate: 2,
        },
    ];

    let mut desc = D3d12GraphicsPipelineStateDesc {
        vs: D3d12ShaderBytecode {
            p_shader_bytecode: dummy_vs.as_ptr().cast(),
            byte_length: std::mem::size_of_val(&dummy_vs),
        },
        ps: D3d12ShaderBytecode {
            p_shader_bytecode: dummy_ps.as_ptr().cast(),
            byte_length: std::mem::size_of_val(&dummy_ps),
        },
        stream_output: D3d12StreamOutputDesc::default(),
        sample_mask: 0x00FF_00AA,
        num_render_targets: 1,
        dsv_format: 45, // D24_UNORM_S8_UINT
        sample_desc: DxgiSampleDesc {
            count: 4,
            quality: 0,
        },
        ib_strip_cut_value: 2, // 0xFFFFFFFF
        primitive_topology_type: 3, // TRIANGLE
        ..Default::default()
    };
    desc.rtv_formats[0] = 28; // R8G8B8A8_UNORM
    desc.blend_state.alpha_to_coverage_enable = 1;
    desc.blend_state.render_target[0].blend_enable = 1;
    desc.blend_state.render_target[0].src_blend = 5; // SRC_ALPHA
    desc.blend_state.render_target[0].dest_blend = 6; // INV_SRC_ALPHA
    desc.blend_state.render_target[0].render_target_write_mask = 0x7;
    desc.rasterizer_state.fill_mode = 2; // WIREFRAME
    desc.rasterizer_state.cull_mode = 2; // FRONT
    desc.rasterizer_state.front_counter_clockwise = 1;
    desc.rasterizer_state.depth_clip_enable = 0; // -> depth_clamp_enable = true
    desc.rasterizer_state.conservative_raster = 1;
    desc.depth_stencil_state.depth_enable = 1;
    desc.depth_stencil_state.stencil_enable = 1;
    desc.depth_stencil_state.stencil_read_mask = 0x3F;
    desc.depth_stencil_state.stencil_write_mask = 0x1F;
    desc.input_layout.p_input_element_descs = input_elems.as_ptr();
    desc.input_layout.num_elements = input_elems.len() as u32;

    // SAFETY: Exercising standard, stream, and derived PSO vtable entrypoints on valid `DeviceX`.
    let base_pso = unsafe {
        let create_gfx: CreateGfxFn = vtable_fn(dev, device_slots::CREATE_GRAPHICS_PIPELINE_STATE);
        let mut raw_pso = std::ptr::null_mut();
        assert_eq!(
            create_gfx(dev, &desc, &IID_ID3D12_PIPELINE_STATE, &mut raw_pso),
            S_OK
        );
        ComPtr::from_raw_owned(raw_pso.cast::<PsoXObject>()).unwrap()
    };

    // 1. Verify standard PSO decoded all fixed-function state fields.
    {
        let reqs = hook.gfx_reqs.lock();
        assert_eq!(reqs.len(), 1);
        let fixed = reqs[0].fixed_state.as_ref().expect("fixed_state decoded");
        assert_eq!(fixed.sample_mask, 0x00FF_00AA);
        assert_eq!(fixed.sample_count, vk_pipelines::map_d3d12_sample_count(4));
        assert_eq!(
            fixed.rendering.color_formats.as_slice(),
            &[vk_pipelines::dxgi_format_to_vk(28)]
        );
        assert_eq!(
            fixed.rendering.depth_format,
            vk_pipelines::map_d3d12_dsv_format(45).0
        );
        assert!(fixed.primitive_restart_enable);
        assert!(fixed.rasterizer.depth_clamp_enable);
        assert!(fixed.rasterizer.conservative_raster_enable);
        assert!(fixed.depth_stencil.depth_test_enable);
        assert!(fixed.depth_stencil.stencil_test_enable);
        assert_eq!(fixed.depth_stencil.front.compare_mask, 0x3F);
        assert_eq!(fixed.depth_stencil.front.write_mask, 0x1F);
        assert!(fixed.blend.alpha_to_coverage_enable);
        assert!(fixed.blend.attachments[0].blend_enable);
        assert_eq!(fixed.vertex_input.bindings.len(), 2);
        assert_eq!(fixed.vertex_input.binding_divisors.len(), 1);
        assert_eq!(fixed.vertex_input.binding_divisors[0].binding, 1);
        assert_eq!(fixed.vertex_input.binding_divisors[0].divisor, 2);
    }

    // 2. Console subobject stream with console AS(23)+MS(24) remapping, DS2(28), Raster2(29), RTV.
    let mut stream_bytes = Vec::new();
    let as_bc = D3d12ShaderBytecode {
        p_shader_bytecode: dummy_as.as_ptr().cast(),
        byte_length: std::mem::size_of_val(&dummy_as),
    };
    let ms_bc = D3d12ShaderBytecode {
        p_shader_bytecode: dummy_ms.as_ptr().cast(),
        byte_length: std::mem::size_of_val(&dummy_ms),
    };
    let ps_bc = D3d12ShaderBytecode {
        p_shader_bytecode: dummy_ps.as_ptr().cast(),
        byte_length: std::mem::size_of_val(&dummy_ps),
    };
    let mut rt_arr = D3d12RtFormatArray {
        rt_formats: [0; 8],
        num_render_targets: 1,
    };
    rt_arr.rt_formats[0] = 28;
    let ds2 = D3d12DepthStencilDesc2 {
        depth_enable: 1,
        depth_write_mask: 1,
        depth_func: 4, // LESS_EQUAL
        stencil_enable: 1,
        front_face: D3d12DepthStencilOpDesc1 {
            stencil_fail_op: 1,
            stencil_depth_fail_op: 1,
            stencil_pass_op: 3, // REPLACE
            stencil_func: 3,    // EQUAL
            stencil_read_mask: 0xAA,
            stencil_write_mask: 0x55,
            _pad: [0; 2],
        },
        back_face: D3d12DepthStencilOpDesc1 {
            stencil_fail_op: 1,
            stencil_depth_fail_op: 1,
            stencil_pass_op: 1,
            stencil_func: 8, // ALWAYS
            stencil_read_mask: 0xF0,
            stencil_write_mask: 0x0F,
            _pad: [0; 2],
        },
        depth_bounds_test_enable: 1,
    };
    let rast2 = D3d12RasterizerDesc2 {
        fill_mode: 3,
        cull_mode: 3, // BACK
        front_counter_clockwise: 0,
        depth_bias: 0.0,
        depth_bias_clamp: 0.0,
        slope_scaled_depth_bias: 0.0,
        depth_clip_enable: 1,
        line_rasterization_mode: 0,
        forced_sample_count: 0,
        conservative_raster: 1,
    };
    // Console enum IDs: AS=23 -> PC 24, MS=24 -> PC 25, DS2=25 -> PC 26, RAST2=27 -> PC 28;
    // unshifted tags: PS=2, RENDER_TARGET_FORMATS=15.
    push_subobject(&mut stream_bytes, 23, &as_bc);
    push_subobject(&mut stream_bytes, 24, &ms_bc);
    push_subobject(&mut stream_bytes, 2, &ps_bc);
    push_subobject(&mut stream_bytes, 15, &rt_arr);
    push_subobject(&mut stream_bytes, 25, &ds2);
    push_subobject(&mut stream_bytes, 27, &rast2);

    let stream_desc = D3d12PipelineStateStreamDesc {
        size_in_bytes: stream_bytes.len(),
        p_pipeline_state_subobject_stream: stream_bytes.as_ptr().cast(),
    };
    // SAFETY: `stream_bytes` stays alive across `CreatePipelineState`.
    let _mesh_pso = unsafe {
        let create_stream: CreateStreamFn =
            vtable_fn(dev, device_slots::CREATE_PIPELINE_STATE_STREAM);
        let mut raw_pso = std::ptr::null_mut();
        assert_eq!(
            create_stream(dev, &stream_desc, &IID_ID3D12_PIPELINE_STATE, &mut raw_pso),
            S_OK
        );
        ComPtr::from_raw_owned(raw_pso.cast::<PsoXObject>()).unwrap()
    };
    {
        let reqs = hook.gfx_reqs.lock();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[1].as_shader.is_some(), "console AS tag 23 -> PC 24");
        assert!(reqs[1].ms_shader.is_some(), "console MS tag 24 -> PC 25");
        let fixed = reqs[1].fixed_state.as_ref().expect("stream fixed_state");
        let ds = fixed.depth_stencil;
        assert!(ds.depth_bounds_test_enable);
        assert_eq!(ds.front.compare_mask, 0xAA);
        assert_eq!(ds.front.write_mask, 0x55);
        assert_eq!(ds.back.compare_mask, 0xF0);
        assert_eq!(ds.back.write_mask, 0x0F);
        assert!(fixed.rasterizer.conservative_raster_enable);
    }

    // 3. Derived PSO (slot 55): contiguous array of `count` fixed 0x14c-byte (332 B) records.
    const REC_STRIDE: usize = 0x14c;
    let mut rec_buf = vec![0u8; 2 * REC_STRIDE];
    // Record 0: tag 3 (SampleMask) = 0x0000_0005 at payload +0.
    rec_buf[0..4].copy_from_slice(&3u32.to_le_bytes());
    rec_buf[4..8].copy_from_slice(&0x0000_0005u32.to_le_bytes());
    // Record 1: tag 5 (StencilMasks) — read_mask at payload +0x10, write_mask at payload +0x11.
    rec_buf[REC_STRIDE..REC_STRIDE + 4].copy_from_slice(&5u32.to_le_bytes());
    rec_buf[REC_STRIDE + 4 + 0x10] = 0x77;
    rec_buf[REC_STRIDE + 4 + 0x11] = 0x33;

    // SAFETY: `base_pso` and `rec_buf` are valid across `CreateDerivedPipelineState`.
    let _derived_pso = unsafe {
        let create_derived: CreateDerivedFn =
            vtable_fn(dev, device_slots::CREATE_DERIVED_PIPELINE_STATE);
        let mut raw_pso = std::ptr::null_mut();
        assert_eq!(
            create_derived(
                dev,
                base_pso.as_raw(),
                2,
                rec_buf.as_ptr(),
                &IID_ID3D12_PIPELINE_STATE,
                &mut raw_pso
            ),
            S_OK
        );
        ComPtr::from_raw_owned(raw_pso.cast::<PsoXObject>()).unwrap()
    };
    {
        let derived = hook.derived.lock();
        assert_eq!(derived.len(), 1);
        assert_ne!(derived[0].0, derived[0].1);
        assert_eq!(derived[0].2.len(), 2);
        assert!(matches!(derived[0].2[0], DerivedPsoOverride::SampleMask(5)));
        assert!(matches!(
            derived[0].2[1],
            DerivedPsoOverride::StencilMasks {
                read_mask: 0x77,
                write_mask: 0x33
            }
        ));
    }
}

#[test]
fn console_stream_vs_ps_ds2_tag25_no_deref_and_order_independent_code_base() {
    let hook = Arc::new(CapturePipelineHook::default());
    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        pipeline_hook: Some(Arc::clone(&hook) as Arc<dyn PipelineCreationHook>),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type CreateStreamFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12PipelineStateStreamDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;

    let dummy_vs = [0x0723_0203u32, 0x0001_0500, 0, 11, 0];
    let dummy_ps = [0x0723_0203u32, 0x0001_0500, 0, 22, 0];
    let vs_bc = D3d12ShaderBytecode {
        p_shader_bytecode: dummy_vs.as_ptr().cast(),
        byte_length: std::mem::size_of_val(&dummy_vs),
    };
    let ps_bc = D3d12ShaderBytecode {
        p_shader_bytecode: dummy_ps.as_ptr().cast(),
        byte_length: std::mem::size_of_val(&dummy_ps),
    };
    // Xbox console DEPTH_STENCIL2 sits at raw tag 25 (same raw value as PC MS!).
    // Its first 16 bytes (`depth_enable=1, depth_write_mask=1, depth_func=4, stencil_enable=1`)
    // would be an unmapped non-null pointer + huge length if speculatively dereferenced as PC MS!
    let ds2 = D3d12DepthStencilDesc2 {
        depth_enable: 1,
        depth_write_mask: 1,
        depth_func: 4, // LESS_EQUAL
        stencil_enable: 1,
        front_face: D3d12DepthStencilOpDesc1 {
            stencil_fail_op: 1,
            stencil_depth_fail_op: 1,
            stencil_pass_op: 3,
            stencil_func: 3,
            stencil_read_mask: 0xAA,
            stencil_write_mask: 0x55,
            _pad: [0; 2],
        },
        back_face: D3d12DepthStencilOpDesc1 {
            stencil_fail_op: 1,
            stencil_depth_fail_op: 1,
            stencil_pass_op: 3,
            stencil_func: 6,
            stencil_read_mask: 0xCC,
            stencil_write_mask: 0x33,
            _pad: [0; 2],
        },
        depth_bounds_test_enable: 1,
    };

    // Deliberately list PS (tag 2) BEFORE VS (tag 1), followed by console DEPTH_STENCIL2 (tag 25)
    // with NO earlier unknown PC tag.
    let mut stream_bytes = Vec::new();
    push_subobject(&mut stream_bytes, 2, &ps_bc);
    push_subobject(&mut stream_bytes, 1, &vs_bc);
    push_subobject(&mut stream_bytes, 25, &ds2);
    let stream_desc = D3d12PipelineStateStreamDesc {
        size_in_bytes: stream_bytes.len(),
        p_pipeline_state_subobject_stream: stream_bytes.as_ptr().cast(),
    };

    // SAFETY: `stream_bytes` and embedded `dummy_vs`/`dummy_ps` stay live across the call.
    let _pso = unsafe {
        let create_stream: CreateStreamFn =
            vtable_fn(dev, device_slots::CREATE_PIPELINE_STATE_STREAM);
        let mut raw_pso = std::ptr::null_mut();
        assert_eq!(
            create_stream(dev, &stream_desc, &IID_ID3D12_PIPELINE_STATE, &mut raw_pso),
            S_OK
        );
        ComPtr::from_raw_owned(raw_pso.cast::<PsoXObject>()).unwrap()
    };

    let reqs = hook.gfx_reqs.lock();
    assert_eq!(reqs.len(), 1);
    assert!(reqs[0].vs.is_some());
    assert!(reqs[0].ps.is_some());
    assert!(reqs[0].ms_shader.is_none(), "console tag 25 must decode as DS2, not MS");
    assert_eq!(
        reqs[0].code_base,
        dummy_vs.as_ptr() as usize as u64,
        "code_base must deterministically prefer VS over PS regardless of stream order"
    );
    let fixed = reqs[0].fixed_state.as_ref().expect("fixed_state decoded");
    assert!(fixed.depth_stencil.depth_test_enable);
    assert!(fixed.depth_stencil.depth_write_enable);
    assert!(fixed.depth_stencil.depth_bounds_test_enable);
    assert_eq!(fixed.depth_stencil.front.compare_mask, 0xAA);
    assert_eq!(fixed.depth_stencil.front.write_mask, 0x55);
    assert_eq!(fixed.depth_stencil.back.compare_mask, 0xCC);
    assert_eq!(fixed.depth_stencil.back.write_mask, 0x33);
}

#[test]
fn list_slot_147_records_separate_front_back_stencil_ref_across_wait_split() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        abi_era: ConsoleAbiEra::Newer,
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type CreateAllocFn =
        unsafe extern "win64" fn(*mut DeviceXObject, u32, *const Guid, *mut *mut c_void) -> HResult;
    type CreateListFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u32,
        u32,
        *mut AllocatorXObject,
        *mut PsoXObject,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type SetFbStencilFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32);
    type WaitVal64Fn = unsafe extern "win64" fn(*mut ListXObject, u64, u32, u64, u64);
    type DrawFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u32, u32);
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;

    // SAFETY: Exercising valid `DeviceX` and `ListX` COM entrypoints.
    unsafe {
        let create_alloc: CreateAllocFn = vtable_fn(dev, device_slots::CREATE_COMMAND_ALLOCATOR);
        let create_list: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);
        let mut raw_alloc = std::ptr::null_mut();
        assert_eq!(
            create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut raw_alloc),
            S_OK
        );
        let alloc = ComPtr::from_raw_owned(raw_alloc.cast::<AllocatorXObject>()).unwrap();
        let mut raw_list = std::ptr::null_mut();
        assert_eq!(
            create_list(
                dev,
                0,
                0,
                alloc.as_raw(),
                std::ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut raw_list
            ),
            S_OK
        );
        let list = ComPtr::from_raw_owned(raw_list.cast::<ListXObject>()).unwrap();
        let set_fb: SetFbStencilFn = vtable_fn(
            list.as_raw(),
            list_slots::NEWER_OM_SET_FRONT_AND_BACK_STENCIL_REF,
        );
        let wait64: WaitVal64Fn = vtable_fn(
            list.as_raw(),
            ConsoleAbiEra::Newer.list_slot(list_slots::OLDER_WAIT_VALUE_64),
        );
        let draw: DrawFn = vtable_fn(list.as_raw(), list_slots::DRAW_INSTANCED);
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);

        set_fb(list.as_raw(), 0x22, 0x99);
        draw(list.as_raw(), 3, 1, 0, 0);
        // Trigger a mid-list WaitValue split and confirm entry_state carries front=0x22, back=0x99!
        wait64(list.as_raw(), 0x2_0000_1000, 3, 1, 0);
        draw(list.as_raw(), 3, 1, 0, 0);
        assert_eq!(close(list.as_raw()), S_OK);

        let recorded = list.inner.closed_snapshot().expect("closed list");
        assert!(recorded.commands().contains(&Command::SetFrontAndBackStencilRef {
            front: 0x22,
            back: 0x99,
        }));
        assert_eq!(recorded.segments().len(), 2);
        let snap = recorded.segments()[1]
            .entry_state
            .expect("segment 1 entry state");
        let mut ops = Vec::new();
        snap.emit_restore_ops(recorded.arena(), |op| ops.push(op));
        assert!(ops.contains(&RestoreOp::SetFrontAndBackStencilRef {
            front: 0x22,
            back: 0x99,
        }));
    }
}

#[test]
fn present_x_preserves_two_planes_rects_color_space_filter_and_flags() {
    let seen: Arc<Mutex<Vec<PresentEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_cb = Arc::clone(&seen);
    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        on_present: Some(Arc::new(move |ev| seen_cb.lock().push(ev))),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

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

    // SAFETY: Exercising 2-plane `QueueX::PresentX` ABI on valid COM objects.
    unsafe {
        let create_q: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);
        let create_res: CreateAtAddrFn =
            vtable_fn(dev, device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X);
        let mut raw_q = std::ptr::null_mut();
        let qdesc = D3d12CommandQueueDesc::default();
        assert_eq!(
            create_q(dev, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q),
            S_OK
        );
        let queue = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();

        let rdesc = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 1920,
            height: 1080,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 0,
            flags: 1,
        };
        let mut raw_r0 = std::ptr::null_mut();
        let mut raw_r1 = std::ptr::null_mut();
        assert_eq!(
            create_res(
                dev,
                0x2_1000_0000,
                &rdesc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_r0
            ),
            S_OK
        );
        assert_eq!(
            create_res(
                dev,
                0x2_2000_0000,
                &rdesc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_r1
            ),
            S_OK
        );
        let r0 = ComPtr::from_raw_owned(raw_r0.cast::<ResourceXObject>()).unwrap();
        let r1 = ComPtr::from_raw_owned(raw_r1.cast::<ResourceXObject>()).unwrap();
        let id0: ResourceId = r0.inner.id;
        let id1: ResourceId = r1.inner.id;

        let p0_res = [r0.as_void_ptr()];
        let p1_res = [r1.as_void_ptr()];
        let src0 = D3d12Rect {
            left: 10,
            top: 20,
            right: 1910,
            bottom: 1060,
        };
        let dst1 = [0.25f32, 0.5, 0.75, 1.0];
        let planes = [
            D3d12XboxPresentPlaneParameters {
                token: 7,
                resource_count: 1,
                pp_resources: p0_res.as_ptr(),
                p_src_view_rects: &src0,
                p_dest_placement_base: std::ptr::null(),
                color_space: 12, // HDR10 ST.2084
                scale_filter: 2, // linear
                flags: 0,
                ..Default::default()
            },
            D3d12XboxPresentPlaneParameters {
                token: 7,
                resource_count: 1,
                pp_resources: p1_res.as_ptr(),
                p_src_view_rects: std::ptr::null(),
                p_dest_placement_base: &dst1,
                color_space: 0, // SDR
                scale_filter: 1, // point
                flags: 0b11, // overlay + straight alpha
                ..Default::default()
            },
        ];
        let present_x: PresentXFn = vtable_fn(
            queue.as_raw(),
            ConsoleAbiEra::Newer.queue_slot(queue_slots::OLDER_PRESENT_X),
        );
        assert_eq!(present_x(queue.as_raw(), 2, planes.as_ptr(), std::ptr::null()), S_OK);

        let events = seen.lock();
        assert_eq!(events.len(), 1);
        let ev = &events[0];
        assert_eq!(ev.plane_count, 2);
        assert_eq!(ev.primary_resource, Some(id0));
        let p0 = ev.primary_plane.expect("primary_plane");
        assert_eq!(p0.resource, Some(id0));
        assert_eq!(p0.source_rect, Some([10, 20, 1910, 1060]));
        assert_eq!(p0.dest_rect, None);
        assert_eq!(p0.color_space, 12);
        assert_eq!(p0.scale_filter, 2);
        let p1 = ev.overlay_plane.expect("overlay_plane");
        assert_eq!(p1.resource, Some(id1));
        assert_eq!(p1.dest_rect, Some(dst1));
        assert_eq!(p1.color_space, 0);
        assert_eq!(p1.scale_filter, 1);
        assert_eq!(p1.flags, 0b11);
    }
}

//! Clean-room regression suite covering Track A P1 D3D12-X parity gaps (`D3D-12`, `D3D-13`,
//! `D3D-14`) and multi-frame `PresentX` splash-loop stability.

use std::ffi::c_void;

use vk_cmd_ir::Command;
use vk_d3d12x::*;

/// Builds a minimal valid SPIR-V compute header carrying `OpExecutionMode LocalSize(x, y, z)`.
fn make_spirv_compute_local_size(x: u32, y: u32, z: u32) -> Vec<u8> {
    let words: [u32; 11] = [
        0x0723_0203,       // SPIR-V magic
        0x0001_0500,       // Version 1.5
        0,                 // Generator
        10,                // Bound
        0,                 // Schema
        (6 << 16) | 16,    // OpExecutionMode (word_count = 6, opcode = 16)
        1,                 // EntryPoint ID
        17,                // ExecutionMode::LocalSize
        x,
        y,
        z,
    ];
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

/// Builds a synthetic 0x20-byte slot-67 `kind0` FSPX compute packet with `num_threads` at `+0x0C..+0x12`.
fn make_kind0_compute_packet(x: u16, y: u16, z: u16) -> Vec<u8> {
    let mut pkt = vec![0u8; 0x20];
    pkt[0x0C..0x0E].copy_from_slice(&x.to_le_bytes());
    pkt[0x0E..0x10].copy_from_slice(&y.to_le_bytes());
    pkt[0x10..0x12].copy_from_slice(&z.to_le_bytes());
    pkt
}

fn utf16_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// `D3D-12`: `DispatchX` with `DISPATCH_X_FLAG_THREAD_DIMENSIONS` (`0x20`) divides `(x, y, z)`
/// by the bound compute PSO's local workgroup size (`div_ceil`) across SPIR-V, slot-67 `kind0`,
/// derived PSOs, initial PSOs, `ClearState`/`Reset`, fallback `[1, 1, 1]`, and both console eras.
#[test]
fn d3d12_dispatch_x_thread_dimensions_div_ceil_and_fallbacks() {
    type CreateAllocFn =
        unsafe extern "win64" fn(*mut DeviceXObject, u32, *const Guid, *mut *mut c_void) -> HResult;
    type CreateListFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u32,
        u32,
        *mut c_void,
        *mut PsoXObject,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreateComputePsoFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12ComputePipelineStateDescHead,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type DeserComputePsoFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const XboxNativeComputePipelineStateDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreateDerivedPsoFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *mut PsoXObject,
        u32,
        *const u8,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type SetPsoFn = unsafe extern "win64" fn(*mut ListXObject, *mut PsoXObject);
    type ClearStateFn = unsafe extern "win64" fn(*mut ListXObject, *mut PsoXObject);
    type DispatchXFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u32, u32);
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
    type ResetFn =
        unsafe extern "win64" fn(*mut ListXObject, *mut AllocatorXObject, *mut PsoXObject) -> HResult;

    for era in [ConsoleAbiEra::Newer, ConsoleAbiEra::Older] {
        let dev = create_device_x(DeviceRuntimeConfig {
            abi_era: era,
            ..DeviceRuntimeConfig::default()
        });
        let d = dev.as_raw();

        let spirv_8_4_2 = make_spirv_compute_local_size(8, 4, 2);
        let kind0_16_8_1 = make_kind0_compute_packet(16, 8, 1);

        // SAFETY: Exercising `extern "win64"` D3D12-X device and command-list vtables.
        unsafe {
            let create_alloc: CreateAllocFn = vtable_fn(d, device_slots::CREATE_COMMAND_ALLOCATOR);
            let create_list: CreateListFn = vtable_fn(d, device_slots::CREATE_COMMAND_LIST);
            let create_cs: CreateComputePsoFn =
                vtable_fn(d, device_slots::CREATE_COMPUTE_PIPELINE_STATE);
            let deser_cs: DeserComputePsoFn =
                vtable_fn(d, device_slots::DESERIALIZE_COMPUTE_PIPELINE_STATE_X);
            let create_derived: CreateDerivedPsoFn =
                vtable_fn(d, device_slots::CREATE_DERIVED_PIPELINE_STATE);

            let mut raw_alloc = std::ptr::null_mut();
            assert_eq!(
                create_alloc(d, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut raw_alloc),
                S_OK
            );
            let alloc = ComPtr::from_raw_owned(raw_alloc.cast::<AllocatorXObject>()).unwrap();

            // 1. Compute PSO from SPIR-V with LocalSize(8, 4, 2).
            let cs_desc = D3d12ComputePipelineStateDescHead {
                p_root_signature: std::ptr::null_mut(),
                cs: D3d12ShaderBytecode {
                    p_shader_bytecode: spirv_8_4_2.as_ptr(),
                    byte_length: spirv_8_4_2.len(),
                },
            };
            let mut raw_pso_spirv = std::ptr::null_mut();
            assert_eq!(
                create_cs(d, &cs_desc, &IID_ID3D12_PIPELINE_STATE, &mut raw_pso_spirv),
                S_OK
            );
            let pso_spirv = ComPtr::from_raw_owned(raw_pso_spirv.cast::<PsoXObject>()).unwrap();
            assert_eq!(pso_spirv.inner.compute_workgroup_size, [8, 4, 2]);

            // 2. Compute PSO from slot-67 raw kind0 packet with workgroup (16, 8, 1).
            let kind0_desc = XboxNativeComputePipelineStateDesc {
                p_kind0: kind0_16_8_1.as_ptr(),
                kind0_size: kind0_16_8_1.len() as u64,
                ..Default::default()
            };
            let mut raw_pso_kind0 = std::ptr::null_mut();
            assert_eq!(
                deser_cs(d, &kind0_desc, &IID_ID3D12_PIPELINE_STATE, &mut raw_pso_kind0),
                S_OK
            );
            let pso_kind0 = ComPtr::from_raw_owned(raw_pso_kind0.cast::<PsoXObject>()).unwrap();
            assert_eq!(pso_kind0.inner.compute_workgroup_size, [16, 8, 1]);

            // 3. Derived compute PSO inherits [16, 8, 1].
            let mut derived_rec = vec![0u8; 0x14c];
            derived_rec[0..4].copy_from_slice(&2u32.to_le_bytes()); // Blend tag
            let mut raw_pso_derived = std::ptr::null_mut();
            assert_eq!(
                create_derived(
                    d,
                    pso_kind0.as_raw(),
                    1,
                    derived_rec.as_ptr(),
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut raw_pso_derived,
                ),
                S_OK
            );
            let pso_derived =
                ComPtr::from_raw_owned(raw_pso_derived.cast::<PsoXObject>()).unwrap();
            assert_eq!(pso_derived.inner.compute_workgroup_size, [16, 8, 1]);

            // 4. Unknown/empty compute PSO falls back to [1, 1, 1].
            let empty_cs = D3d12ComputePipelineStateDescHead {
                p_root_signature: std::ptr::null_mut(),
                cs: D3d12ShaderBytecode {
                    p_shader_bytecode: std::ptr::null(),
                    byte_length: 0,
                },
            };
            let mut raw_pso_unknown = std::ptr::null_mut();
            assert_eq!(
                create_cs(
                    d,
                    &empty_cs,
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut raw_pso_unknown
                ),
                S_OK
            );
            let pso_unknown =
                ComPtr::from_raw_owned(raw_pso_unknown.cast::<PsoXObject>()).unwrap();
            assert_eq!(pso_unknown.inner.compute_workgroup_size, [1, 1, 1]);

            // Create list with initial compute PSO `pso_spirv` (8, 4, 2).
            let mut raw_list = std::ptr::null_mut();
            assert_eq!(
                create_list(
                    d,
                    0,
                    0,
                    alloc.as_void_ptr(),
                    pso_spirv.as_raw(),
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                    &mut raw_list,
                ),
                S_OK
            );
            let list = ComPtr::from_raw_owned(raw_list.cast::<ListXObject>()).unwrap();

            let set_pso: SetPsoFn = vtable_fn(list.as_raw(), list_slots::SET_PIPELINE_STATE);
            let clear_state: ClearStateFn = vtable_fn(list.as_raw(), list_slots::CLEAR_STATE);
            let dispatch_x: DispatchXFn =
                vtable_fn(list.as_raw(), era.list_slot(list_slots::OLDER_DISPATCH_X));
            let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);
            let reset: ResetFn = vtable_fn(list.as_raw(), list_slots::RESET);

            // Initial PSO (8, 4, 2):
            dispatch_x(list.as_raw(), 16, 8, 4, 0); // passthrough -> (16, 8, 4)
            dispatch_x(
                list.as_raw(),
                16,
                8,
                4,
                DISPATCH_X_FLAG_THREAD_DIMENSIONS,
            ); // exact -> (2, 2, 2)
            dispatch_x(
                list.as_raw(),
                17,
                5,
                3,
                DISPATCH_X_FLAG_THREAD_DIMENSIONS,
            ); // div_ceil -> (3, 2, 2)
            dispatch_x(
                list.as_raw(),
                0,
                9,
                1,
                DISPATCH_X_FLAG_THREAD_DIMENSIONS,
            ); // zero lane -> (0, 3, 1)

            // Switch to derived kind0 PSO (16, 8, 1):
            set_pso(list.as_raw(), pso_derived.as_raw());
            dispatch_x(
                list.as_raw(),
                33,
                16,
                3,
                DISPATCH_X_FLAG_THREAD_DIMENSIONS,
            ); // div_ceil -> (3, 2, 3)

            // Switch to unknown PSO ([1, 1, 1]):
            set_pso(list.as_raw(), pso_unknown.as_raw());
            dispatch_x(
                list.as_raw(),
                19,
                7,
                2,
                DISPATCH_X_FLAG_THREAD_DIMENSIONS,
            ); // fallback -> (19, 7, 2)

            // ClearState(pso_spirv) rebinds (8, 4, 2); ClearState(null) resets to (1, 1, 1):
            clear_state(list.as_raw(), pso_spirv.as_raw());
            dispatch_x(
                list.as_raw(),
                9,
                5,
                3,
                DISPATCH_X_FLAG_THREAD_DIMENSIONS,
            ); // -> (2, 2, 2)
            clear_state(list.as_raw(), std::ptr::null_mut());
            dispatch_x(
                list.as_raw(),
                9,
                5,
                3,
                DISPATCH_X_FLAG_THREAD_DIMENSIONS,
            ); // -> (9, 5, 3)

            assert_eq!(close(list.as_raw()), S_OK);
            let snap = list.inner.closed_snapshot().expect("closed snapshot");
            let dispatches: Vec<(u32, u32, u32)> = snap
                .commands()
                .iter()
                .filter_map(|cmd| match *cmd {
                    Command::Dispatch { x, y, z } => Some((x, y, z)),
                    _ => None,
                })
                .collect();
            assert_eq!(
                dispatches,
                vec![
                    (16, 8, 4),
                    (2, 2, 2),
                    (3, 2, 2),
                    (0, 3, 1),
                    (3, 2, 3),
                    (19, 7, 2),
                    (2, 2, 2),
                    (9, 5, 3),
                ]
            );

            // Reset(alloc, pso_kind0) binds [16, 8, 1]; Reset(alloc, null) resets to [1, 1, 1].
            assert_eq!(reset(list.as_raw(), alloc.as_raw(), pso_kind0.as_raw()), S_OK);
            dispatch_x(
                list.as_raw(),
                32,
                9,
                2,
                DISPATCH_X_FLAG_THREAD_DIMENSIONS,
            ); // -> (2, 2, 2)
            assert_eq!(close(list.as_raw()), S_OK);
            let snap2 = list.inner.closed_snapshot().expect("second snapshot");
            assert!(snap2.commands().iter().any(|c| matches!(
                c,
                Command::Dispatch { x: 2, y: 2, z: 2 }
            )));

            assert_eq!(
                reset(list.as_raw(), alloc.as_raw(), std::ptr::null_mut()),
                S_OK
            );
            dispatch_x(
                list.as_raw(),
                32,
                9,
                2,
                DISPATCH_X_FLAG_THREAD_DIMENSIONS,
            ); // -> (32, 9, 2)
            assert_eq!(close(list.as_raw()), S_OK);
            let snap3 = list.inner.closed_snapshot().expect("third snapshot");
            assert!(snap3.commands().iter().any(|c| matches!(
                c,
                Command::Dispatch { x: 32, y: 9, z: 2 }
            )));
        }
    }
}

/// `D3D-13`: `DeviceX` slot 101 (`CreateStateObject` + `ID3D12StateObjectProperties` tear-off),
/// `DeviceX` slot 132 (single-arg query), and `PsoX` slot 11 (4-byte zero `ID3DBlob`).
#[test]
fn d3d13_state_object_device_query_and_pso_compute_scratch_blob() {
    type CreateStateObjFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12StateObjectDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type DevQueryXFn = unsafe extern "win64" fn(*mut DeviceXObject, u32) -> HResult;
    type CreateComputePsoFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12ComputePipelineStateDescHead,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type QiStateObjFn = unsafe extern "win64" fn(
        *mut StateObjectXObject,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type GetDeviceStateObjFn = unsafe extern "win64" fn(
        *mut StateObjectXObject,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type QiPropsFn = unsafe extern "win64" fn(
        *mut StateObjectPropertiesXObject,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type GetShaderIdFn =
        unsafe extern "win64" fn(*mut StateObjectPropertiesXObject, *const u16) -> *const c_void;
    type GetShaderStackFn =
        unsafe extern "win64" fn(*mut StateObjectPropertiesXObject, *const u16) -> u64;
    type SetPipeStackFn = unsafe extern "win64" fn(*mut StateObjectPropertiesXObject, u64);
    type GetPipeStackFn = unsafe extern "win64" fn(*mut StateObjectPropertiesXObject) -> u64;
    type PsoScratchFn =
        unsafe extern "win64" fn(*mut PsoXObject, u64, u64, *mut *mut c_void) -> HResult;
    type PsoUnimplFn = unsafe extern "win64" fn(*mut PsoXObject) -> HResult;
    type BlobPtrFn = unsafe extern "win64" fn(*mut D3dBlobXObject) -> *const c_void;
    type BlobSizeFn = unsafe extern "win64" fn(*mut D3dBlobXObject) -> usize;
    type QiBlobFn =
        unsafe extern "win64" fn(*mut D3dBlobXObject, *const Guid, *mut *mut c_void) -> HResult;

    let dev = create_device_x(DeviceRuntimeConfig::default());
    let d = dev.as_raw();

    // SAFETY: Exercising `extern "win64"` COM vtables for DeviceX, StateObjectX, Properties, PsoX, D3dBlobX.
    unsafe {
        // --- DeviceX slot 132 ---
        let dev_query: DevQueryXFn = vtable_fn(d, device_slots::DEVICE_QUERY_X);
        assert_eq!(dev_query(d, 3), S_OK);
        assert_eq!(dev_query(std::ptr::null_mut(), 3), E_INVALIDARG);

        // --- DeviceX slot 101 (CreateStateObject) ---
        let create_so: CreateStateObjFn = vtable_fn(d, device_slots::CREATE_STATE_OBJECT);
        let dummy_sub_payload = 0x1234u32;
        let subobjects = [
            D3d12StateSubobject {
                subobject_type: 0,
                _pad: 0,
                p_desc: (&dummy_sub_payload as *const u32).cast(),
            },
            D3d12StateSubobject {
                subobject_type: 5,
                _pad: 0,
                p_desc: (&dummy_sub_payload as *const u32).cast(),
            },
        ];
        let valid_desc = D3d12StateObjectDesc {
            state_object_type: 3, // D3D12_STATE_OBJECT_TYPE_RAYTRACING_PIPELINE
            num_subobjects: subobjects.len() as u32,
            p_subobjects: subobjects.as_ptr(),
        };

        // Error validation checks:
        let mut raw_out = 0xDEADusize as *mut c_void;
        assert_eq!(
            create_so(d, std::ptr::null(), &IID_ID3D12_STATE_OBJECT, &mut raw_out),
            E_INVALIDARG
        );
        assert!(raw_out.is_null());

        // Invalid state_object_type (1 and 99) rejected; valid types 0, 3, 4 accepted:
        for bad_ty in [1u32, 99u32] {
            let bad_type = D3d12StateObjectDesc {
                state_object_type: bad_ty,
                num_subobjects: 0,
                p_subobjects: std::ptr::null(),
            };
            raw_out = 0xDEADusize as *mut c_void;
            assert_eq!(
                create_so(d, &bad_type, &IID_ID3D12_STATE_OBJECT, &mut raw_out),
                E_INVALIDARG
            );
            assert!(raw_out.is_null());
        }
        for ok_ty in [0u32, 4u32] {
            let ok_desc = D3d12StateObjectDesc {
                state_object_type: ok_ty,
                num_subobjects: 0,
                p_subobjects: std::ptr::null(),
            };
            let mut raw_ok = std::ptr::null_mut();
            assert_eq!(
                create_so(d, &ok_desc, &IID_ID3D12_STATE_OBJECT, &mut raw_ok),
                S_OK
            );
            let obj = ComPtr::from_raw_owned(raw_ok.cast::<StateObjectXObject>()).unwrap();
            assert_eq!(obj.inner.shared.state_object_type, ok_ty);
        }

        let bad_sub_ptr = D3d12StateObjectDesc {
            state_object_type: 3,
            num_subobjects: 2,
            p_subobjects: std::ptr::null(),
        };
        assert_eq!(
            create_so(d, &bad_sub_ptr, &IID_ID3D12_STATE_OBJECT, &mut raw_out),
            E_INVALIDARG
        );

        // Unknown IID -> E_NOINTERFACE + zeroed out ptr.
        raw_out = 0xBEEFusize as *mut c_void;
        assert_eq!(
            create_so(d, &valid_desc, &IID_ID3D_BLOB, &mut raw_out),
            E_NOINTERFACE
        );
        assert!(raw_out.is_null());

        // Null ppv_out probe -> S_FALSE.
        assert_eq!(
            create_so(d, &valid_desc, &IID_ID3D12_STATE_OBJECT, std::ptr::null_mut()),
            S_FALSE
        );

        // Valid creation:
        let mut raw_so = std::ptr::null_mut();
        assert_eq!(
            create_so(d, &valid_desc, &IID_ID3D12_STATE_OBJECT, &mut raw_so),
            S_OK
        );
        let so = ComPtr::from_raw_owned(raw_so.cast::<StateObjectXObject>()).unwrap();
        assert_eq!(so.inner.shared.state_object_type, 3);
        assert_eq!(so.inner.shared.num_subobjects, 2);

        // GetDevice preserves parent DeviceX COM identity:
        let get_dev: GetDeviceStateObjFn = vtable_fn(so.as_raw(), state_object_slots::GET_DEVICE);
        let mut raw_parent_dev = std::ptr::null_mut();
        assert_eq!(
            get_dev(so.as_raw(), &IID_ID3D12_DEVICE, &mut raw_parent_dev),
            S_OK
        );
        assert_eq!(raw_parent_dev, d.cast());
        let _parent_guard =
            ComPtr::from_raw_owned(raw_parent_dev.cast::<DeviceXObject>()).unwrap();

        // QueryInterface -> ID3D12StateObjectProperties tear-off:
        let qi_so: QiStateObjFn = vtable_fn(so.as_raw(), 0);
        let mut raw_props = std::ptr::null_mut();
        assert_eq!(
            qi_so(
                so.as_raw(),
                &IID_ID3D12_STATE_OBJECT_PROPERTIES,
                &mut raw_props
            ),
            S_OK
        );
        let props =
            ComPtr::from_raw_owned(raw_props.cast::<StateObjectPropertiesXObject>()).unwrap();

        // Assert exact ID3D12StateObjectPropertiesVtbl slot indices (Get = 5, Set = 6).
        assert_eq!(state_object_props_slots::GET_PIPELINE_STACK_SIZE, 5);
        assert_eq!(state_object_props_slots::SET_PIPELINE_STACK_SIZE, 6);
        let get_id: GetShaderIdFn = vtable_fn(props.as_raw(), 3);
        let get_stack: GetShaderStackFn = vtable_fn(props.as_raw(), 4);
        let get_pipe_stack: GetPipeStackFn = vtable_fn(props.as_raw(), 5);
        let set_pipe_stack: SetPipeStackFn = vtable_fn(props.as_raw(), 6);

        let raygen = utf16_nul("RayGen");
        let miss = utf16_nul("Miss");
        let empty = [0u16];
        assert!(get_id(props.as_raw(), std::ptr::null()).is_null());
        assert!(get_id(props.as_raw(), empty.as_ptr()).is_null());

        let id_rg_1 = get_id(props.as_raw(), raygen.as_ptr());
        let id_rg_2 = get_id(props.as_raw(), raygen.as_ptr());
        let id_miss = get_id(props.as_raw(), miss.as_ptr());
        assert!(!id_rg_1.is_null());
        assert_eq!(id_rg_1, id_rg_2);
        assert!(!id_miss.is_null());
        assert_ne!(id_rg_1, id_miss);
        let rg_snapshot: [u8; 32] = std::slice::from_raw_parts(id_rg_1.cast::<u8>(), 32)
            .try_into()
            .unwrap();
        let miss_bytes = std::slice::from_raw_parts(id_miss.cast::<u8>(), 32);
        assert_ne!(&rg_snapshot[..], miss_bytes);

        // Force FxHashMap growth/rehash and verify `id_rg_1` pointer & bytes stay valid (Arc backing).
        for idx in 0..64u32 {
            let name = utf16_nul(&format!("ExportShader_{idx}"));
            assert!(!get_id(props.as_raw(), name.as_ptr()).is_null());
        }
        assert_eq!(get_id(props.as_raw(), raygen.as_ptr()), id_rg_1);
        assert_eq!(
            std::slice::from_raw_parts(id_rg_1.cast::<u8>(), 32),
            &rg_snapshot[..]
        );

        assert!(get_stack(props.as_raw(), raygen.as_ptr()) > 0);
        assert_eq!(get_stack(props.as_raw(), std::ptr::null()), 0);

        assert_eq!(get_pipe_stack(props.as_raw()), 4096);
        set_pipe_stack(props.as_raw(), 16384);
        assert_eq!(get_pipe_stack(props.as_raw()), 16384);

        // Round-trip QI: Properties -> StateObject -> Properties retains shared state.
        let qi_props: QiPropsFn = vtable_fn(props.as_raw(), 0);
        let mut raw_so_rt = std::ptr::null_mut();
        assert_eq!(
            qi_props(props.as_raw(), &IID_ID3D12_STATE_OBJECT, &mut raw_so_rt),
            S_OK
        );
        let so_rt = ComPtr::from_raw_owned(raw_so_rt.cast::<StateObjectXObject>()).unwrap();
        let mut raw_props2 = std::ptr::null_mut();
        assert_eq!(
            qi_so(
                so_rt.as_raw(),
                &IID_ID3D12_STATE_OBJECT_PROPERTIES,
                &mut raw_props2
            ),
            S_OK
        );
        let props2 =
            ComPtr::from_raw_owned(raw_props2.cast::<StateObjectPropertiesXObject>()).unwrap();
        assert_eq!(get_pipe_stack(props2.as_raw()), 16384);
        assert_eq!(get_id(props2.as_raw(), raygen.as_ptr()), id_rg_1);

        // --- PsoX slot 11 (compute scratch-size 4-byte zero ID3DBlob) ---
        let create_cs: CreateComputePsoFn =
            vtable_fn(d, device_slots::CREATE_COMPUTE_PIPELINE_STATE);
        let cs_desc = D3d12ComputePipelineStateDescHead {
            p_root_signature: std::ptr::null_mut(),
            cs: D3d12ShaderBytecode {
                p_shader_bytecode: std::ptr::null(),
                byte_length: 0,
            },
        };
        let mut raw_pso = std::ptr::null_mut();
        assert_eq!(
            create_cs(d, &cs_desc, &IID_ID3D12_PIPELINE_STATE, &mut raw_pso),
            S_OK
        );
        let pso = ComPtr::from_raw_owned(raw_pso.cast::<PsoXObject>()).unwrap();

        // Slots 9 and 10 remain unimplemented (E_NOTIMPL).
        let slot9: PsoUnimplFn = vtable_fn(pso.as_raw(), 9);
        let slot10: PsoUnimplFn = vtable_fn(pso.as_raw(), 10);
        assert_eq!(slot9(pso.as_raw()), E_NOTIMPL);
        assert_eq!(slot10(pso.as_raw()), E_NOTIMPL);

        let scratch_fn: PsoScratchFn =
            vtable_fn(pso.as_raw(), pso_slots::GET_COMPUTE_SCRATCH_BLOB_X);
        assert_eq!(
            scratch_fn(pso.as_raw(), 0, 0, std::ptr::null_mut()),
            E_POINTER
        );
        let mut raw_blob = 0xCAFEusize as *mut c_void;
        assert_eq!(
            scratch_fn(std::ptr::null_mut(), 0, 0, &mut raw_blob),
            E_INVALIDARG
        );
        assert!(raw_blob.is_null());
        assert_eq!(scratch_fn(pso.as_raw(), 0, 0, &mut raw_blob), S_OK);
        let blob = ComPtr::from_raw_owned(raw_blob.cast::<D3dBlobXObject>()).unwrap();

        let blob_ptr: BlobPtrFn = vtable_fn(blob.as_raw(), blob_slots::GET_BUFFER_POINTER);
        let blob_size: BlobSizeFn = vtable_fn(blob.as_raw(), blob_slots::GET_BUFFER_SIZE);
        let blob_qi: QiBlobFn = vtable_fn(blob.as_raw(), 0);
        assert_eq!(blob_size(blob.as_raw()), 4);
        let p = blob_ptr(blob.as_raw());
        assert!(!p.is_null());
        assert_eq!(std::slice::from_raw_parts(p.cast::<u8>(), 4), &[0, 0, 0, 0]);

        let mut raw_blob_qi = std::ptr::null_mut();
        assert_eq!(
            blob_qi(blob.as_raw(), &IID_ID3D_BLOB, &mut raw_blob_qi),
            S_OK
        );
        assert_eq!(raw_blob_qi, blob.as_void_ptr());
        let _blob_ref = ComPtr::from_raw_owned(raw_blob_qi.cast::<D3dBlobXObject>()).unwrap();
    }
}

/// `D3D-14`: `ResourceX::WriteToSubresource` / `ReadFromSubresource` real CPU <-> subresource
/// pixel copy & swizzle across buffers, linear textures, tiled `Sw4KbS`/`Sw64KbS` textures,
/// 2D arrays, 3D volumes, BC7 block-compressed textures, XOR fallback, and error validation.
#[test]
fn d3d14_subresource_write_read_linear_tiled_3d_bc7_and_validation() {
    type CreateCommittedFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type WriteSubFn = unsafe extern "win64" fn(
        *mut ResourceXObject,
        u32,
        *const c_void,
        *const c_void,
        u32,
        u32,
    ) -> HResult;
    type ReadSubFn = unsafe extern "win64" fn(
        *mut ResourceXObject,
        *mut c_void,
        u32,
        u32,
        u32,
        *const c_void,
    ) -> HResult;
    type MapFn = unsafe extern "win64" fn(
        *mut ResourceXObject,
        u32,
        *const D3d12Range,
        *mut *mut c_void,
    ) -> HResult;

    let dev = create_device_x(DeviceRuntimeConfig::default());
    let d = dev.as_raw();

    let custom_wb_heap = D3d12HeapProperties {
        heap_type: 4,         // CUSTOM
        cpu_page_property: 3, // WRITE_BACK
        memory_pool_preference: 1,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let default_heap = D3d12HeapProperties {
        heap_type: 1, // DEFAULT (synthetic unmapped VA without xmem hooks)
        ..Default::default()
    };

    // SAFETY: Exercising `extern "win64"` `CreateCommittedResource`, `WriteToSubresource`,
    // `ReadFromSubresource`, and `Map` with validated host buffers.
    unsafe {
        let create_committed: CreateCommittedFn =
            vtable_fn(d, device_slots::CREATE_COMMITTED_RESOURCE);

        // 1. Buffer (dimension == 1): full + sub-box round-trip + invalid subresource check.
        let buf_desc = D3d12ResourceDesc {
            dimension: 1,
            alignment: 65536,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 1,
            flags: 0,
        };
        let mut raw_buf = std::ptr::null_mut();
        assert_eq!(
            create_committed(
                d,
                &custom_wb_heap,
                0,
                &buf_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_buf,
            ),
            S_OK
        );
        let buf = ComPtr::from_raw_owned(raw_buf.cast::<ResourceXObject>()).unwrap();
        let write_sub: WriteSubFn = vtable_fn(buf.as_raw(), resource_slots::WRITE_TO_SUBRESOURCE);
        let read_sub: ReadSubFn = vtable_fn(buf.as_raw(), resource_slots::READ_FROM_SUBRESOURCE);

        let src_buf: Vec<u8> = (0u8..=255).collect();
        assert_eq!(
            write_sub(
                buf.as_raw(),
                0,
                std::ptr::null(),
                src_buf.as_ptr().cast(),
                0,
                0
            ),
            S_OK
        );
        let patch_box = D3d12Box {
            left: 32,
            top: 0,
            front: 0,
            right: 48,
            bottom: 1,
            back: 1,
        };
        let patch = [0xAAu8; 16];
        assert_eq!(
            write_sub(
                buf.as_raw(),
                0,
                (&patch_box as *const D3d12Box).cast(),
                patch.as_ptr().cast(),
                0,
                0,
            ),
            S_OK
        );
        let mut dst_buf = vec![0u8; 256];
        assert_eq!(
            read_sub(
                buf.as_raw(),
                dst_buf.as_mut_ptr().cast(),
                0,
                0,
                0,
                std::ptr::null()
            ),
            S_OK
        );
        assert_eq!(&dst_buf[0..32], &src_buf[0..32]);
        assert_eq!(&dst_buf[32..48], &patch);
        assert_eq!(&dst_buf[48..256], &src_buf[48..256]);
        // Non-zero buffer subresource rejected:
        assert_eq!(
            write_sub(
                buf.as_raw(),
                1,
                std::ptr::null(),
                src_buf.as_ptr().cast(),
                0,
                0
            ),
            E_INVALIDARG
        );

        // 2. Linear 2D texture (layout = 1, RGBA8 16x12): custom row pitch + sub-box update.
        let lin_desc = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 16,
            height: 12,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // R8G8B8A8_UNORM
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 1, // Linear
            flags: 0,
        };
        let mut raw_lin = std::ptr::null_mut();
        assert_eq!(
            create_committed(
                d,
                &custom_wb_heap,
                0,
                &lin_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_lin,
            ),
            S_OK
        );
        let lin_tex = ComPtr::from_raw_owned(raw_lin.cast::<ResourceXObject>()).unwrap();
        let src_pitch = 96usize; // > 16 * 4 = 64 B
        let mut src_img = vec![0x55u8; src_pitch * 12];
        for y in 0..12usize {
            for x in 0..16usize {
                let off = y * src_pitch + x * 4;
                src_img[off] = x as u8;
                src_img[off + 1] = y as u8;
                src_img[off + 2] = (x ^ y) as u8;
                src_img[off + 3] = 0xFF;
            }
        }
        assert_eq!(
            write_sub(
                lin_tex.as_raw(),
                0,
                std::ptr::null(),
                src_img.as_ptr().cast(),
                src_pitch as u32,
                0,
            ),
            S_OK
        );
        // Sub-box overwrite (4..12, 2..10):
        let sub_box = D3d12Box {
            left: 4,
            top: 2,
            front: 0,
            right: 12,
            bottom: 10,
            back: 1,
        };
        let sub_src = vec![0xCCu8; 8 * 4 * 8];
        assert_eq!(
            write_sub(
                lin_tex.as_raw(),
                0,
                (&sub_box as *const D3d12Box).cast(),
                sub_src.as_ptr().cast(),
                32,
                0,
            ),
            S_OK
        );
        let dst_pitch = 128usize;
        let mut dst_img = vec![0u8; dst_pitch * 12];
        assert_eq!(
            read_sub(
                lin_tex.as_raw(),
                dst_img.as_mut_ptr().cast(),
                dst_pitch as u32,
                0,
                0,
                std::ptr::null(),
            ),
            S_OK
        );
        for y in 0..12usize {
            for x in 0..16usize {
                let px = &dst_img[y * dst_pitch + x * 4..y * dst_pitch + x * 4 + 4];
                if (4..12).contains(&x) && (2..10).contains(&y) {
                    assert_eq!(px, &[0xCC, 0xCC, 0xCC, 0xCC]);
                } else {
                    assert_eq!(px, &[x as u8, y as u8, (x ^ y) as u8, 0xFF]);
                }
            }
        }

        // 3. Tiled/swizzled 2D texture (layout = 0 -> Sw4KbS AND 0x109 -> Sw64KbS, 32x32, 3 mips).
        for layout_code in [0u32, 0x109u32] {
            let tiled_desc = D3d12ResourceDesc {
                dimension: 3,
                alignment: 0,
                width: 32,
                height: 32,
                depth_or_array_size: 1,
                mip_levels: 3,
                format: 28,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                layout: layout_code,
                flags: 0,
            };
            let mut raw_tiled = std::ptr::null_mut();
            assert_eq!(
                create_committed(
                    d,
                    &custom_wb_heap,
                    0,
                    &tiled_desc,
                    0,
                    std::ptr::null(),
                    &IID_ID3D12_RESOURCE,
                    &mut raw_tiled,
                ),
                S_OK
            );
            let tiled = ComPtr::from_raw_owned(raw_tiled.cast::<ResourceXObject>()).unwrap();

            let mut mip0_in = vec![0u8; 32 * 32 * 4];
            for (i, chunk) in mip0_in.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let x = (i % 32) as u8;
                let y = (i / 32) as u8;
                chunk.copy_from_slice(&[x, y, x.wrapping_mul(3).wrapping_add(y), 0xA5]);
            }
            let mip1_in: Vec<u8> = (0..(16 * 16 * 4)).map(|i| ((i * 7 + 13) & 0xFF) as u8).collect();
            let mip2_in: Vec<u8> = (0..(8 * 8 * 4)).map(|i| ((i * 11 + 5) & 0xFF) as u8).collect();

            assert_eq!(
                write_sub(
                    tiled.as_raw(),
                    0,
                    std::ptr::null(),
                    mip0_in.as_ptr().cast(),
                    32 * 4,
                    0,
                ),
                S_OK
            );
            assert_eq!(
                write_sub(
                    tiled.as_raw(),
                    1,
                    std::ptr::null(),
                    mip1_in.as_ptr().cast(),
                    16 * 4,
                    0,
                ),
                S_OK
            );
            assert_eq!(
                write_sub(
                    tiled.as_raw(),
                    2,
                    std::ptr::null(),
                    mip2_in.as_ptr().cast(),
                    8 * 4,
                    0,
                ),
                S_OK
            );

            // Verify backing memory is genuinely swizzled (not flat linear at offset 0).
            let map_fn: MapFn = vtable_fn(tiled.as_raw(), resource_slots::MAP);
            let mut mapped_ptr = std::ptr::null_mut();
            assert_eq!(map_fn(tiled.as_raw(), 0, std::ptr::null(), &mut mapped_ptr), S_OK);
            let backing_head = std::slice::from_raw_parts(mapped_ptr.cast::<u8>(), mip0_in.len());
            assert_ne!(
                backing_head,
                mip0_in.as_slice(),
                "tiled layout {layout_code:#x} must swizzle backing bytes"
            );

            // Full round-trip read of all 3 mips:
            let mut mip0_out = vec![0u8; mip0_in.len()];
            let mut mip1_out = vec![0u8; mip1_in.len()];
            let mut mip2_out = vec![0u8; mip2_in.len()];
            assert_eq!(
                read_sub(
                    tiled.as_raw(),
                    mip0_out.as_mut_ptr().cast(),
                    32 * 4,
                    0,
                    0,
                    std::ptr::null(),
                ),
                S_OK
            );
            assert_eq!(
                read_sub(
                    tiled.as_raw(),
                    mip1_out.as_mut_ptr().cast(),
                    16 * 4,
                    0,
                    1,
                    std::ptr::null(),
                ),
                S_OK
            );
            assert_eq!(
                read_sub(
                    tiled.as_raw(),
                    mip2_out.as_mut_ptr().cast(),
                    8 * 4,
                    0,
                    2,
                    std::ptr::null(),
                ),
                S_OK
            );
            assert_eq!(mip0_out, mip0_in);
            assert_eq!(mip1_out, mip1_in);
            assert_eq!(mip2_out, mip2_in);

            // Sub-box read from tiled mip 0:
            let tiled_box = D3d12Box {
                left: 5,
                top: 7,
                front: 0,
                right: 19,
                bottom: 23,
                back: 1,
            };
            let mut sub_out = vec![0u8; 14 * 16 * 4];
            assert_eq!(
                read_sub(
                    tiled.as_raw(),
                    sub_out.as_mut_ptr().cast(),
                    14 * 4,
                    0,
                    0,
                    (&tiled_box as *const D3d12Box).cast(),
                ),
                S_OK
            );
            for dy in 0..16usize {
                for dx in 0..14usize {
                    let expected = &mip0_in[((7 + dy) * 32 + (5 + dx)) * 4..][..4];
                    let actual = &sub_out[(dy * 14 + dx) * 4..][..4];
                    assert_eq!(actual, expected);
                }
            }
        }

        // 4. 3D volume texture (thick Sw4KbS 0x105) with explicit row & depth pitch.
        let vol_desc = D3d12ResourceDesc {
            dimension: 4,
            alignment: 0,
            width: 8,
            height: 8,
            depth_or_array_size: 4,
            mip_levels: 2,
            format: 28,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0x105, // Sw4KbS (thick 3D)
            flags: 0,
        };
        let mut raw_vol = std::ptr::null_mut();
        assert_eq!(
            create_committed(
                d,
                &custom_wb_heap,
                0,
                &vol_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_vol,
            ),
            S_OK
        );
        let vol = ComPtr::from_raw_owned(raw_vol.cast::<ResourceXObject>()).unwrap();
        let v_row_pitch = 48usize; // > 8*4=32
        let v_depth_pitch = v_row_pitch * 10; // > 48*8=384
        let mut vol_in = vec![0u8; v_depth_pitch * 4];
        for z in 0..4usize {
            for y in 0..8usize {
                for x in 0..8usize {
                    let off = z * v_depth_pitch + y * v_row_pitch + x * 4;
                    vol_in[off..off + 4].copy_from_slice(&[x as u8, y as u8, z as u8, 0x77]);
                }
            }
        }
        assert_eq!(
            write_sub(
                vol.as_raw(),
                0,
                std::ptr::null(),
                vol_in.as_ptr().cast(),
                v_row_pitch as u32,
                v_depth_pitch as u32,
            ),
            S_OK
        );
        let mut vol_out = vec![0u8; 8 * 8 * 4 * 4];
        assert_eq!(
            read_sub(
                vol.as_raw(),
                vol_out.as_mut_ptr().cast(),
                32,
                32 * 8,
                0,
                std::ptr::null(),
            ),
            S_OK
        );
        for z in 0..4usize {
            for y in 0..8usize {
                for x in 0..8usize {
                    let actual = &vol_out[((z * 8 + y) * 8 + x) * 4..][..4];
                    assert_eq!(actual, &[x as u8, y as u8, z as u8, 0x77]);
                }
            }
        }

        // 5. BC7 block-compressed texture (16x16, 4 mips including 2x2 sub-block mip 3).
        let bc7_desc = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 2, // 2 array slices
            mip_levels: 4,
            format: 98, // DXGI_FORMAT_BC7_UNORM (16 B per 4x4 block)
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0, // Sw4KbS
            flags: 0,
        };
        let mut raw_bc7 = std::ptr::null_mut();
        assert_eq!(
            create_committed(
                d,
                &custom_wb_heap,
                0,
                &bc7_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_bc7,
            ),
            S_OK
        );
        let bc7 = ComPtr::from_raw_owned(raw_bc7.cast::<ResourceXObject>()).unwrap();
        // Subresource for (mip=0, array_slice=1) = 0 + 1 * 4 = 4; (mip=3, array_slice=1) = 7.
        let bc7_mip0_in: Vec<u8> = (0..(4 * 4 * 16)).map(|i| ((i * 5 + 3) & 0xFF) as u8).collect();
        let bc7_mip3_in = [0x99u8; 16]; // 2x2 -> 1 block (16 B)
        assert_eq!(
            write_sub(
                bc7.as_raw(),
                4,
                std::ptr::null(),
                bc7_mip0_in.as_ptr().cast(),
                4 * 16,
                0,
            ),
            S_OK
        );
        assert_eq!(
            write_sub(
                bc7.as_raw(),
                7,
                std::ptr::null(),
                bc7_mip3_in.as_ptr().cast(),
                16,
                0,
            ),
            S_OK
        );
        let mut bc7_mip0_out = vec![0u8; bc7_mip0_in.len()];
        let mut bc7_mip3_out = [0u8; 16];
        assert_eq!(
            read_sub(
                bc7.as_raw(),
                bc7_mip0_out.as_mut_ptr().cast(),
                4 * 16,
                0,
                4,
                std::ptr::null(),
            ),
            S_OK
        );
        assert_eq!(
            read_sub(
                bc7.as_raw(),
                bc7_mip3_out.as_mut_ptr().cast(),
                16,
                0,
                7,
                std::ptr::null(),
            ),
            S_OK
        );
        assert_eq!(bc7_mip0_out, bc7_mip0_in);
        assert_eq!(bc7_mip3_out, bc7_mip3_in);

        // Unaligned BC7 sub-box rejected with E_INVALIDARG:
        let bad_bc7_box = D3d12Box {
            left: 2,
            top: 0,
            front: 0,
            right: 10,
            bottom: 4,
            back: 1,
        };
        assert_eq!(
            write_sub(
                bc7.as_raw(),
                4,
                (&bad_bc7_box as *const D3d12Box).cast(),
                bc7_mip0_in.as_ptr().cast(),
                32,
                0,
            ),
            E_INVALIDARG
        );

        // 6. Non-addressable XOR mode fallback (flags = 1 -> Sw64KbRX) still round-trips cleanly.
        let xor_desc = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 1, // ALLOW_RENDER_TARGET -> Sw64KbRX (XOR fallback)
        };
        let mut raw_xor = std::ptr::null_mut();
        assert_eq!(
            create_committed(
                d,
                &custom_wb_heap,
                0,
                &xor_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_xor,
            ),
            S_OK
        );
        let xor_tex = ComPtr::from_raw_owned(raw_xor.cast::<ResourceXObject>()).unwrap();
        let xor_in: Vec<u8> = (0..(16 * 16 * 4)).map(|i| (i & 0xFF) as u8).collect();
        let mut xor_out = vec![0u8; xor_in.len()];
        assert_eq!(
            write_sub(
                xor_tex.as_raw(),
                0,
                std::ptr::null(),
                xor_in.as_ptr().cast(),
                16 * 4,
                0,
            ),
            S_OK
        );
        assert_eq!(
            read_sub(
                xor_tex.as_raw(),
                xor_out.as_mut_ptr().cast(),
                16 * 4,
                0,
                0,
                std::ptr::null(),
            ),
            S_OK
        );
        assert_eq!(xor_out, xor_in);

        // 7. Error & edge cases: empty box no-op, OOB box, inverted box, small pitch, OOB subresource,
        //    null data, and unmapped synthetic-VA DEFAULT texture returning E_FAIL.
        let empty_box = D3d12Box {
            left: 4,
            top: 4,
            front: 0,
            right: 4,
            bottom: 8,
            back: 1,
        };
        assert_eq!(
            write_sub(
                xor_tex.as_raw(),
                0,
                (&empty_box as *const D3d12Box).cast(),
                xor_in.as_ptr().cast(),
                16 * 4,
                0,
            ),
            S_OK
        );
        let oob_box = D3d12Box {
            left: 0,
            top: 0,
            front: 0,
            right: 17,
            bottom: 16,
            back: 1,
        };
        assert_eq!(
            write_sub(
                xor_tex.as_raw(),
                0,
                (&oob_box as *const D3d12Box).cast(),
                xor_in.as_ptr().cast(),
                16 * 4,
                0,
            ),
            E_INVALIDARG
        );
        let inv_box = D3d12Box {
            left: 8,
            top: 0,
            front: 0,
            right: 4,
            bottom: 4,
            back: 1,
        };
        assert_eq!(
            read_sub(
                xor_tex.as_raw(),
                xor_out.as_mut_ptr().cast(),
                16 * 4,
                0,
                0,
                (&inv_box as *const D3d12Box).cast(),
            ),
            E_INVALIDARG
        );
        // Too-small non-zero row pitch rejected:
        assert_eq!(
            write_sub(
                xor_tex.as_raw(),
                0,
                std::ptr::null(),
                xor_in.as_ptr().cast(),
                16, // < 16*4=64
                0,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            write_sub(
                xor_tex.as_raw(),
                99,
                std::ptr::null(),
                xor_in.as_ptr().cast(),
                64,
                0,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            write_sub(xor_tex.as_raw(), 0, std::ptr::null(), std::ptr::null(), 64, 0),
            E_INVALIDARG
        );

        // Unmapped synthetic-VA DEFAULT committed texture -> E_FAIL.
        let mut raw_unmapped = std::ptr::null_mut();
        assert_eq!(
            create_committed(
                d,
                &default_heap,
                0,
                &lin_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_unmapped,
            ),
            S_OK
        );
        let unmapped = ComPtr::from_raw_owned(raw_unmapped.cast::<ResourceXObject>()).unwrap();
        assert_eq!(
            write_sub(
                unmapped.as_raw(),
                0,
                std::ptr::null(),
                src_img.as_ptr().cast(),
                src_pitch as u32,
                0,
            ),
            E_FAIL
        );
        assert_eq!(
            read_sub(
                unmapped.as_raw(),
                dst_img.as_mut_ptr().cast(),
                dst_pitch as u32,
                0,
                0,
                std::ptr::null(),
            ),
            E_FAIL
        );

        // 8. Z-slice overlap guard when `by_count == 1 && z_count > 1` with small row/depth pitch:
        let thin_z_box = D3d12Box {
            left: 0,
            top: 0,
            front: 0,
            right: 8,
            bottom: 1, // by_count == 1
            back: 2,   // z_count == 2
        };
        assert_eq!(
            write_sub(
                vol.as_raw(),
                0,
                (&thin_z_box as *const D3d12Box).cast(),
                vol_in.as_ptr().cast(),
                4, // tiny row pitch (< copy_row_bytes=32)
                8, // depth pitch < copy_row_bytes=32 -> must reject!
            ),
            E_INVALIDARG
        );

        // 9. Depth-only (`D32_FLOAT = 40`, 1 plane) and depth+stencil (`D24S8 = 45`, plane 1 rejected):
        let d32_desc = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 8,
            height: 8,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 40, // D32_FLOAT (depth-only, 1 plane)
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 1,
            flags: 0,
        };
        let mut raw_d32 = std::ptr::null_mut();
        assert_eq!(
            create_committed(
                d,
                &custom_wb_heap,
                0,
                &d32_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_d32,
            ),
            S_OK
        );
        let d32 = ComPtr::from_raw_owned(raw_d32.cast::<ResourceXObject>()).unwrap();
        let d32_buf = [0x3Fu8; 8 * 8 * 4];
        assert_eq!(
            write_sub(d32.as_raw(), 0, std::ptr::null(), d32_buf.as_ptr().cast(), 32, 0),
            S_OK
        );
        assert_eq!(
            write_sub(d32.as_raw(), 1, std::ptr::null(), d32_buf.as_ptr().cast(), 32, 0),
            E_INVALIDARG
        );

        let d24s8_desc = D3d12ResourceDesc { format: 45, ..d32_desc };
        let mut raw_d24s8 = std::ptr::null_mut();
        assert_eq!(
            create_committed(
                d,
                &custom_wb_heap,
                0,
                &d24s8_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_d24s8,
            ),
            S_OK
        );
        let d24s8 = ComPtr::from_raw_owned(raw_d24s8.cast::<ResourceXObject>()).unwrap();
        assert_eq!(
            write_sub(d24s8.as_raw(), 0, std::ptr::null(), d32_buf.as_ptr().cast(), 32, 0),
            S_OK
        );
        // Plane 1 (stencil) must be rejected cleanly with E_INVALIDARG (no OOB or plane-0 clobber).
        assert_eq!(
            write_sub(d24s8.as_raw(), 1, std::ptr::null(), d32_buf.as_ptr().cast(), 8, 0),
            E_INVALIDARG
        );
        let mut stencil_out = [0u8; 8 * 8];
        assert_eq!(
            read_sub(
                d24s8.as_raw(),
                stencil_out.as_mut_ptr().cast(),
                8,
                0,
                1,
                std::ptr::null(),
            ),
            E_INVALIDARG
        );

        // 10. MSAA texture (`sample_desc.count > 1`) rejected with E_INVALIDARG:
        let msaa_desc = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 16,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_desc: DxgiSampleDesc { count: 4, quality: 0 },
            layout: 0,
            flags: 1,
        };
        let mut raw_msaa = std::ptr::null_mut();
        assert_eq!(
            create_committed(
                d,
                &custom_wb_heap,
                0,
                &msaa_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_msaa,
            ),
            S_OK
        );
        let msaa = ComPtr::from_raw_owned(raw_msaa.cast::<ResourceXObject>()).unwrap();
        assert_eq!(
            write_sub(msaa.as_raw(), 0, std::ptr::null(), xor_in.as_ptr().cast(), 64, 0),
            E_INVALIDARG
        );
        assert_eq!(
            read_sub(
                msaa.as_raw(),
                xor_out.as_mut_ptr().cast(),
                64,
                0,
                0,
                std::ptr::null(),
            ),
            E_INVALIDARG
        );
    }
}

/// Multi-frame splash-loop regression: placed resources + `AllocatorX::SetAllocatorCallbackX` +
/// `ResetX` + `DrawInstanced(3, 1, 0, 0)` + `ExecuteCommandLists` + `PresentX` across 3 frames.
#[test]
fn multi_frame_splash_draw_and_present_x_loop_succeeds() {
    type CreateQueueFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreateAllocFn =
        unsafe extern "win64" fn(*mut DeviceXObject, u32, *const Guid, *mut *mut c_void) -> HResult;
    type CreateListFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u32,
        u32,
        *mut c_void,
        *mut PsoXObject,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreateGfxPsoFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12GraphicsPipelineStateDescHead,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreateHeapFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12HeapDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreatePlacedFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *mut c_void,
        u64,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type SetAllocCbFn = unsafe extern "win64" fn(*mut AllocatorXObject, usize, usize) -> HResult;
    type AllocResetFn = unsafe extern "win64" fn(*mut AllocatorXObject) -> HResult;
    type SetPsoFn = unsafe extern "win64" fn(*mut ListXObject, *mut PsoXObject);
    type DrawFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u32, u32);
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
    type ResetXFn = unsafe extern "win64" fn(
        *mut ListXObject,
        *mut AllocatorXObject,
        *mut PsoXObject,
        u32,
    ) -> HResult;
    type ExecListsFn =
        unsafe extern "win64" fn(*mut QueueXObject, u32, *const *mut ListXObject);
    type PresentXFn = unsafe extern "win64" fn(
        *mut QueueXObject,
        u32,
        *const D3d12XboxPresentPlaneParameters,
        *const D3d12XboxPresentParameters,
    ) -> HResult;

    let presents = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let presents_cb = std::sync::Arc::clone(&presents);
    let dev = create_device_x(DeviceRuntimeConfig {
        on_present: Some(std::sync::Arc::new(move |_| {
            presents_cb.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        })),
        ..DeviceRuntimeConfig::default()
    });
    let d = dev.as_raw();

    // SAFETY: Exercising multi-frame D3D12-X command recording, placed resources, and PresentX.
    unsafe {
        let create_q: CreateQueueFn = vtable_fn(d, device_slots::CREATE_COMMAND_QUEUE);
        let create_a: CreateAllocFn = vtable_fn(d, device_slots::CREATE_COMMAND_ALLOCATOR);
        let create_l: CreateListFn = vtable_fn(d, device_slots::CREATE_COMMAND_LIST);
        let create_pso: CreateGfxPsoFn =
            vtable_fn(d, device_slots::CREATE_GRAPHICS_PIPELINE_STATE);
        let create_heap: CreateHeapFn = vtable_fn(d, device_slots::CREATE_HEAP);
        let create_placed: CreatePlacedFn = vtable_fn(d, device_slots::CREATE_PLACED_RESOURCE);

        let qdesc = D3d12CommandQueueDesc::default();
        let mut raw_q = std::ptr::null_mut();
        assert_eq!(create_q(d, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q), S_OK);
        let queue = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();

        let mut raw_a = std::ptr::null_mut();
        assert_eq!(
            create_a(d, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut raw_a),
            S_OK
        );
        let alloc = ComPtr::from_raw_owned(raw_a.cast::<AllocatorXObject>()).unwrap();
        let set_cb: SetAllocCbFn =
            vtable_fn(alloc.as_raw(), allocator_slots::SET_ALLOCATOR_CALLBACK_X);
        assert_eq!(set_cb(alloc.as_raw(), 0x1000, 0x2000), S_OK);

        let empty_bc = D3d12ShaderBytecode {
            p_shader_bytecode: std::ptr::null(),
            byte_length: 0,
        };
        let pso_desc = D3d12GraphicsPipelineStateDescHead {
            p_root_signature: std::ptr::null_mut(),
            vs: empty_bc,
            ps: empty_bc,
            ds: empty_bc,
            hs: empty_bc,
            gs: empty_bc,
        };
        let mut raw_pso = std::ptr::null_mut();
        assert_eq!(
            create_pso(d, &pso_desc, &IID_ID3D12_PIPELINE_STATE, &mut raw_pso),
            S_OK
        );
        let pso = ComPtr::from_raw_owned(raw_pso.cast::<PsoXObject>()).unwrap();

        let heap_desc = D3d12HeapDesc {
            size_in_bytes: 2 * 1024 * 1024,
            properties: D3d12HeapProperties {
                heap_type: 1,
                ..Default::default()
            },
            alignment: 65536,
            flags: 0,
        };
        let mut raw_h = std::ptr::null_mut();
        assert_eq!(create_heap(d, &heap_desc, &IID_ID3D12_HEAP, &mut raw_h), S_OK);
        let heap = ComPtr::from_raw_owned(raw_h.cast::<HeapMemXObject>()).unwrap();

        let rt_desc = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 1,
        };
        let mut raw_rt = std::ptr::null_mut();
        assert_eq!(
            create_placed(
                d,
                heap.as_void_ptr(),
                0,
                &rt_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_rt,
            ),
            S_OK
        );
        let rt = ComPtr::from_raw_owned(raw_rt.cast::<ResourceXObject>()).unwrap();

        let mut raw_l = std::ptr::null_mut();
        assert_eq!(
            create_l(
                d,
                0,
                0,
                alloc.as_void_ptr(),
                pso.as_raw(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut raw_l,
            ),
            S_OK
        );
        let list = ComPtr::from_raw_owned(raw_l.cast::<ListXObject>()).unwrap();

        let set_pso: SetPsoFn = vtable_fn(list.as_raw(), list_slots::SET_PIPELINE_STATE);
        let draw: DrawFn = vtable_fn(list.as_raw(), list_slots::DRAW_INSTANCED);
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);
        let reset_x: ResetXFn = vtable_fn(
            list.as_raw(),
            ConsoleAbiEra::Newer.list_slot(list_slots::OLDER_RESET_X),
        );
        let alloc_reset: AllocResetFn = vtable_fn(alloc.as_raw(), allocator_slots::RESET);
        let exec_lists: ExecListsFn = vtable_fn(queue.as_raw(), queue_slots::EXECUTE_COMMAND_LISTS);
        let present_x: PresentXFn = vtable_fn(
            queue.as_raw(),
            ConsoleAbiEra::Newer.queue_slot(queue_slots::OLDER_PRESENT_X),
        );

        let rt_ptr = rt.as_void_ptr();
        let plane = D3d12XboxPresentPlaneParameters {
            token: 1,
            resource_count: 1,
            pp_resources: &rt_ptr,
            ..Default::default()
        };
        let pparams = D3d12XboxPresentParameters::default();

        for frame in 0..3u64 {
            if frame > 0 {
                assert_eq!(alloc_reset(alloc.as_raw()), S_OK);
                assert_eq!(reset_x(list.as_raw(), alloc.as_raw(), pso.as_raw(), 0), S_OK);
            }
            set_pso(list.as_raw(), pso.as_raw());
            draw(list.as_raw(), 3, 1, 0, 0);
            assert_eq!(close(list.as_raw()), S_OK);
            let list_ptr = list.as_raw();
            exec_lists(queue.as_raw(), 1, &list_ptr);
            assert_eq!(present_x(queue.as_raw(), 1, &plane, &pparams), S_OK);
        }

        assert_eq!(presents.load(std::sync::atomic::Ordering::SeqCst), 3);
    }
}

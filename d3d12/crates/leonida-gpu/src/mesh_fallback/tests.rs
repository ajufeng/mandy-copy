//! The mesh fallback's recording ([`MeshRun`]) on a device, several runs in
//! one command list as a title records them, then a draw of the title's
//! own: each run draws what its own dispatch wrote, a counted indirect run
//! with a count of 0 draws nothing (the header's instance count starts at 0
//! each run), and the strip after them draws as a strip.

use leonida_shader::HwStage;
use leonida_shader::emit::host::Host;
use leonida_shader::emit::test_programs::{MESH_CULL, MESH_TRIANGLE, color_ps, position_vs, triangle_mesh_program};
use leonida_shader::emit::{HostShader, MESH_OUT_BYTES, SLOT_MESH_IN, mesh_vs, set_host_mesh_shaders};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::MeshRun;

const SIZE: u32 = 16;
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const YELLOW: [f32; 4] = [1.0, 1.0, 0.0, 1.0];
const MAGENTA: [f32; 4] = [1.0, 0.0, 1.0, 1.0];

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, bytes: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain descriptions that outlive the call.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bytes,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                    ..Default::default()
                },
                state,
                None,
                &mut made,
            )
            .unwrap();
    }
    made.unwrap()
}

/// An upload buffer holding `data`.
fn upload<T: Copy>(device: &ID3D12Device, data: &[T]) -> ID3D12Resource {
    let bytes = size_of_val(data);
    let b = buffer(device, D3D12_HEAP_TYPE_UPLOAD, bytes.max(256) as u64, false, D3D12_RESOURCE_STATE_GENERIC_READ);
    // SAFETY: a mapped upload buffer of at least `bytes`.
    unsafe {
        let mut p = std::ptr::null_mut();
        b.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), p.cast::<u8>(), bytes);
        b.Unmap(0, None);
    }
    b
}

fn signature(device: &ID3D12Device, kind: D3D12_INDIRECT_ARGUMENT_TYPE, stride: u32) -> ID3D12CommandSignature {
    let argument = D3D12_INDIRECT_ARGUMENT_DESC { Type: kind, ..Default::default() };
    let mut made: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    unsafe {
        device
            .CreateCommandSignature(
                &D3D12_COMMAND_SIGNATURE_DESC {
                    ByteStride: stride,
                    NumArgumentDescs: 1,
                    pArgumentDescs: &argument,
                    NodeMask: 0,
                },
                None,
                &mut made,
            )
            .unwrap();
    }
    made.unwrap()
}

/// The colour a texel ends with: the strip's right half over the second
/// run's lower-left triangle over the first run's whole target.
fn expected(column: u32, row: u32) -> [f32; 4] {
    let x = -1.0 + (2 * column + 1) as f32 / SIZE as f32;
    let y = 1.0 - (2 * row + 1) as f32 / SIZE as f32;
    if x > 0.0 {
        MAGENTA
    } else if x + y < 0.0625 {
        GREEN
    } else {
        RED
    }
}

#[test]
fn mesh_runs_in_one_list_draw_their_own_groups_and_the_strip_after_them_its_strip() {
    // The programs as compute, as on a host without mesh shaders.
    set_host_mesh_shaders(false);
    let programs = [
        triangle_mesh_program(MESH_TRIANGLE, 4.0),
        // Far corners at 1.0625: the target's lower-left triangle, its edge
        // past every texel centre (x + y < 0.0625).
        triangle_mesh_program(MESH_TRIANGLE, 2.0625),
        triangle_mesh_program(MESH_TRIANGLE | MESH_CULL, 4.0),
    ];
    set_host_mesh_shaders(true);
    let [full, half, culled] = programs.map(|p| p.unwrap());
    let layout = full.mesh_out.clone().expect("translated as compute");
    let vs = HostShader {
        stage: HwStage::Vs,
        dxil: mesh_vs(&layout, None).unwrap(),
        user_data: vec![],
        samplers: vec![],
        static_samplers: vec![],
        root_cbvs: vec![],
        root_srvs: vec![SLOT_MESH_IN],
        root_uavs: vec![],
        root_indexed_views: vec![],
        half_views: vec![],
        mesh_out: None,
        ray_queries: Default::default(),
    };
    let strip_vs = position_vs();
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        let device = &host.device;
        let compute = |cs: &HostShader| {
            let root = host.root_signature_for(&[(cs, D3D12_SHADER_VISIBILITY_ALL)]).unwrap();
            let pso = host.compute_pipeline_with(&root, &cs.dxil).unwrap();
            (root, pso)
        };
        let [full_cs, half_cs, culled_cs] = [&full, &half, &culled].map(compute);
        let mesh_root = host.root_signature_for(&[(&vs, D3D12_SHADER_VISIBILITY_VERTEX)]).unwrap();
        let mesh_pso = |rgba| host.pipeline_with(&mesh_root, &vs.dxil, &color_ps(rgba).dxil).unwrap();
        let [red, green, blue, yellow] = [RED, GREEN, BLUE, YELLOW].map(mesh_pso);
        let strip_root = host.root_signature_for(&[(&strip_vs, D3D12_SHADER_VISIBILITY_VERTEX)]).unwrap();
        let strip_pso = host.pipeline_with(&strip_root, &strip_vs.dxil, &color_ps(MAGENTA).dxil).unwrap();

        // SAFETY: D3D12 calls with descriptions that outlive them; every
        // resource is alive until the fence below says the GPU is done.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            // The target.
            let mut target: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(SIZE),
                        Height: SIZE,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut target,
                )
                .unwrap();
            let target = target.unwrap();
            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(&target, None, rtv);
            list.ClearRenderTargetView(rtv, &[0.0; 4], None);

            let mesh_buffer =
                buffer(device, D3D12_HEAP_TYPE_DEFAULT, u64::from(MESH_OUT_BYTES), true, D3D12_RESOURCE_STATE_COMMON);
            // Two dispatch records (12 bytes apart) and the counts 1 and 0.
            let arguments = upload(device, &[1u32, 1, 1, 1, 1, 1]);
            let counts = upload(device, &[1u32, 0]);
            let dispatch = signature(device, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, 12);
            let draw = signature(device, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, 16);
            // The strip: the target's right half, x from 0 to 1.
            let corners: [[f32; 4]; 4] = [[0.0, -1.0, 0.5, 1.0], [1.0, -1.0, 0.5, 1.0], [0.0, 1.0, 0.5, 1.0], [1.0, 1.0, 0.5, 1.0]];
            let vertices = upload(device, &corners);

            // The title draws strips: its topology, set before the runs.
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            let run = MeshRun {
                list: &list,
                buffer: &mesh_buffer,
                out_param: 1,
                in_param: 1,
                max_primitives: layout.max_primitives,
                groups_cap: layout.groups_cap(),
                restore: Some(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP),
            };
            let bind_compute = |(root, pso): &(ID3D12RootSignature, ID3D12PipelineState)| {
                list.SetComputeRootSignature(root);
                list.SetPipelineState(pso);
                list.SetComputeRoot32BitConstant(0, 0, 0);
            };
            let graphics = |pso: &ID3D12PipelineState| {
                list.SetGraphicsRootSignature(&mesh_root);
                list.SetPipelineState(pso);
                list.SetGraphicsRoot32BitConstant(0, 0, 0);
                list.OMSetRenderTargets(1, Some(&rtv), false, None);
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    Width: SIZE as f32,
                    Height: SIZE as f32,
                    MaxDepth: 1.0,
                    ..Default::default()
                }]);
                list.RSSetScissorRects(&[RECT { right: SIZE as i32, bottom: SIZE as i32, ..Default::default() }]);
                true
            };

            // 1. Counted indirect, count 1: the whole target red.
            bind_compute(&full_cs);
            assert_eq!(run.indirect(&dispatch, &draw, (&arguments, 0), Some((&counts, 0)), || graphics(&red)), Some(true));
            // 2. Direct, three groups: the lower-left triangle green.
            bind_compute(&half_cs);
            assert!(run.direct(3, || graphics(&green)));
            // 3. Direct, the triangle culled: nothing blue, where the
            //    buffer still holds the green run's triangles.
            bind_compute(&culled_cs);
            assert!(run.direct(2, || graphics(&blue)));
            // 4. Counted indirect, count 0: no group runs, and the instance
            //    count the first indirect run left in the header is not
            //    drawn again: nothing yellow.
            bind_compute(&full_cs);
            assert_eq!(
                run.indirect(&dispatch, &draw, (&arguments, 12), Some((&counts, 4)), || graphics(&yellow)),
                Some(true)
            );
            // 5. The title's strip, its topology left as the runs restored it.
            list.SetGraphicsRootSignature(&strip_root);
            list.SetPipelineState(&strip_pso);
            list.SetGraphicsRoot32BitConstant(0, 0, 0);
            list.IASetVertexBuffers(
                0,
                Some(&[D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: vertices.GetGPUVirtualAddress(),
                    SizeInBytes: size_of_val(&corners) as u32,
                    StrideInBytes: 16,
                }]),
            );
            list.DrawInstanced(4, 1, 0, 0);

            // Read the target back.
            list.ResourceBarrier(&[crate::host::transition(
                &target,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let pitch = SIZE * 16;
            let readback = buffer(
                device,
                D3D12_HEAP_TYPE_READBACK,
                u64::from(pitch * SIZE),
                false,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                            Width: SIZE,
                            Height: SIZE,
                            Depth: 1,
                            RowPitch: pitch,
                        },
                    },
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&target),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                if let Err(e) = device.GetDeviceRemovedReason() {
                    panic!("{label}: device removed: {e}");
                }
                std::thread::yield_now();
            }
            let mut p = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut p)).unwrap();
            let texels = std::slice::from_raw_parts(p.cast::<[f32; 4]>(), (SIZE * SIZE) as usize).to_vec();
            readback.Unmap(0, None);

            let wrong: Vec<(u32, u32, [f32; 4], [f32; 4])> = (0..SIZE * SIZE)
                .map(|i| (i % SIZE, i / SIZE))
                .map(|(c, r)| (c, r, texels[(r * SIZE + c) as usize], expected(c, r)))
                .filter(|&(_, _, got, want)| got != want)
                .collect();
            assert!(
                wrong.is_empty(),
                "{label}: {} of {} texels differ, first (column, row, got, wanted): {:?}",
                wrong.len(),
                SIZE * SIZE,
                wrong[0]
            );
        }
        eprintln!("{label}: four mesh runs and a strip in one list drew as recorded");
        ran += 1;
    }
    if ran == 0 {
        eprintln!("no SM 6.6 device; skipped");
    }
}

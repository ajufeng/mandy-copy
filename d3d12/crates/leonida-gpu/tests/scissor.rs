//! A check of the driver, not of the port: what a scissor rectangle leaves of a draw on the PC's own
//! adapter and on WARP. An empty one
//! (`RECT { 0, 0, 0, 0 }`, what `LEONIDA_EXP_NO_PIXELS` sets before each draw) must leave no pixel, one
//! of a pixel (what `LEONIDA_EXP_MESH_ONE_PIXEL` sets) one, and the whole target all of them. A full-target
//! triangle is drawn into a small target under each and the pixels it wrote are counted.
//!
//! Asked because in the game, on an RTX 5060 Ti (2026-12-02), phases of `LEONIDA_EXP_NO_PIXELS` showed the
//! picture as ever and the card as busy as without it, while `LEONIDA_EXP_MESH_ONE_PIXEL` took 5.5 ms off.
//! The experiment counts on the first answer; a test of it cannot fail on the port's side.
//! No game files; an adapter that cannot be made is skipped.
#![cfg(windows)]

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Foundation::HANDLE;
use windows::core::{Interface, PCSTR, s};

const SIZE: u32 = 8;
/// A row of the read-back copy (256-byte aligned).
const PITCH: u32 = 256;

const SHADERS: &str = r#"
float4 vs(uint id : SV_VertexID) : SV_Position {
    // One triangle over the whole target.
    float2 at = float2((id << 1) & 2, id & 2);
    return float4(at * float2(2, -2) + float2(-1, 1), 0, 1);
}
float4 ps() : SV_Target { return float4(1, 1, 1, 1); }
"#;

fn compile(entry: PCSTR, target: PCSTR) -> Vec<u8> {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call; the blobs' own bytes.
    unsafe {
        let made = D3DCompile(SHADERS.as_ptr().cast(), SHADERS.len(), None, None, None, entry, target, 0, 0, &mut code, Some(&mut errors));
        if made.is_err() {
            let e = errors.unwrap();
            panic!("{}", String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize())));
        }
        let code = code.unwrap();
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize()).to_vec()
    }
}

fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() }
}

/// The adapters to ask: the default one, and WARP.
fn devices() -> Vec<(String, ID3D12Device)> {
    let mut out = Vec::new();
    // SAFETY: plain creation and queries.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device).is_ok()
            && let Some(device) = device
        {
            let name = CreateDXGIFactory1::<IDXGIFactory4>()
                .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
                .and_then(|a| a.GetDesc1())
                .map(|d| String::from_utf16_lossy(&d.Description).trim_end_matches('\0').to_owned())
                .unwrap_or_else(|_| "default adapter".to_owned());
            out.push((name, device));
        }
        if let Ok(warp) = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut device).is_ok()
                && let Some(device) = device
            {
                out.push(("WARP".to_owned(), device));
            }
        }
    }
    out
}

/// The full-target triangle's root signature and pipeline on `device`, from the compiled `vs` and `ps`.
fn pipeline(device: &ID3D12Device, vs: &[u8], ps: &[u8]) -> (ID3D12RootSignature, ID3D12PipelineState) {
    // SAFETY: plain creation; the descriptions' pointers live through the calls.
    unsafe {
        let root_desc = D3D12_ROOT_SIGNATURE_DESC::default();
        let (mut blob, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
        D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, Some(&mut errors)).unwrap();
        let blob = blob.unwrap();
        let root: ID3D12RootSignature = device
            .CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()))
            .unwrap();
        let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: code(vs),
            PS: code(ps),
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        pso_desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&pso_desc).unwrap();
        (root, pso)
    }
}

/// The pixels the triangle of `root` and `pso` writes under `scissor` (none: the list never sets one).
fn pixels_drawn(device: &ID3D12Device, (root, pso): &(ID3D12RootSignature, ID3D12PipelineState), scissor: Option<RECT>) -> usize {
    // SAFETY: plain creation, recording and a wait; the mapped read-back is read after the fence.
    unsafe {
        let card = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let back = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let target_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(SIZE),
            Height: SIZE,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut target: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(&card, D3D12_HEAP_FLAG_NONE, &target_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut target).unwrap();
        let target = target.unwrap();
        let read_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(PITCH * SIZE),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut read: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(&back, D3D12_HEAP_FLAG_NONE, &read_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut read).unwrap();
        let read = read.unwrap();

        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .unwrap();
        let rtv = heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&target, None, rtv);

        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, pso).unwrap();
        list.ClearRenderTargetView(rtv, &[0.0; 4], None);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        list.SetGraphicsRootSignature(root);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.RSSetViewports(&[D3D12_VIEWPORT { Width: SIZE as f32, Height: SIZE as f32, MaxDepth: 1.0, ..Default::default() }]);
        if let Some(scissor) = scissor {
            list.RSSetScissorRects(&[scissor]);
        }
        list.DrawInstanced(3, 1, 0, 0);
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&target),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_RENDER_TARGET,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
            ..Default::default()
        }]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&read),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R8G8B8A8_UNORM, Width: SIZE, Height: SIZE, Depth: 1, RowPitch: PITCH },
                },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&target),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);

        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        // (No event: the call itself waits for the fence.)
        fence.SetEventOnCompletion(1, HANDLE::default()).unwrap();

        let mut data = std::ptr::null_mut();
        read.Map(0, None, Some(&mut data)).unwrap();
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), (PITCH * SIZE) as usize);
        let drawn = (0..SIZE as usize)
            .flat_map(|y| (0..SIZE as usize).map(move |x| y * PITCH as usize + x * 4))
            .filter(|&at| bytes[at..at + 4] != [0; 4])
            .count();
        read.Unmap(0, None);
        drawn
    }
}

#[test]
fn a_scissor_leaves_only_its_own_pixels() {
    let devices = devices();
    if devices.is_empty() {
        eprintln!("no adapter: skipped");
        return;
    }
    let all = (SIZE * SIZE) as usize;
    let cases = [
        ("empty (LEONIDA_EXP_NO_PIXELS)", Some(RECT::default()), Some(0)),
        ("one pixel (LEONIDA_EXP_MESH_ONE_PIXEL)", Some(RECT { left: 0, top: 0, right: 1, bottom: 1 }), Some(1)),
        ("the whole target", Some(RECT { left: 0, top: 0, right: SIZE as i32, bottom: SIZE as i32 }), Some(all)),
        // Never set: Direct3D 12 leaves a new list's scissor undefined, so this one only reports.
        ("never set in the list", None, None),
    ];
    let (vs, ps) = (compile(s!("vs"), s!("vs_5_0")), compile(s!("ps"), s!("ps_5_0")));
    let mut wrong = Vec::new();
    for (adapter, device) in &devices {
        let pipeline = pipeline(device, &vs, &ps);
        for (what, scissor, expected) in cases {
            let drawn = pixels_drawn(device, &pipeline, scissor);
            eprintln!("{adapter}: scissor {what}: {drawn} of {all} pixels drawn (expected {expected:?})");
            if let Some(expected) = expected
                && drawn != expected
            {
                wrong.push(format!("{adapter}: {what}: {drawn}, not {expected}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("; "));
}

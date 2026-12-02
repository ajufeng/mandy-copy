use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

use tracing::Subscriber;
use tracing::field::{Field, Visit};
use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCOMPILE_SKIP_OPTIMIZATION;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_SAMPLE_DESC};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

use super::*;

fn test_dxc() -> Option<&'static Dxc> {
    static TEST_DXC: LazyLock<Option<Dxc>> = LazyLock::new(|| {
        let pair = |dir: &Path| {
            dir.is_absolute() && dir.join("dxcompiler.dll").is_file() && dir.join("dxil.dll").is_file()
        };
        if let Some(dir) = std::env::var_os("LEONIDA_TEST_DXC_DIR")
            .map(PathBuf::from)
            .filter(|d| pair(d))
        {
            return load_dxc_from(&dir).ok();
        }
        if let Ok(dxc) = load_dxc() {
            return Some(dxc);
        }
        let kits = PathBuf::from(std::env::var_os("ProgramFiles(x86)")?)
            .join("Windows Kits")
            .join("10")
            .join("bin");
        let mut candidates: Vec<PathBuf> = std::fs::read_dir(kits)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path().join("x64")))
            .filter(|d| pair(d))
            .collect();
        candidates.sort();
        candidates.into_iter().rev().find_map(|dir| load_dxc_from(&dir).ok())
    });
    TEST_DXC.as_ref()
}

pub(crate) fn test_dxc_compile(source: &str, entry: &str, profile: PCWSTR) -> Option<Result<Vec<u8>>> {
    let dxc = test_dxc()?;
    Some(compile_dxc(dxc, source, entry, profile).and_then(|code| Ok(code.bytes()?.to_vec())))
}

fn test_device() -> Option<ID3D12Device> {
    let mut device = None::<ID3D12Device>;
    // SAFETY: creates a private D3D12 device on the default adapter without touching global host state.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()? };
    device
}

fn supports_sm6(device: &ID3D12Device) -> bool {
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_0,
    };
    // SAFETY: `model` is a properly sized, mutable `D3D12_FEATURE_DATA_SHADER_MODEL`.
    let checked = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut model).cast(),
                std::mem::size_of_val(&model) as u32,
            )
            .is_ok()
    };
    checked && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_0.0
}

/// # Safety
/// `p` must point to a NUL-terminated UTF-16 string.
unsafe fn pcwstr_to_string(p: PCWSTR) -> String {
    // SAFETY: forwarded from caller.
    String::from_utf16_lossy(unsafe { p.as_wide() })
}

#[test]
fn dxc_routing_selects_sm6_only_on_wine_for_supported_sm51_flags() {
    for target in [&b"cs_5_1"[..], &b"ps_5_1"[..], &b"vs_5_1"[..]] {
        assert!(dxc_profile_for(false, target, 0).is_none());
        assert!(dxc_profile_for(false, target, D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES).is_none());
        assert!(dxc_profile_for(true, target, D3DCOMPILE_SKIP_OPTIMIZATION).is_none());
        assert!(
            dxc_profile_for(
                true,
                target,
                D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES | D3DCOMPILE_SKIP_OPTIMIZATION,
            )
            .is_none()
        );
    }
    for (target, expected) in [
        (&b"cs_5_1"[..], "cs_6_0"),
        (&b"ps_5_1"[..], "ps_6_0"),
        (&b"vs_5_1"[..], "vs_6_0"),
    ] {
        for flags in [0, D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES] {
            let got = dxc_profile_for(true, target, flags).expect("SM 5.1 target routes to DXC on Wine");
            // SAFETY: `dxc_profile_for` returns static `w!(...)` literals.
            assert_eq!(unsafe { pcwstr_to_string(got) }, expected);
        }
    }
    for unsupported in [&b"cs_5_0"[..], &b"ps_5_0"[..], &b"vs_5_0"[..], &b"cs_6_0"[..], &b"gs_5_1"[..]] {
        assert!(dxc_profile_for(true, unsupported, 0).is_none());
    }
}

struct WarnCapture(Arc<Mutex<Vec<String>>>);

#[derive(Default)]
struct MessageVisitor(String);

impl Visit for MessageVisitor {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.0 = value.to_owned();
        }
    }
}

impl Subscriber for WarnCapture {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() <= tracing::Level::WARN
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        if *event.metadata().level() == tracing::Level::WARN {
            let mut visitor = MessageVisitor::default();
            event.record(&mut visitor);
            self.0.lock().unwrap().push(visitor.0);
        }
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

#[test]
fn dxc_status_error_logs_hresult_when_diagnostic_blob_is_empty() {
    let events = Arc::new(Mutex::new(Vec::new()));
    tracing::subscriber::with_default(WarnCapture(Arc::clone(&events)), || {
        let empty = dxc_status_error(E_FAIL, None);
        assert_eq!(empty.code(), E_FAIL);

        let named = dxc_status_error(E_INVALIDARG, Some("leonida.hlsl:1:12: error: unexpected token".into()));
        assert_eq!(named.code(), E_INVALIDARG);
    });

    let logged = events.lock().unwrap();
    assert_eq!(logged.len(), 2, "both empty-blob and diagnostic-blob errors must log a WARN: {logged:?}");
    assert!(
        logged[0].contains("DXC:") && logged[0].contains("0x80004005"),
        "expected DXC status HRESULT in empty-blob warning, got: {:?}",
        logged[0]
    );
    assert_eq!(logged[1], "DXC: leonida.hlsl:1:12: error: unexpected token");

    let empty_dir = tempfile::tempdir().expect("tempdir");
    assert!(load_dxc_from(empty_dir.path()).is_err(), "missing DXC pair must fail cleanly");
}

#[test]
fn native_compile_preserves_embedded_root_signatures_and_reports_invalid_hlsl() {
    // SAFETY: literal NUL-terminated names.
    let cs = unsafe { compile_named(crate::host::CARD_COMPARE, s!("card compare"), s!("main"), s!("cs_5_1"), 0) }
        .expect("CARD_COMPARE compiles with FXC");
    let bytes = cs.bytes().expect("compiled bytes");
    assert!(!bytes.is_empty());

    let unbounded = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors=unbounded))"
ByteAddressBuffer tables[] : register(t0);
RWByteAddressBuffer out_buf : register(u0);
[RootSignature("UAV(u0), " RS)]
[numthreads(1, 1, 1)]
void main() { out_buf.Store(0, tables[0].Load(0)); }
"#;
    // SAFETY: literal NUL-terminated names.
    let table_cs = unsafe {
        compile_named(
            unbounded,
            s!("unbounded"),
            s!("main"),
            s!("cs_5_1"),
            D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES,
        )
    }
    .expect("unbounded descriptor table shader compiles");
    let table_bytes = table_cs.bytes().expect("compiled bytes");

    if let Some(device) = test_device() {
        // SAFETY: valid compiled blobs with embedded root signatures.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).expect("CARD_COMPARE root signature");
            let _pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .expect("CARD_COMPARE compute PSO");
            let _table_root: ID3D12RootSignature =
                device.CreateRootSignature(0, table_bytes).expect("unbounded table root signature");
        }
    }

    // SAFETY: literal NUL-terminated names.
    let bad = unsafe { compile_named("void main( {", s!("invalid"), s!("main"), s!("cs_5_1"), 0) };
    assert!(bad.is_err(), "invalid HLSL must fail compilation");
}

#[test]
fn dxc_compiles_card_compare_with_embedded_root_signature_and_utf8_errors() {
    let Some(dxc) = test_dxc() else {
        eprintln!("skipping DXC unit check: no dxcompiler.dll + dxil.dll pair found");
        return;
    };
    let compiled = compile_dxc(dxc, crate::host::CARD_COMPARE, "main", w!("cs_6_0"))
        .expect("DXC compiles CARD_COMPARE as cs_6_0");
    let bytes = compiled.bytes().expect("compiled bytes");
    assert!(!bytes.is_empty());
    if let Some(device) = test_device().filter(supports_sm6) {
        // SAFETY: signed DXIL blob with embedded root signature.
        unsafe {
            let root: ID3D12RootSignature =
                device.CreateRootSignature(0, bytes).expect("DXC CARD_COMPARE root signature");
            let _pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .expect("DXC CARD_COMPARE compute PSO");
        }
    }

    let bad = invoke_dxc(dxc, "void main( { not_hlsl;", "main", w!("cs_6_0"))
        .expect("DXC returns a result for invalid HLSL");
    // Check DXC's own output directly because Wine may not preserve extended Error::new text.
    // SAFETY: bad is a live DXC result from the call above.
    let status = unsafe { bad.GetStatus() }.expect("DXC compile status");
    assert!(status.is_err(), "invalid HLSL must fail DXC compilation");
    let msg = unsafe { dxc_errors(&bad) }.expect("DXC diagnostic text");
    assert!(msg.contains("error:"), "expected UTF-8 DXC diagnostic, got: {msg:?}");
    assert!(compile_dxc(dxc, "void main( { not_hlsl;", "main", w!("cs_6_0")).is_err());
}

const DISPATCH_SHADER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0), DescriptorTable(SRV(t0, numDescriptors=unbounded))"
cbuffer Constants : register(b0) {
    uint addend;
    uint slot;
};
ByteAddressBuffer inputs[] : register(t0);
RWByteAddressBuffer out_buf : register(u0);
[RootSignature(RS)]
[numthreads(4, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint v = inputs[slot].Load(tid.x * 4);
    out_buf.Store(tid.x * 4, (v ^ 0x5a5a5a5au) + addend + tid.x);
}
"#;

fn dispatch_and_read_back(device: &ID3D12Device, bytecode: &[u8]) -> [u32; 4] {
    let buffer_desc = |width: u64, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let make_buffer = |heap_type: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, flags: D3D12_RESOURCE_FLAGS| {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            ..Default::default()
        };
        let mut resource = None::<ID3D12Resource>;
        // SAFETY: plain committed 64-byte buffer creation on the caller's device.
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(64, flags),
                    state,
                    None,
                    &mut resource,
                )
                .expect("create buffer");
        }
        resource.expect("committed buffer")
    };

    // SAFETY: all D3D12 objects stay alive until the fence wait completes; buffer mappings
    // use valid 16-byte ranges within 64-byte allocations; event handle is closed before return.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytecode).expect("embedded root signature");
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytecode.as_ptr().cast(),
                    BytecodeLength: bytecode.len(),
                },
                ..Default::default()
            })
            .expect("compute PSO");

        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("command queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("command allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pso)
            .expect("command list");

        let src_wrong = make_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let src_chosen = make_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        );
        let out_uav = make_buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let readback = make_buffer(
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        );

        let upload_words = |buf: &ID3D12Resource, words: [u32; 4]| {
            let mut ptr = std::ptr::null_mut();
            buf.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut ptr))
                .expect("map upload buffer");
            ptr.cast::<[u32; 4]>().write(words);
            buf.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }));
        };
        upload_words(&src_wrong, [0xdead_beef; 4]);
        upload_words(&src_chosen, [0x1111_0001, 0x2222_0002, 0x3333_0003, 0x4444_0004]);

        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
            .expect("descriptor heap");
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let raw_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: 4,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let mut cpu = heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateShaderResourceView(&src_wrong, Some(&raw_srv), cpu);
        cpu.ptr += step;
        device.CreateShaderResourceView(&src_chosen, Some(&raw_srv), cpu);

        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&out_uav),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_COMMON,
                    StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                }),
            },
        }]);
        list.SetComputeRootSignature(&root);
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        let constants = [0x1020_3040u32, 1u32];
        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
        list.SetComputeRootUnorderedAccessView(1, out_uav.GetGPUVirtualAddress());
        list.SetComputeRootDescriptorTable(2, heap.GetGPUDescriptorHandleForHeapStart());
        list.Dispatch(1, 1, 1);

        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&out_uav),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        }]);
        list.CopyBufferRegion(&readback, 0, &out_uav, 0, 16);
        list.Close().expect("close command list");

        let submitted: [Option<ID3D12CommandList>; 1] = [Some(list.cast().expect("ID3D12CommandList"))];
        queue.ExecuteCommandLists(&submitted);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        queue.Signal(&fence, 1).expect("signal fence");
        let event = CreateEventW(None, false, false, None).expect("fence event");
        let wait_res = fence.SetEventOnCompletion(1, event);
        if wait_res.is_ok() {
            WaitForSingleObject(event, INFINITE);
        }
        let _ = CloseHandle(event);
        wait_res.expect("set event on completion");
        device.GetDeviceRemovedReason().expect("device stayed healthy");

        let mut mapped = std::ptr::null_mut();
        readback
            .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 16 }), Some(&mut mapped))
            .expect("map readback");
        let got = mapped.cast::<[u32; 4]>().read();
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        got
    }
}

#[test]
fn compiled_compute_shader_dispatches_and_reads_back_on_fxc_and_dxc() {
    let Some(device) = test_device() else {
        eprintln!("SKIP: no D3D12 device");
        return;
    };
    let expected = [0x1111_0001u32, 0x2222_0002, 0x3333_0003, 0x4444_0004]
        .into_iter()
        .enumerate()
        .map(|(lane, v)| (v ^ 0x5a5a_5a5a).wrapping_add(0x1020_3040).wrapping_add(lane as u32))
        .collect::<Vec<_>>();
    let expected: [u32; 4] = expected.try_into().unwrap();

    // SAFETY: literal NUL-terminated names.
    let fxc = unsafe {
        compile_named(
            DISPATCH_SHADER,
            s!("dispatch check"),
            s!("main"),
            s!("cs_5_1"),
            D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES,
        )
    }
    .expect("compile_named compiles dispatch shader");
    let fxc_got = dispatch_and_read_back(&device, fxc.bytes().expect("FXC bytes"));
    assert_eq!(fxc_got, expected, "FXC cs_5_1 dispatch readback mismatch");

    let Some(dxc) = test_dxc() else {
        eprintln!("skipping DXC hardware dispatch check: no dxcompiler.dll + dxil.dll pair found");
        return;
    };
    if !supports_sm6(&device) {
        eprintln!("skipping DXC hardware dispatch check: adapter does not advertise SM 6.0");
        return;
    }
    let profile = dxc_profile_for(true, b"cs_5_1", D3DCOMPILE_ENABLE_UNBOUNDED_DESCRIPTOR_TABLES)
        .expect("Wine routes cs_5_1 unbounded to cs_6_0");
    let dxc_code = compile_dxc(dxc, DISPATCH_SHADER, "main", profile).expect("DXC compiles dispatch shader as cs_6_0");
    let dxc_got = dispatch_and_read_back(&device, dxc_code.bytes().expect("DXC bytes"));
    assert_eq!(dxc_got, expected, "DXC cs_6_0 dispatch readback mismatch");
}

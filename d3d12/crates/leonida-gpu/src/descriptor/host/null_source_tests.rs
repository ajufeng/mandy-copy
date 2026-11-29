use super::*;
use std::time::Instant;
use windows::core::s;

const READ: &str = r#"
#define RS "DescriptorTable(SRV(t0)), UAV(u0)"
Texture2D<float4> image : register(t0);
RWByteAddressBuffer result : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    result.Store4(0, asuint(image.Load(int3(0, 0, 0))));
}
"#;

fn test_texture(host: &crate::host::Host) -> ID3D12Resource {
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: a plain 1x1 RGBA texture and an open list owned by the test.
    unsafe {
        host.device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 1,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut texture,
            )
            .expect("a texture for the real descriptor");
        let texture = texture.unwrap();
        let list = host.new_list().unwrap();
        list.list.ClearRenderTargetView(
            host.rtv(Some(&texture), None),
            &[1.0, 0.0, 1.0, 1.0],
            None,
        );
        list.list.ResourceBarrier(&[crate::host::transition(
            &texture,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
        list.close();
        host.execute(&[&list]);
        texture
    }
}

fn put_test_view(host: &crate::host::Host, heap: &HostHeap, index: u32, texture: &ID3D12Resource) {
    // SAFETY: a live texture and the slot where this thread makes this view.
    unsafe {
        host.device
            .CreateShaderResourceView(texture, None, heap.at(index))
    };
    heap.put(index);
    heap.keep_ref(index, Some(texture));
}

struct ResetProbe {
    host: &'static crate::host::Host,
    heap: HostHeap,
    slot: u32,
    staging: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    texture: ID3D12Resource,
    output: ID3D12Resource,
    data: *mut u8,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

impl ResetProbe {
    fn new(host: &'static crate::host::Host) -> Self {
        let staging = staged(false, 0);
        let heap = HostHeap::new(false, 4).expect("a view heap");
        let slot = heap.dynamic(2).expect("two view slots");
        let texture = test_texture(host);
        let (output, data) = host.shared_buffer(256).expect("a readable output buffer");
        let code = crate::host::compile(READ, s!("main"), s!("cs_5_1")).expect("the test shader");
        // SAFETY: the shader carries its root signature and `code` lives through PSO creation.
        let (root, pipeline): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root = host.device.CreateRootSignature(0, &code).unwrap();
            let pipeline = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            (root, pipeline)
        };
        Self {
            host,
            heap,
            slot,
            staging,
            texture,
            output,
            data,
            root,
            pipeline,
        }
    }

    fn read(&self, index: u32) -> [u32; 4] {
        let list = self.host.new_list().unwrap();
        // SAFETY: the root arguments match READ. All referenced resources stay live until the fence.
        unsafe {
            self.data.cast::<[u32; 4]>().write([u32::MAX; 4]);
            list.list
                .SetDescriptorHeaps(&[Some(self.heap.heap.clone())]);
            list.list.SetComputeRootSignature(&self.root);
            list.list.SetPipelineState(&self.pipeline);
            list.list
                .SetComputeRootDescriptorTable(0, self.heap.gpu_handle(index));
            list.list
                .SetComputeRootUnorderedAccessView(1, self.output.GetGPUVirtualAddress());
            list.list.Dispatch(1, 1, 1);
            list.close();
            self.host.execute(&[&list]);
            self.host.device.GetDeviceRemovedReason().unwrap();
            self.data.cast::<[u32; 4]>().read_volatile()
        }
    }

    fn check(&self, reuse: bool, reset: impl FnOnce(&HostHeap, u32)) {
        let (heap, slot) = (&self.heap, self.slot);
        let color = [1.0f32.to_bits(), 0, 1.0f32.to_bits(), 1.0f32.to_bits()];
        put_test_view(self.host, heap, slot, &self.texture);
        heap.write_stride(slot, 4);
        assert_eq!(self.read(slot), color);
        assert!(heap.kept_in(slot).is_some());
        // Refill staging after the GPU read. The cached reset should leave this view untouched.
        put_test_view(self.host, heap, slot, &self.texture);
        reset(heap, slot);
        if let Some(staging) = self.staging {
            heap.copy_from(slot + 1, staging);
            assert_eq!(
                self.read(slot + 1),
                if reuse { color } else { [0; 4] },
                "staging after reuse={reuse}"
            );
        }
        assert_eq!(self.read(slot), [0; 4], "reuse={reuse}");
        assert!(heap.kept_in(slot).is_none(), "reuse={reuse}");
        let (_, _, strides) = heap.strides.as_ref().expect("a stride table");
        // SAFETY: this dynamic slot is inside the mapped stride table.
        assert_eq!(
            unsafe { (*strides as *const u32).add(slot as usize).read_volatile() },
            0
        );
    }
}

#[test]
fn canonical_null_source_reads_zero() {
    let Some(host) = host() else {
        eprintln!("skipping null descriptor readback: no host D3D12 device");
        return;
    };
    let probe = ResetProbe::new(host);
    if probe.staging.is_some() {
        assert!(
            canonical_null_source().is_some(),
            "one CPU-only source descriptor"
        );
    }
    for reuse in [false, true] {
        probe.check(reuse, |heap, slot| heap.make_null_using(slot, reuse));
    }
    println!(
        "offscreen descriptor readback complete, staging={}",
        probe.staging.is_some()
    );
}

/// Run on its own with `LEONIDA_NULL_VIEW_SOURCE=0` or `1`. To exercise
/// diagnostics precedence, also set `LEONIDA_AB=2,LEONIDA_NULL_VIEW_SOURCE`.
#[test]
#[ignore = "run in a fresh process with descriptor staging and test-specific environment"]
fn canonical_null_source_public_switch() {
    let fixed = match std::env::var("LEONIDA_NULL_VIEW_SOURCE").as_deref() {
        Ok("0") | Err(std::env::VarError::NotPresent) => false,
        Ok("1") => true,
        _ => panic!("set LEONIDA_NULL_VIEW_SOURCE to 0 or 1"),
    };
    let probe = ResetProbe::new(host().expect("a host D3D12 device"));
    assert!(
        probe.staging.is_some(),
        "enable descriptor staging for the sentinel"
    );
    if let Some(ab) = std::env::var_os("LEONIDA_AB") {
        assert_eq!(ab, "2,LEONIDA_NULL_VIEW_SOURCE");
        #[cfg(feature = "diagnostics")]
        {
            use std::time::Duration;
            let present = || crate::ab::presented(|_, _, _| {});
            present();
            assert!(!crate::ab::on(0), "start in phase 0");
            probe.check(false, HostHeap::make_null);
            println!("public make_null diagnostics phase=0 fixed={fixed} reuse=false");

            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                present();
                if crate::ab::on(0) {
                    break;
                }
                assert!(Instant::now() < deadline, "phase 1 did not start");
                std::thread::sleep(Duration::from_millis(10));
            }
            probe.check(true, HostHeap::make_null);
            println!("public make_null diagnostics phase=1 fixed={fixed} reuse=true");
        }
        #[cfg(not(feature = "diagnostics"))]
        panic!("build with diagnostics for LEONIDA_AB");
    } else {
        probe.check(fixed, HostHeap::make_null);
        println!("public make_null fixed={fixed} reuse={fixed}");
    }
}

/// Compare real-to-null transitions in the same host heap and on one thread.
/// Round zero warms both paths. Refill the same slots outside each timed pass.
#[test]
#[ignore]
fn canonical_null_source_paired_bench() {
    const SLOTS: u32 = 6_656;
    const ROUNDS: u32 = 8;
    let host = host().expect("a host D3D12 device");
    let staging = staged(false, 0).is_some();
    // SAFETY: a plain device query.
    let adapter = unsafe { host.device.GetAdapterLuid() };
    println!(
        "D3D12 adapter LUID {:08x}:{:08x}, staging={staging}",
        adapter.HighPart, adapter.LowPart
    );
    assert!(staging, "enable descriptor staging for the comparison");
    assert!(
        canonical_null_source().is_some(),
        "one CPU-only source descriptor"
    );
    let heap = HostHeap::new(false, SLOTS).expect("a view heap");
    let texture = test_texture(host);
    for round in 0..=ROUNDS {
        let mut times = [std::time::Duration::ZERO; 2];
        for reuse in [round % 2 != 0, round % 2 == 0] {
            for slot in 0..SLOTS {
                put_test_view(host, &heap, slot, &texture);
            }
            let began = Instant::now();
            for slot in 0..SLOTS {
                heap.make_null_using(slot, reuse);
            }
            times[usize::from(reuse)] = began.elapsed();
        }
        if round != 0 {
            println!(
                "pair {round}, {SLOTS} real-to-null resets: staged {:.3} ms, cached {:.3} ms",
                times[0].as_secs_f64() * 1e3,
                times[1].as_secs_f64() * 1e3
            );
        }
    }
    // SAFETY: a plain device status query.
    unsafe { host.device.GetDeviceRemovedReason().unwrap() };
}

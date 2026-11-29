use super::*;
use windows::core::s;

const TRANSFER: &str = r#"
#define RS "DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), RootConstants(num32BitConstants=2, b0)"
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer target : register(u0);
cbuffer Offsets : register(b0) { uint source_offset; uint target_offset; };
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    target.Store2(target_offset, source.Load2(source_offset));
}
"#;

/// Reproduce the current null SRV and check a public D3D12 alternative with
/// synthetic buffers. The alternative is a probe, not used by the renderer.
#[test]
#[ignore = "offscreen descriptor probe requiring a host with raw view twins"]
fn listed_off_alignment_raw_twin_readback() {
    const SIZE: u64 = 4096;
    const POISON: u32 = 0xfeed_face;
    let host = host().expect("an active D3D12 device");
    let heap = HostHeap::new(false, 4).expect("a host view heap");
    let first = heap.dynamic(6).expect("six visible descriptor slots");
    assert_ne!(heap.raw, 0, "the host must allocate raw twins");
    let cpu = ListViews::new().expect("CPU-only per-recording descriptor storage");

    let title = Box::new([0u32; SIZE as usize / 4]);
    let address = title.as_ptr() as u64;
    struct Registration(u64);
    impl Drop for Registration {
        fn drop(&mut self) {
            crate::shadow::unregister(self.0 as usize, self.0);
        }
    }
    crate::shadow::register(address as usize, address, SIZE);
    let _registered = Registration(address);
    let source = crate::shadow::find(address, SIZE).expect("the registered buffer's host copy");
    let (target, result) = host.shared_buffer(SIZE).expect("a mapped write target");
    let values: [u32; 16] = std::array::from_fn(|i| 0x1234_5000 + i as u32);
    // SAFETY: a live mapped buffer of at least SIZE bytes.
    unsafe {
        let mut data = std::ptr::null_mut();
        source
            .buffer
            .Map(0, None, Some(&mut data))
            .expect("map source");
        data.cast::<[u32; 16]>().write(values);
        source.buffer.Unmap(0, None);
    }

    let code =
        crate::host::compile(TRANSFER, s!("main"), s!("cs_5_1")).expect("the sentinel shader");
    // SAFETY: code contains the matching root signature and lives through pipeline creation.
    let (root, pipeline): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
        let root = host
            .device
            .CreateRootSignature(0, &code)
            .expect("root signature");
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
            .expect("sentinel pipeline");
        (root, pipeline)
    };

    let run = |srv_slot, uav_slot, offsets: [u32; 2], expected: [u32; 2]| {
        let list = host.new_list().expect("an open sentinel list");
        // SAFETY: all descriptor bindings and mapped resources stay live until execute waits.
        unsafe {
            result.cast::<[u32; 16]>().write([POISON; 16]);
            list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pipeline);
            list.list
                .SetComputeRootDescriptorTable(0, heap.gpu_handle(srv_slot));
            list.list
                .SetComputeRootDescriptorTable(1, heap.gpu_handle(uav_slot));
            list.list
                .SetComputeRoot32BitConstants(2, 2, offsets.as_ptr().cast(), 0);
            list.list.Dispatch(1, 1, 1);
            list.close();
            host.execute(&[&list]);
            host.device
                .GetDeviceRemovedReason()
                .expect("the device finished the probe");
            let mut full = [POISON; 16];
            let start = 4 + offsets[1] as usize / 4;
            full[start..start + 2].copy_from_slice(&expected);
            assert_eq!(
                result.cast::<[u32; 16]>().read_volatile(),
                full,
                "target offsets {offsets:?}"
            );
        }
    };

    for bias in [4u32, 8, 12] {
        let target_bias = 16 - bias;
        let resource = [1, 0, 0, 0, SIZE as u32, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let start = 4 + bias / 4;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&[42, 1, 5768, 0, start, 0, 2, 0, 0, 0]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        let mut record = [0u32; 8];
        crate::descriptor::record(
            record.as_mut_ptr() as u64,
            View::Placed(false, resource, desc),
        );
        let words = [record[0], record[1], record[2]];
        // Same recording and record, first made and then copied from its cache.
        assert!(heap.make_listed(u64::from(bias), words, first).is_some());
        assert!(
            heap.make_listed(u64::from(bias), words, first + 1)
                .is_some()
        );
        flush_listed();

        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 4,
                    NumElements: bias / 4 + 2,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 4,
                    NumElements: target_bias / 4 + 2,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: private CPU-only slots, with live buffers for both views.
        unsafe {
            host.device
                .CreateShaderResourceView(&source.buffer, Some(&srv), cpu.slot(0));
            host.device.CreateUnorderedAccessView(
                &target,
                None::<&ID3D12Resource>,
                Some(&uav),
                cpu.slot(1),
            );
        }
        for slot in [first + 2, first + 4] {
            heap.copy_from(slot, cpu.slot(0));
            heap.copy_from(slot + 1, cpu.slot(1));
        }
        for slot in [first, first + 1] {
            run(heap.raw + slot, first + 3, [0, target_bias], [0; 2]);
        }
        let expected = [values[start as usize], values[start as usize + 1]];
        for slot in [first + 2, first + 4] {
            run(slot, slot + 1, [bias, target_bias], expected);
        }
        let srv_guard = move_raw(cpu.slot(0), source.gpu(address) + 16, bias + 8, bias);
        // SAFETY: target is still live and provides an aligned GPU address.
        let uav_guard = move_raw(
            cpu.slot(1),
            unsafe { target.GetGPUVirtualAddress() } + 16,
            target_bias + 8,
            target_bias,
        );
        println!(
            "source bias {bias}, target bias {target_bias}: cached SRVs null, public transfer correct, existing layout guard SRV={srv_guard} UAV={uav_guard}"
        );
    }
}

use super::*;
use windows::core::s;

/// What a translated program does through a raw twin (`lower.rs` `twin_bias`, `buffer_op`): the
/// slot's word from the table of strides (`SLOT_TABLE_STRIDES`), its bias (bits 24..27,
/// `leonida_shader::emit::VIEW_BIAS_MASK`) added to the byte offset of the raw load.
const TRANSFER: &str = r#"
#define RS "DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), RootConstants(num32BitConstants=3, b0), SRV(t1)"
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer target : register(u0);
ByteAddressBuffer strides : register(t1);
cbuffer Offsets : register(b0) { uint source_offset; uint target_offset; uint slot; };
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint bias = (strides.Load(slot * 4) >> 24) & 15;
    target.Store2(target_offset, source.Load2(source_offset + bias));
}
"#;

/// Whether a list's own twins are moved ([`list_twin_move`]), on a test's thread until it is
/// dropped.
struct TwinMove(Option<bool>);

impl TwinMove {
    fn set(on: bool) -> Self {
        Self(TEST_LIST_TWIN_MOVE.replace(Some(on)))
    }
}

impl Drop for TwinMove {
    fn drop(&mut self) {
        TEST_LIST_TWIN_MOVE.set(self.0);
    }
}

/// A per-list view at 4, 8 and 12 bytes past a multiple of 16: its raw twin is made from the
/// multiple of 16 before it with the bias in its slot's stride word (`twin_bias`), and a program
/// that adds the bias reads the view's own dwords through it, and zeros past its end. Public
/// views at the same places and an explicit offset read the same.
#[test]
#[ignore = "offscreen descriptor probe requiring a host with raw view twins"]
fn listed_off_alignment_raw_twin_readback() {
    listed_readback(false);
}

/// The same with the twins a list keeps moved to their views (`LEONIDA_LIST_TWIN_MOVE=1`), for
/// a card whose descriptors `move_raw` moves (not run on one: there was none here): the slots'
/// stride words then hold no bias, and a program reads the view's own dwords through the twin
/// with a bias of 0, and zeros past its end. On a card it does not move, the twins keep their
/// bias, as above.
#[test]
#[ignore = "offscreen descriptor probe requiring a host with raw view twins"]
fn listed_twins_moved_readback() {
    listed_readback(true);
}

/// [`listed_off_alignment_raw_twin_readback`], with a list's own twins moved where they can be
/// if `move_twins`.
fn listed_readback(move_twins: bool) {
    let _moved = TwinMove::set(move_twins);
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

    let strides = heap.strides_gpu().expect("the view heap's table of strides");
    let word = |slot: u32| {
        let (_, _, data) = heap.strides.as_ref().expect("the table's mapping");
        // SAFETY: inside the mapping of `SLOT_STRIDES_COUNT` dwords.
        unsafe { (*data as *const u32).add(slot as usize).read_volatile() }
    };
    // (`word_slot`: the title slot whose stride word the program reads its bias from.)
    let run = |srv_slot, uav_slot, word_slot: u32, offsets: [u32; 2], expected: [u32; 2]| {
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
            let constants = [offsets[0], offsets[1], word_slot];
            list.list
                .SetComputeRoot32BitConstants(2, 3, constants.as_ptr().cast(), 0);
            list.list.SetComputeRootShaderResourceView(3, strides);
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
                "slot {srv_slot}, offsets {offsets:?}, bias from slot {word_slot}"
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
        let expected = [values[start as usize], values[start as usize + 1]];
        // The words: R32_UINT (4 bytes, integer) and the twin's bias, made and copied alike; no
        // bias where the twin was moved to its view.
        let moved = word(first) & leonida_shader::emit::VIEW_BIAS_MASK == 0;
        let kept = if moved { 0 } else { bias };
        for slot in [first, first + 1] {
            assert_eq!(
                word(slot),
                4 | leonida_shader::emit::VIEW_INTEGER | kept << leonida_shader::emit::VIEW_BIAS_SHIFT,
                "stride word of slot {slot}"
            );
        }
        // Copied with `copy_from`: no word, no bias.
        assert_eq!(word(first + 2), 0);
        for slot in [first, first + 1] {
            // The view's own two dwords, then nothing past its end.
            run(heap.raw + slot, first + 3, slot, [0, target_bias], expected);
            run(heap.raw + slot, first + 3, slot, [8, target_bias], [0; 2]);
            // Without the bias: where the twin begins, at its view if it was moved, else the 16
            // bytes before the view's place.
            let begins = if moved { expected } else { [values[4], values[5]] };
            run(heap.raw + slot, first + 3, first + 2, [0, target_bias], begins);
        }
        for slot in [first + 2, first + 4] {
            run(slot, slot + 1, first + 2, [bias, target_bias], expected);
        }
        let srv_guard = move_raw(cpu.slot(0), source.gpu(address) + 16, bias + 8, bias);
        // SAFETY: target is still live and provides an aligned GPU address.
        let uav_guard = move_raw(
            cpu.slot(1),
            unsafe { target.GetGPUVirtualAddress() } + 16,
            target_bias + 8,
            target_bias,
        );
        // A list's twin is moved exactly where that is asked for and the card's descriptors can be.
        assert_eq!(moved, move_twins && srv_guard, "bias {bias}: move asked {move_twins}, layout guard {srv_guard}");
        println!(
            "source bias {bias}, target bias {target_bias}: listed twins read right (moved to their views: {moved}), public transfer correct, existing layout guard SRV={srv_guard} UAV={uav_guard}"
        );
    }
}

/// Prints the bytes the driver writes for raw, structured and typed buffer views in a CPU-only
/// slot, for [`move_raw`]'s layout check (which found no raw descriptor it knew on an RX 6800).
#[test]
#[ignore = "prints a host's descriptor bytes; needs a D3D12 device"]
fn dump_buffer_view_descriptor_bytes() {
    const SIZE: u64 = 1 << 16;
    let host = host().expect("an active D3D12 device");
    let cpu = ListViews::new().expect("CPU-only per-recording descriptor storage");
    let (buffer, _mapped) = host.shared_buffer(SIZE).expect("a buffer");
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    println!("buffer GPU address {gpu:#x}, {SIZE} bytes");
    let dump = |what: &str, slot: D3D12_CPU_DESCRIPTOR_HANDLE| {
        let mut bytes = [0u8; 32];
        assert!(crate::host::read_into(slot.ptr as *const u8, &mut bytes), "slot readable");
        let words: Vec<String> = bytes.chunks(4).map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
        println!("{what:44} {}", words.join(" "));
    };
    for (first, count) in [(4u64, 64u32), (8, 64), (4, 65)] {
        let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: count, Flags: D3D12_BUFFER_SRV_FLAG_RAW, ..Default::default() },
            },
        };
        let structured = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: count, StructureByteStride: 4, ..Default::default() },
            },
            ..raw
        };
        let typed = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: DXGI_FORMAT_R32_UINT, Anonymous: structured.Anonymous, ..raw };
        let typed = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: first, NumElements: count, ..Default::default() },
            },
            ..typed
        };
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV { FirstElement: first, NumElements: count, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
            },
        };
        // SAFETY: private CPU-only slots and a live buffer.
        unsafe {
            host.device.CreateShaderResourceView(&buffer, Some(&raw), cpu.slot(0));
            host.device.CreateShaderResourceView(&buffer, Some(&structured), cpu.slot(1));
            host.device.CreateShaderResourceView(&buffer, Some(&typed), cpu.slot(2));
            host.device.CreateUnorderedAccessView(&buffer, None::<&ID3D12Resource>, Some(&uav), cpu.slot(3));
        }
        println!("first dword {first}, {count} dwords: start {:#x}, {} bytes", gpu + first * 4, count * 4);
        dump("raw SRV", cpu.slot(0));
        dump("structured SRV, stride 4", cpu.slot(1));
        dump("typed SRV R32_UINT", cpu.slot(2));
        dump("raw UAV", cpu.slot(3));
        println!(
            "  move_raw would take: SRV {} UAV {}",
            move_raw(cpu.slot(0), gpu + first * 4, count * 4, 4),
            move_raw(cpu.slot(3), gpu + first * 4, count * 4, 4)
        );
    }
}

/// Sub-dword unaligned typed buffer views (`by % 4 != 0`, such as `R16_UINT` at an odd element or
/// `R8_UINT` off 4 bytes) must not keep a misaligned raw twin or record an unaligned bias in
/// `strides[slot]`; dword-aligned views (`by` in `[4, 8, 12]`) keep their biased twins; and
/// `constant_raw_at` clears any prior bias when recycling a dynamic slot.
#[test]
fn sub_dword_views_null_twins_and_recycled_raw_cbv_clears_bias() {
    let _moved = TwinMove::set(false);
    if !twin_bias() {
        return;
    }
    const SIZE: u64 = 4096;
    let Some(host) = host() else { return };
    let mut heap = HostHeap::new(false, 4).expect("a host view heap");
    if heap.raw == 0 {
        // Portable hosts (1,000,000-descriptor cap) still have room inside this test's small heap
        // to exercise the exact twin-slot and stride-word machinery.
        heap.raw = 64;
        heap.twins = (0..32)
            .map(|_| std::sync::atomic::AtomicBool::new(false))
            .collect();
    }
    let first = heap.dynamic(8).expect("dynamic descriptor slots");
    assert!((first + 8) <= heap.twins.len() as u32);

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
    let values: [u32; 16] = std::array::from_fn(|i| 0x4567_8000 + i as u32);
    // SAFETY: live mapped buffer of SIZE bytes.
    unsafe {
        let mut data = std::ptr::null_mut();
        source.buffer.Map(0, None, Some(&mut data)).expect("map source");
        data.cast::<[u32; 16]>().write(values);
        source.buffer.Unmap(0, None);
    }

    let word = |h: &HostHeap, slot: u32| {
        let (_, _, data) = h.strides.as_ref().expect("stride table mapping");
        // SAFETY: slot is within `SLOT_STRIDES_COUNT`.
        unsafe { (*data as *const u32).add(slot as usize).read_volatile() }
    };

    let code = crate::host::compile(TRANSFER, s!("main"), s!("cs_5_1")).expect("transfer shader");
    // SAFETY: shader blob contains matching root signature.
    let (root, pipeline): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
        let root = host.device.CreateRootSignature(0, &code).expect("root signature");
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
            .expect("compute pipeline");
        (root, pipeline)
    };
    let strides_gpu = heap.strides_gpu().expect("strides GPU address");
    let cpu = ListViews::new().expect("CPU descriptor staging");
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: 16,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: private CPU slot and live target buffer.
    unsafe {
        host.device.CreateUnorderedAccessView(&target, None::<&ID3D12Resource>, Some(&uav_desc), cpu.slot(0));
    }
    let out_uav_slot = first + 7;
    heap.copy_from(out_uav_slot, cpu.slot(0));

    let read_twin = |h: &HostHeap, slot: u32| -> [u32; 2] {
        let list = host.new_list().expect("command list");
        // SAFETY: live heap, pipeline, and mapped result buffer.
        unsafe {
            result.cast::<[u32; 4]>().write([0xfeed_face; 4]);
            list.list.SetDescriptorHeaps(&[Some(h.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pipeline);
            list.list.SetComputeRootDescriptorTable(0, h.gpu_handle(h.raw + slot));
            list.list.SetComputeRootDescriptorTable(1, h.gpu_handle(out_uav_slot));
            let constants = [0u32, 0u32, slot];
            list.list.SetComputeRoot32BitConstants(2, 3, constants.as_ptr().cast(), 0);
            list.list.SetComputeRootShaderResourceView(3, strides_gpu);
            list.list.Dispatch(1, 1, 1);
            list.close();
            host.execute(&[&list]);
            result.cast::<[u32; 2]>().read_volatile()
        }
    };

    let resource = [1, 0, 0, 0, SIZE as u32, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
    let mut recording = 1000u64;
    let make_via_listed = |recording: &mut u64, view: View| {
        let mut rec = [0u32; 8];
        crate::descriptor::record(rec.as_mut_ptr() as u64, view);
        *recording += 1;
        assert!(heap.make_listed(*recording, [rec[0], rec[1], rec[2]], first).is_some());
        flush_listed();
    };
    // 1. Sub-dword unaligned R16_UINT (format 57, 2 bytes) at odd FirstElement (9 -> byte 18, by = 2;
    //    11 -> byte 22, by = 6; 13 -> byte 26, by = 10; 15 -> byte 30, by = 14) and R8_UINT (format 62,
    //    1 byte) at FirstElement 17 (by = 1) and 19 (by = 3), both SRV and UAV.
    for (format, elem_idx, by) in [(57u32, 9u32, 2u32), (57, 11, 6), (57, 13, 10), (57, 15, 14), (62, 17, 1), (62, 19, 3)] {
        for unordered in [false, true] {
            let mut desc = [0u32; 16];
            if unordered {
                desc[..10].copy_from_slice(&[format, 1, elem_idx, 0, 8, 0, 0, 0, 0, 0]);
            } else {
                desc[..10].copy_from_slice(&[format, 1, 5768, 0, elem_idx, 0, 8, 0, 0, 0]);
            }
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            make_via_listed(&mut recording, View::Placed(unordered, resource, desc));
            let bias_bits = (word(&heap, first) & leonida_shader::emit::VIEW_BIAS_MASK)
                >> leonida_shader::emit::VIEW_BIAS_SHIFT;
            assert_eq!(
                bias_bits, 0,
                "non-dword-aligned view (format {format}, by={by}, uav={unordered}) must not record an unaligned bias"
            );
            if !unordered {
                assert_eq!(
                    read_twin(&heap, first),
                    [0, 0],
                    "non-dword-aligned SRV twin (by={by}) must be null, not reading misaligned pre-view bytes"
                );
            }
        }
    }

    // 2. Dword-aligned unaligned R32_UINT (format 42, 4 bytes) at FirstElement = 6 (byte 24, by = 8)
    //    keeps its biased twin and reads [values[6], values[7]], then `constant_raw_at` on the same
    //    slot clears the bias bits to 0.
    let mut aligned8 = [0u32; 16];
    aligned8[..10].copy_from_slice(&[42, 1, 5768, 0, 6, 0, 2, 0, 0, 0]);
    (aligned8[10], aligned8[11]) = (address as u32, (address >> 32) as u32);
    make_via_listed(&mut recording, View::Placed(false, resource, aligned8));
    let bias_bits = (word(&heap, first) & leonida_shader::emit::VIEW_BIAS_MASK)
        >> leonida_shader::emit::VIEW_BIAS_SHIFT;
    assert_eq!(bias_bits, 8, "8-byte-offset R32_UINT view must record bias=8");
    assert_eq!(read_twin(&heap, first), [values[6], values[7]]);

    // Recycle `first` with `constant_raw_at` on a 256-byte-aligned address inside `source.buffer`.
    let gpu_base = source.gpu(address);
    assert!(
        heap.constant_raw_at(first, &source.buffer, gpu_base + 256, 256),
        "constant_raw_at should succeed on 16-byte-aligned GPU address"
    );
    let recycled_bias = (word(&heap, first) & leonida_shader::emit::VIEW_BIAS_MASK)
        >> leonida_shader::emit::VIEW_BIAS_SHIFT;
    assert_eq!(
        recycled_bias, 0,
        "constant_raw_at must clear stale twin bias when recycling a dynamic slot"
    );
}

/// With `LEONIDA_LIST_TWIN_MOVE=1` a raw twin in a slot a list keeps its views in is moved to
/// where its view begins, as one in the slot beside the heaps is: the programs add no bias, and
/// one off its dwords is no null view. Without it, and in a slot that is not the thread's own,
/// it stays where it was made, with its bias.
#[test]
fn a_twin_in_a_lists_own_slot_is_moved_to_its_view() {
    if !twin_bias() {
        return;
    }
    // What a card whose descriptors can be moved holds for a raw buffer view (`move_raw`): its
    // address, its bytes, then words that are not looked at. Made up, in memory that stands
    // for the slots: no card is asked.
    const START: u64 = 0x12_3456_7000;
    const BYTES: u32 = 400;
    let made = [START as u32, (START >> 32) as u32, BYTES, 0x1234_abcd, 5, 6, 7, 8];
    let mut slots = [made; 2];
    let first = slots.as_mut_ptr();
    let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: first.wrapping_add(i) as usize };
    // SAFETY: a slot of `slots`, which lives to the end of the test and is read through `first` alone.
    let read = |i: usize| unsafe { first.add(i).read() };
    // SAFETY: as above.
    let reset = |i: usize| unsafe { first.add(i).write(made) };
    let moved = |by: u32| {
        let to = START + u64::from(by);
        [to as u32, (to >> 32) as u32, BYTES - by, 0x1234_abcd, 5, 6, 7, 8]
    };
    let _ = take_twin_bias();
    // The first of the two is a list's; the second is no slot of the thread's.
    let was = LIST_SLOTS.replace((at(0).ptr, at(1).ptr));
    {
        let _on = TwinMove::set(true);
        for by in [8u32, 2, 15] {
            reset(0);
            settle_twin(at(0), START, BYTES, by);
            assert_eq!(take_twin_bias(), 0, "moved by {by}: nothing for the programs to add");
            assert_eq!(read(0), moved(by), "moved by {by}");
        }
        // Not the descriptor it is taken for (another size): not moved, kept with its bias.
        reset(0);
        settle_twin(at(0), START, BYTES + 4, 8);
        assert_eq!((take_twin_bias(), read(0)), (8, made));
        // No slot of the thread's own.
        settle_twin(at(1), START, BYTES, 8);
        assert_eq!((take_twin_bias(), read(1)), (8, made));
    }
    {
        let _off = TwinMove::set(false);
        settle_twin(at(0), START, BYTES, 8);
        assert_eq!((take_twin_bias(), read(0)), (8, made), "without LEONIDA_LIST_TWIN_MOVE=1: as before");
    }
    LIST_SLOTS.set(was);
}

/// Calling [`HostHeap::make_listed`] on a fresh thread populates [`LIST_SLOTS`] with that
/// thread's real [`ListViews`] descriptor range, and [`own_slot`] recognizes every slot inside
/// that range (and rejects handles outside it) when `LEONIDA_LIST_TWIN_MOVE=1`.
#[test]
fn make_listed_populates_thread_list_slots_for_own_slot() {
    let Some(host) = host() else {
        return; // no host D3D12 device
    };
    std::thread::spawn(move || {
        assert_eq!(LIST_SLOTS.get(), (0, 0), "fresh thread starts with empty LIST_SLOTS");
        let heap = HostHeap::new(false, 4).expect("host view heap");
        let first = heap.dynamic(2).expect("dynamic slots");
        const SIZE: u64 = 4096;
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
        let _source = crate::shadow::find(address, SIZE).expect("registered buffer shadow");
        let _ = &host.device;

        let resource = [1, 0, 0, 0, SIZE as u32, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&[42, 1, 5768, 0, 6, 0, 2, 0, 0, 0]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        let mut rec = [0u32; 8];
        crate::descriptor::record(rec.as_mut_ptr() as u64, View::Placed(false, resource, desc));
        assert!(
            heap.make_listed(1, [rec[0], rec[1], rec[2]], first).is_some(),
            "make_listed must succeed on a real placed buffer view"
        );
        flush_listed();

        let (from, to) = LIST_SLOTS.get();
        let expected = LIST_VIEWS.with(|views| {
            let views = views.borrow();
            let v = views.as_ref().expect("LIST_VIEWS initialized by make_listed");
            (v.start, v.start + ListViews::SLOTS as usize * v.step, v.step)
        });
        assert_ne!(from, 0);
        assert_eq!((from, to), (expected.0, expected.1));
        let step = expected.2;

        {
            let _off = TwinMove::set(false);
            assert_eq!(own_slot(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: from }), None);
            assert_eq!(own_slot(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: to - step }), None);
        }
        {
            let _on = TwinMove::set(true);
            assert_eq!(own_slot(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: from }), Some(true));
            assert_eq!(own_slot(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: from + step }), Some(true));
            assert_eq!(own_slot(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: to - step }), Some(true));
            assert_eq!(own_slot(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: from.wrapping_sub(step) }), None);
            assert_eq!(own_slot(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: to }), None);
            if let Some(staging) = staged(false, 1) {
                assert_eq!(own_slot(staging), Some(false));
            }
        }
    })
    .join()
    .expect("LIST_SLOTS worker thread");
}

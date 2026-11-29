//! End-to-end GPU verification of Title Quirk contracts #5–#8 (§3.10).

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use vk_backend::QueueRole;
use vk_cmd_ir::{
    CommandListType, CommandRecorder, GpuVa, PipelineBindPoint, RenderTargetView, ResourceId,
};
use vk_hle_bridge::{VulkanRuntimeHost, synthetic_rdna2_store_lanes_kernel};
use vk_memory::{
    AddressSpace, AddressSpaceConfig, MAP_FLAG_IS_MEM_MAPPED, SectionView,
    TextureShape as MemTexShape, VirtualPageProtectOps, WritePolicy, make_synthetic_texture_key,
};
use vk_pipelines::CompilePriority;
use vk_scheduler::WaitSet;
use vk_textures::{
    GpuTexture, GpuTextureCreateInfo, SlotChange, StreamManager, SurfaceDimension,
    TextureOwnership, TextureRegistration, TextureRegistry, TsharpBindDecision, TsharpSlotRequest,
    readback_mip, tsharp_index_word, upload_linear_mip,
};

fn mem_shape(w: u32, h: u32, mips: u8) -> MemTexShape {
    MemTexShape {
        width: w,
        height: h,
        samples: 1,
        mip_levels: mips,
        array_layers: 1,
    }
}

/// Runs Title Quirk contracts #5–#8 against a live `VulkanRuntimeHost`.
pub fn run_quirks_5_to_8(host: &VulkanRuntimeHost) {
    verify_quirk5_truncated_tsharp_canonicalization_and_pending_stream_refill(host);
    verify_quirk6_live_rt_vs_stale_incompatible_rt_eviction(host);
    verify_quirk7_sequential_va_replacement_and_out_of_order_release(host);
    verify_quirk8_undeclared_bda_writeback_and_cpu_wins_merge(host);
}

fn verify_quirk5_truncated_tsharp_canonicalization_and_pending_stream_refill(
    host: &VulkanRuntimeHost,
) {
    let xmem_base = 0x0000_2300_0000_0000u64;
    let mut reg = TextureRegistry::new(xmem_base);
    let mut stream = StreamManager::new();

    let low32 = 0x0012_3400u32;
    let synth = make_synthetic_texture_key(low32).expect("synthetic key");
    let expected_shape = mem_shape(16, 16, 2);
    let wrong_shape = mem_shape(32, 16, 2);

    let (tex_id, _) = reg.register(TextureRegistration {
        resource_id: ResourceId(1501),
        guest_va: synth,
        other_view_va: None,
        active_span: (synth, synth + 65536),
        gpu_owned_span: None,
        in_known_heap: true,
        dxgi_format: 28,
        shape: expected_shape,
        total_mips: 2,
        initial_uploaded_mip_mask: 0,
        pending_stream: true,
        ownership: TextureOwnership::TitleCpu,
        allow_depth_stencil: false,
        allow_render_target: false,
        allow_uav: false,
        is_live_gpu_target: false,
    });

    let high_patterns = [0x00u64, 0x7fu64, 0x10u64, xmem_base >> 40];
    for (idx, &high) in high_patterns.iter().enumerate() {
        let trunc = (high << 40) | u64::from(low32);
        assert!(reg.resolve_tsharp_key(trunc, None, wrong_shape).is_none());
        let decision = stream
            .evaluate_tsharp_slot(
                &reg,
                TsharpSlotRequest {
                    slot_va: 0x1000_0000 + (idx as u64) * 32,
                    raw_addr: trunc,
                    other_view_addr: None,
                    view_first_mip: 0,
                    view_mip_count: 2,
                    tsharp_min_lod: 0.0,
                    expected_shape,
                    descriptor_kind: 1,
                },
                |_, _| Some(123),
            )
            .expect("evaluate pending_stream slot");
        assert_eq!(
            decision,
            TsharpBindDecision::Waiting {
                fallback_dword6: 0,
                canonical_key: synth,
            },
            "Quirk #5 pending_stream must emit fallback dword6=0 and track slot"
        );
    }

    let bad_slot_va = 0x1000_0800u64;
    let bad_dec = stream
        .evaluate_tsharp_slot(
            &reg,
            TsharpSlotRequest {
                slot_va: bad_slot_va,
                raw_addr: (0x7fu64 << 40) | u64::from(low32),
                other_view_addr: None,
                view_first_mip: 0,
                view_mip_count: 2,
                tsharp_min_lod: 0.0,
                expected_shape: wrong_shape,
                descriptor_kind: 1,
            },
            |_, _| Some(123),
        )
        .expect("evaluate wrong-shape slot");
    assert!(matches!(
        bad_dec,
        TsharpBindDecision::Waiting {
            fallback_dword6: 0,
            ..
        }
    ));

    let mut gpu_tex = GpuTexture::new(
        Arc::clone(host.device()),
        &GpuTextureCreateInfo {
            dimension: SurfaceDimension::Tex2d,
            width: 16,
            height: 16,
            depth_or_layers: 1,
            mip_levels: 2,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            mutable_formats: Default::default(),
            usage: vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            aspect_mask: vk::ImageAspectFlags::COLOR,
            allow_host_image_copy: false,
        },
    )
    .expect("create Quirk #5 GpuTexture");

    let mip0_bytes: Vec<u8> = (0..(16 * 16 * 4))
        .map(|i| ((i * 7 + 19) & 0xFF) as u8)
        .collect();
    let mip1_bytes: Vec<u8> = (0..(8 * 8 * 4))
        .map(|i| ((i * 13 + 3) & 0xFF) as u8)
        .collect();
    let sched = host.scheduler_handle();
    upload_linear_mip(
        host.device(),
        &sched,
        &mut gpu_tex,
        0,
        0,
        &mip0_bytes,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )
    .expect("upload mip 0");
    upload_linear_mip(
        host.device(),
        &sched,
        &mut gpu_tex,
        1,
        0,
        &mip1_bytes,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )
    .expect("upload mip 1");

    let patches = stream
        .publish_streamed_texture(&mut reg, tex_id, 0b11, |id, _, _| {
            assert_eq!(id, tex_id);
            Some(123)
        })
        .expect("publish_streamed_texture");
    assert_eq!(
        patches.len(),
        4,
        "Quirk #5 must refill all 4 matching truncated T# slots (and reject mismatched shape)"
    );
    for p in &patches {
        assert_ne!(p.slot_va, bad_slot_va);
        assert_eq!(p.bindless_index, 123);
        assert_eq!(p.new_dword6, tsharp_index_word(123, 1));
    }
    assert_eq!(stream.waiting_slot_count(), 1);

    let rb_mip0 = readback_mip(host.device(), &sched, &mut gpu_tex, 0, 0, mip0_bytes.len())
        .expect("readback Quirk #5 mip0");
    assert_eq!(rb_mip0, mip0_bytes);
    let rb_mip1 = readback_mip(host.device(), &sched, &mut gpu_tex, 1, 0, mip1_bytes.len())
        .expect("readback Quirk #5 mip1");
    assert_eq!(rb_mip1, mip1_bytes);
}

fn verify_quirk6_live_rt_vs_stale_incompatible_rt_eviction(host: &VulkanRuntimeHost) {
    let mut reg = TextureRegistry::new(vk_memory::VA_XMEM_START);
    let va = 0x8_0040_0000u64;
    let shape = mem_shape(16, 16, 1);

    let (cpu_id, _) = reg.register(TextureRegistration {
        resource_id: ResourceId(1601),
        guest_va: va,
        other_view_va: None,
        active_span: (va, va + 65536),
        gpu_owned_span: None,
        in_known_heap: true,
        dxgi_format: 28,
        shape,
        total_mips: 1,
        initial_uploaded_mip_mask: 1,
        pending_stream: false,
        ownership: TextureOwnership::TitleCpu,
        allow_depth_stencil: false,
        allow_render_target: false,
        allow_uav: false,
        is_live_gpu_target: false,
    });

    let rt_res_id = ResourceId(1602);
    host.submitter()
        .create_render_target_texture(rt_res_id, 16, 16, vk::Format::R8G8B8A8_UNORM, 28)
        .expect("create Quirk #6 live RT");
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.clear_render_target(
        RenderTargetView {
            resource: rt_res_id,
            base_va: GpuVa(va),
            dxgi_format: 28,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        },
        [0.25, 0.5, 0.75, 1.0],
        &[],
    )
    .unwrap();
    let list = rec.close().expect("close q6 clear");
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
        .expect("submit q6 clear");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    let (live_rt_id, _) = reg.register(TextureRegistration {
        resource_id: rt_res_id,
        guest_va: va,
        other_view_va: None,
        active_span: (va, va + 65536),
        gpu_owned_span: Some((va, va + 65536)),
        in_known_heap: true,
        dxgi_format: 28,
        shape,
        total_mips: 1,
        initial_uploaded_mip_mask: 1,
        pending_stream: false,
        ownership: TextureOwnership::GpuOwned,
        allow_depth_stencil: false,
        allow_render_target: true,
        allow_uav: false,
        is_live_gpu_target: true,
    });
    assert_eq!(reg.get(cpu_id).unwrap().suspended_by, Some(live_rt_id));
    assert_eq!(
        reg.resolve_tsharp_key(va, None, shape).unwrap().texture_id,
        live_rt_id
    );
    assert!(
        reg.evict_incompatible_gpu_owned_at_base(va, (va, va + 65536), mem_shape(64, 64, 1))
            .is_empty()
    );
    assert_eq!(
        reg.release_resource(va, rt_res_id),
        Some(SlotChange::CpuTextureRestored {
            guest_va: va,
            restored_id: cpu_id,
        })
    );
    assert_eq!(reg.get(cpu_id).unwrap().suspended_by, None);

    let (stale_rt_id, _) = reg.register(TextureRegistration {
        resource_id: ResourceId(1603),
        guest_va: va,
        other_view_va: None,
        active_span: (va, va + 65536),
        gpu_owned_span: Some((va, va + 65536)),
        in_known_heap: false,
        dxgi_format: 28,
        shape: mem_shape(512, 512, 1),
        total_mips: 1,
        initial_uploaded_mip_mask: 1,
        pending_stream: false,
        ownership: TextureOwnership::GpuOwned,
        allow_depth_stencil: false,
        allow_render_target: true,
        allow_uav: false,
        is_live_gpu_target: false,
    });
    assert_eq!(reg.get(cpu_id).unwrap().suspended_by, Some(stale_rt_id));
    assert_eq!(
        reg.evict_incompatible_gpu_owned_at_base(va, (va, va + 65536), shape),
        vec![stale_rt_id]
    );
    assert_eq!(reg.get(cpu_id).unwrap().suspended_by, None);
}

fn verify_quirk7_sequential_va_replacement_and_out_of_order_release(host: &VulkanRuntimeHost) {
    let mut reg = TextureRegistry::new(vk_memory::VA_XMEM_START);
    let va = 0x8_0080_0000u64;
    let shape = mem_shape(32, 32, 1);

    let (_id_a, _) = reg.register(TextureRegistration {
        resource_id: ResourceId(1701),
        guest_va: va,
        other_view_va: None,
        active_span: (va, va + 65536),
        gpu_owned_span: Some((va, va + 65536)),
        in_known_heap: true,
        dxgi_format: 28,
        shape,
        total_mips: 1,
        initial_uploaded_mip_mask: 1,
        pending_stream: false,
        ownership: TextureOwnership::GpuOwned,
        allow_depth_stencil: false,
        allow_render_target: true,
        allow_uav: false,
        is_live_gpu_target: true,
    });
    let (id_b, _) = reg.register(TextureRegistration {
        resource_id: ResourceId(1702),
        guest_va: va,
        other_view_va: None,
        active_span: (va, va + 65536),
        gpu_owned_span: Some((va, va + 65536)),
        in_known_heap: true,
        dxgi_format: 28,
        shape,
        total_mips: 1,
        initial_uploaded_mip_mask: 1,
        pending_stream: false,
        ownership: TextureOwnership::GpuOwned,
        allow_depth_stencil: false,
        allow_render_target: true,
        allow_uav: false,
        is_live_gpu_target: true,
    });
    host.submitter()
        .create_render_target_texture(ResourceId(1702), 32, 32, vk::Format::R8G8B8A8_UNORM, 28)
        .expect("create Quirk #7 replacement RT");

    assert!(reg.release_resource(va, ResourceId(1701)).is_none());
    assert_eq!(
        reg.resolve_tsharp_key(va, None, shape).unwrap().texture_id,
        id_b
    );
    assert_eq!(
        reg.release_resource(va, ResourceId(1702)),
        Some(SlotChange::TextureRemoved {
            guest_va: va,
            removed_id: id_b,
        })
    );
    assert!(reg.resolve_tsharp_key(va, None, shape).is_none());
}

fn verify_quirk8_undeclared_bda_writeback_and_cpu_wins_merge(host: &VulkanRuntimeHost) {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space = AddressSpace::try_new(
        AddressSpaceConfig {
            max_frames: 64,
            piece_hash_lru_cap_bytes: 1024 * 1024,
            snapshot_ring_bytes: 1024 * 1024,
            ..Default::default()
        },
        os,
    )
    .expect("AddressSpace::try_new");

    let va = 0x2_0020_0000u64;
    let sec = SectionView::try_new_zeroed().expect("mixed page sec");
    let handle = space
        .allocate_physical_frame(Some(Arc::clone(&sec)), true, WritePolicy::GpuPreferred)
        .expect("alloc mixed frame");
    space
        .map_va(va, handle, 1, MAP_FLAG_IS_MEM_MAPPED)
        .expect("map mixed frame");
    space
        .install_mixed_page_baseline(handle)
        .expect("install mixed baseline");
    let lease = space.capture_lease(va).expect("capture mixed lease");

    let gpu_buf_id = ResourceId(1801);
    let gpu_bind = host
        .submitter()
        .create_host_bda_buffer(gpu_buf_id, 256, GpuVa(0x1800_0000))
        .expect("q8 BDA buffer");
    let (store_pso, _) = host
        .compile_online_rdna2_compute(
            "w4_q8_undeclared_bda",
            synthetic_rdna2_store_lanes_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile q8 kernel");
    let gpu_base: u32 = 0x5555_0000;
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_compute_pipeline(store_pso).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[
            gpu_bind.device_address as u32,
            (gpu_bind.device_address >> 32) as u32,
            gpu_base,
        ],
    )
    .unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    let list = rec.close().expect("close q8 list");
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
        .expect("submit q8");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    let gpu_written_0_16 = host
        .submitter()
        .read_buffer_bytes(gpu_buf_id, 0, 16)
        .expect("readback q8 GPU write");
    let cpu_neighbor = [0xCCu8; 16];
    sec.write_bytes(64, &cpu_neighbor).unwrap();

    assert!(
        space
            .mirror_gpu_write_and_patch_baseline(lease, 0, &gpu_written_0_16)
            .expect("mirror passive GPU writeback")
    );
    let mut sec_gpu_check = [0u8; 16];
    sec.read_bytes(0, &mut sec_gpu_check).unwrap();
    assert_eq!(
        sec_gpu_check.as_slice(),
        gpu_written_0_16.as_slice(),
        "Quirk #8 passive GPU writeback must mirror bytes into SectionView"
    );
    space.dirty_bitset().set(handle.id);

    let c1 = space.submit_credits().acquire().expect("credit 1");
    let snap1 = space
        .capture_submission_snapshot(c1)
        .expect("capture snap1");
    assert_eq!(snap1.delta.spans.len(), 1);
    assert_eq!(snap1.delta.spans[0].page_offset, 64);
    assert_eq!(snap1.delta.spans[0].len, 16);
    assert_eq!(snap1.delta.payload.as_slice(), &cpu_neighbor);
    drop(snap1);

    let cpu_wins_word: u32 = 0xDEAD_BEEF;
    sec.write_bytes(0, &cpu_wins_word.to_le_bytes()).unwrap();
    space.dirty_bitset().set(handle.id);

    let c2 = space.submit_credits().acquire().expect("credit 2");
    let snap2 = space
        .capture_submission_snapshot(c2)
        .expect("capture snap2");
    assert_eq!(snap2.delta.spans.len(), 1);
    assert_eq!(snap2.delta.spans[0].page_offset, 0);
    assert_eq!(snap2.delta.spans[0].len, 4);
    assert_eq!(snap2.delta.payload.as_slice(), &cpu_wins_word.to_le_bytes());

    host.submitter()
        .write_buffer_bytes(gpu_buf_id, 0, snap2.delta.payload.as_slice())
        .expect("apply CPU-wins delta to GPU buffer");
    drop(snap2);

    let final_16 = host
        .submitter()
        .read_buffer_bytes(gpu_buf_id, 0, 16)
        .expect("readback q8 final");
    assert_eq!(
        u32::from_le_bytes(final_16[0..4].try_into().unwrap()),
        cpu_wins_word,
        "Quirk #8 CPU-wins word 0 mismatch"
    );
    for i in 1..4u32 {
        let got = u32::from_le_bytes(final_16[(i as usize) * 4..][..4].try_into().unwrap());
        assert_eq!(got, gpu_base + i, "Quirk #8 preserved GPU word {i} mismatch");
    }
}

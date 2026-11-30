//! Wave 8B VVL + SyncVal stress test for unserialized concurrent multi-queue
//! [`LiveVulkanSubmitter`] recording (`Direct`, `AsyncCompute`, and `AsyncCopy` recording and
//! submitting in parallel under shared `ReplayPipelines` + `RwLock::read()` resource table +
//! per-queue `ImageLayoutOverlay`).

use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

use ash::vk;
use vk_backend::{QueueRole, ValidationMode};
use vk_cmd_ir::{
    CommandListType, CommandRecorder, GpuVa, PipelineBindPoint, RenderTargetView, ResourceId,
};
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost, synthetic_rdna2_store_lanes_kernel};
use vk_pipelines::CompilePriority;
use vk_scheduler::WaitSet;

#[test]
fn concurrent_direct_async_compute_async_copy_recording_exact_readback_zero_vvl() {
    let cfg = RuntimeConfig {
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        ..RuntimeConfig::default()
    };
    let host = Arc::new(VulkanRuntimeHost::new_headless(cfg).expect("boot VulkanRuntimeHost"));
    let submitter = Arc::clone(host.submitter());

    // Compile one RDNA2 compute kernel (`out[lane] = lane + 0x1337`) for AsyncCompute dispatches.
    let (compute_pso_id, _pso) = host
        .compile_online_rdna2_compute(
            "wave8b_parallel_store_lanes",
            synthetic_rdna2_store_lanes_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile synthetic RDNA2 compute kernel");

    // 1. Direct queue resources: render target + copy src/dst buffers.
    let direct_rt_id = ResourceId(10_001);
    submitter
        .create_render_target_texture(
            direct_rt_id,
            64,
            64,
            vk::Format::R8G8B8A8_UNORM,
            28, // DXGI_FORMAT_R8G8B8A8_UNORM
        )
        .expect("create Direct RT");
    let direct_src_id = ResourceId(10_002);
    let direct_dst_id = ResourceId(10_003);
    let direct_src = submitter
        .create_host_bda_buffer(direct_src_id, 256, GpuVa(0x1_0000_0000))
        .expect("create direct src");
    let direct_dst = submitter
        .create_host_bda_buffer(direct_dst_id, 256, GpuVa(0x1_0001_0000))
        .expect("create direct dst");
    let direct_pattern: Vec<u8> = (0..256).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
    submitter
        .write_buffer_bytes(direct_src_id, 0, &direct_pattern)
        .expect("seed direct src");

    // 2. AsyncCompute queue resources: 64-lane u32 output buffer (256 bytes).
    let compute_out_id = ResourceId(20_001);
    let compute_out = submitter
        .create_host_bda_buffer(compute_out_id, 256, GpuVa(0x2_0000_0000))
        .expect("create compute output");
    submitter
        .write_buffer_bytes(compute_out_id, 0, &[0u8; 256])
        .expect("zero compute output");

    // 3. AsyncCopy queue resources: 512-byte src/dst buffers.
    let copy_src_id = ResourceId(30_001);
    let copy_dst_id = ResourceId(30_002);
    let copy_src = submitter
        .create_host_bda_buffer(copy_src_id, 512, GpuVa(0x3_0000_0000))
        .expect("create copy src");
    let copy_dst = submitter
        .create_host_bda_buffer(copy_dst_id, 512, GpuVa(0x3_0001_0000))
        .expect("create copy dst");
    let copy_pattern: Vec<u8> = (0..512).map(|i| ((i * 13 + 91) & 0xFF) as u8).collect();
    submitter
        .write_buffer_bytes(copy_src_id, 0, &copy_pattern)
        .expect("seed copy src");

    // Pre-build immutable `RecordedCommandList`s for each queue role.
    let direct_list = {
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.clear_render_target(
            RenderTargetView {
                resource: direct_rt_id,
                base_va: GpuVa::NULL,
                dxgi_format: 28,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            },
            [0.25, 0.5, 0.75, 1.0],
            &[],
        )
        .expect("record clear_render_target");
        rec.copy_buffer_region(direct_dst.guest_va, direct_src.guest_va, 256)
            .expect("record direct copy");
        Arc::new(rec.close().expect("close direct list"))
    };

    let compute_list = {
        let mut rec = CommandRecorder::new(CommandListType::Compute);
        rec.set_compute_pipeline(compute_pso_id)
            .expect("record set_compute_pipeline");
        let va = submitter.shader_va_for_bda(compute_out.device_address);
        let lo = va as u32;
        let hi = (va >> 32) as u32;
        rec.set_root_data(PipelineBindPoint::Compute, 0, &[lo, hi, 0x1337])
            .expect("record set_root_data");
        rec.dispatch(1, 1, 1).expect("record dispatch");
        Arc::new(rec.close().expect("close compute list"))
    };

    let copy_list = {
        let mut rec = CommandRecorder::new(CommandListType::Copy);
        rec.copy_buffer_region(copy_dst.guest_va, copy_src.guest_va, 512)
            .expect("record copy");
        Arc::new(rec.close().expect("close copy list"))
    };

    const ROUNDS: usize = 20;
    let barrier = Arc::new(Barrier::new(4));

    let sub_direct = Arc::clone(&submitter);
    let b_direct = Arc::clone(&barrier);
    let list_direct = Arc::clone(&direct_list);
    let t_direct = thread::spawn(move || {
        b_direct.wait();
        for _ in 0..ROUNDS {
            let outcomes = sub_direct
                .submit_recorded_list(QueueRole::Direct, Arc::clone(&list_direct), WaitSet::new(), &[])
                .expect("Direct submit");
            assert_eq!(outcomes.len(), 1);
            assert!(outcomes[0].replay_stats.clears >= 1);
            assert!(outcomes[0].replay_stats.copies >= 1);
        }
    });

    let sub_compute = Arc::clone(&submitter);
    let b_compute = Arc::clone(&barrier);
    let list_compute = Arc::clone(&compute_list);
    let t_compute = thread::spawn(move || {
        b_compute.wait();
        for _ in 0..ROUNDS {
            let outcomes = sub_compute
                .submit_recorded_list(
                    QueueRole::AsyncCompute,
                    Arc::clone(&list_compute),
                    WaitSet::new(),
                    &[],
                )
                .expect("AsyncCompute submit");
            assert_eq!(outcomes.len(), 1);
            assert_eq!(outcomes[0].replay_stats.dispatches, 1);
        }
    });

    let sub_copy = Arc::clone(&submitter);
    let b_copy = Arc::clone(&barrier);
    let list_copy = Arc::clone(&copy_list);
    let t_copy = thread::spawn(move || {
        b_copy.wait();
        for _ in 0..ROUNDS {
            let outcomes = sub_copy
                .submit_recorded_list(QueueRole::AsyncCopy, Arc::clone(&list_copy), WaitSet::new(), &[])
                .expect("AsyncCopy submit");
            assert_eq!(outcomes.len(), 1);
            assert_eq!(outcomes[0].replay_stats.copies, 1);
        }
    });

    // 4th thread stresses concurrent resource lookup + transient buffer creation/retirement
    // while Direct + AsyncCompute + AsyncCopy record concurrently under shared `resources.read()`.
    let sub_churn = Arc::clone(&submitter);
    let b_churn = Arc::clone(&barrier);
    let t_churn = thread::spawn(move || {
        b_churn.wait();
        for i in 0..ROUNDS {
            assert!(sub_churn.lookup_buffer_binding(compute_out_id).is_some());
            assert!(sub_churn.lookup_image_binding(direct_rt_id).is_some());
            let tmp_id = ResourceId(90_000 + i as u64);
            let _ = sub_churn
                .create_host_bda_buffer(tmp_id, 64, GpuVa(0x9_0000_0000 + (i as u64) * 256))
                .expect("create transient buffer");
            let _ = sub_churn.reclaim_retired();
        }
    });

    t_direct.join().expect("Direct thread panicked");
    t_compute.join().expect("AsyncCompute thread panicked");
    t_copy.join().expect("AsyncCopy thread panicked");
    t_churn.join().expect("Churn thread panicked");

    assert!(
        host.wait_idle(Duration::from_secs(10)).expect("wait_idle"),
        "GPU did not go idle within timeout"
    );

    // Verify exact GPU readback on all 3 queues.
    let direct_readback = submitter
        .read_buffer_bytes(direct_dst_id, 0, 256)
        .expect("read direct dst");
    assert_eq!(direct_readback, direct_pattern, "Direct copy readback mismatch");

    let compute_readback = submitter
        .read_buffer_bytes(compute_out_id, 0, 256)
        .expect("read compute out");
    for lane in 0..32u32 {
        let off = (lane as usize) * 4;
        let got = u32::from_le_bytes(compute_readback[off..off + 4].try_into().unwrap());
        assert_eq!(
            got,
            lane + 0x1337,
            "AsyncCompute RDNA2 lane {lane} mismatch"
        );
    }

    let copy_readback = submitter
        .read_buffer_bytes(copy_dst_id, 0, 512)
        .expect("read copy dst");
    assert_eq!(copy_readback, copy_pattern, "AsyncCopy readback mismatch");

    assert_eq!(
        submitter.total_replayed_segments(),
        (ROUNDS * 3) as u64,
        "expected all 3 queues' segments replayed"
    );
    assert_eq!(
        host.validation_error_count(),
        0,
        "VVL/SyncVal errors: {:?}",
        host.validation_errors()
    );
}

//! Live Vulkan 1.3/1.4 + VVL + SyncVal regression tests for Step 2 barrier fixes in `vk-replay`:
//! 1. `ResourceBarrier::EnhancedTexture` with `layout_after == BarrierLayout::Undefined` (D3D12
//!    discard) must NOT emit `newLayout = VK_IMAGE_LAYOUT_UNDEFINED` (`VUID-01198`) and must reset
//!    tracked image layout to `UNDEFINED`.
//! 2. `ResourceBarrier::Uav`, `EnhancedGlobal(ALL_SHADING)`, and `Transition(Buffer)` on
//!    `QueueRole::AsyncCompute`, plus `WriteValueFlags::Immediate` on `QueueRole::AsyncCopy`, must
//!    sanitize graphics/compute stage masks (`VUID-vkCmdPipelineBarrier2-{src,dst}StageMask-09673/09674`).

mod common;

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use vk_backend::{BindlessConfig, PipelineLayoutMode, QueueRole, UnifiedPipelineLayout};
use vk_cmd_ir::{
    BarrierAccess, BarrierLayout, BarrierSync, CommandListType, CommandRecorder, GpuVa,
    ResourceBarrier, ResourceId, ResourceStates, ValueSize, WriteValueFlags,
};
use vk_replay::{ReplayContext, ReplayRecorder, ReplayResourceTable};
use vk_scheduler::SubmitWork;

use common::{LiveTestEnv, TestImage, make_host_bda_buffer};

fn record_and_submit_on_role(
    env: &LiveTestEnv,
    role: QueueRole,
    f: impl FnOnce(vk::CommandBuffer),
) {
    let family = env.device.queues().by_role(role).family_index;
    let raw = env.device.raw();
    let pool_ci = vk::CommandPoolCreateInfo::default()
        .queue_family_index(family)
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: Valid queue family from `VulkanDevice`.
    let pool = unsafe { raw.create_command_pool(&pool_ci, None).expect("pool") };
    let alloc_ci = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: Valid pool.
    let cmd = unsafe { raw.allocate_command_buffers(&alloc_ci).expect("alloc")[0] };
    let begin_ci = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: Fresh command buffer.
    unsafe {
        raw.begin_command_buffer(cmd, &begin_ci).expect("begin");
    }
    f(cmd);
    // SAFETY: Matching `begin_command_buffer`.
    unsafe {
        raw.end_command_buffer(cmd).expect("end");
    }
    let handle = env.scheduler.handle();
    let work = SubmitWork::from_command_buffer(cmd);
    // SAFETY: `cmd` is closed and valid until `wait_ticket` finishes.
    let receipt = unsafe { handle.submit(role, work) }.expect("submit");
    let outcome = receipt.wait().expect("dispatch");
    handle
        .wait_ticket(outcome.ticket, Duration::from_secs(10))
        .expect("wait_ticket");
    // SAFETY: GPU work retired before pool destruction.
    unsafe {
        raw.destroy_command_pool(pool, None);
    }
}

#[test]
fn vvl_enhanced_discard_undefined_and_async_queue_barriers() {
    let env = LiveTestEnv::try_create().expect("Raphael VVL test device available");
    let layout = UnifiedPipelineLayout::new(
        Arc::clone(&env.device),
        BindlessConfig::from_capabilities(env.device.caps()),
        PipelineLayoutMode::Auto,
    )
    .expect("unified layout");
    let mut ctx = ReplayContext::new(Arc::clone(&env.device), layout.tier(), Some(&layout))
        .expect("replay context");
    let mut recorder = ReplayRecorder::new(layout.tier());

    let img = TestImage::new_color(
        Arc::clone(&env.device),
        64,
        64,
        1,
        vk::SampleCountFlags::TYPE_1,
    );
    let (mut buf, buf_binding) = make_host_bda_buffer(Arc::clone(&env.device), 256, 0x20_0000);
    buf.write_bytes(0, &[0u8; 64]).expect("init buf");

    let mut resources = ReplayResourceTable::new(env.device.caps().separate_depth_stencil_layouts);
    let img_id = ResourceId(1);
    let buf_id = ResourceId(2);
    resources.insert_image(img_id, img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_buffer(buf_id, buf_binding);

    // 1. Direct queue: EnhancedTexture UNDEFINED -> COLOR_ATTACHMENT -> UNDEFINED (discard!) -> SHADER_RESOURCE.
    let mut rec_direct = CommandRecorder::new(CommandListType::Direct);
    rec_direct
        .resource_barriers(&[
            ResourceBarrier::EnhancedTexture {
                resource: img_id,
                first_mip: 0,
                mip_count: 1,
                first_array_slice: 0,
                array_size: 1,
                sync_before: BarrierSync(0),
                sync_after: BarrierSync(1 << 6), // RENDER_TARGET
                access_before: BarrierAccess(0x8000_0000),
                access_after: BarrierAccess(0),
                layout_before: BarrierLayout::Undefined,
                layout_after: BarrierLayout::RenderTarget,
            },
            ResourceBarrier::EnhancedTexture {
                resource: img_id,
                first_mip: 0,
                mip_count: 1,
                first_array_slice: 0,
                array_size: 1,
                sync_before: BarrierSync(1 << 6),
                sync_after: BarrierSync(1 << 4),
                access_before: BarrierAccess(0),
                access_after: BarrierAccess(0x8000_0000),
                layout_before: BarrierLayout::RenderTarget,
                layout_after: BarrierLayout::Undefined, // D3D12 discard -> must NOT emit VK_IMAGE_LAYOUT_UNDEFINED!
            },
        ])
        .expect("record direct barriers");
    let list_direct = rec_direct.close().expect("close direct");
    record_and_submit_on_role(&env, QueueRole::Direct, |cmd| {
        // SAFETY: `cmd` is recording on Direct queue.
        unsafe {
            recorder
                .replay_list_into_raw_cmd(
                    &mut ctx,
                    cmd,
                    QueueRole::Direct,
                    &mut resources,
                    &list_direct,
                )
                .expect("replay direct");
        }
    });
    assert_eq!(
        resources
            .layouts
            .get(img_id, 0, 0, vk::ImageAspectFlags::COLOR),
        vk::ImageLayout::UNDEFINED,
        "EnhancedTexture layout_after == Undefined must reset tracked layout to UNDEFINED"
    );
    env.assert_zero_vvl_errors("EnhancedTexture discard layout_after=Undefined");

    // 2. AsyncCompute queue: UAV barrier + ALL_SHADING global barrier + buffer transition.
    let mut rec_compute = CommandRecorder::new(CommandListType::Compute);
    rec_compute
        .resource_barriers(&[
            ResourceBarrier::Uav {
                resource: Some(buf_id),
            },
            ResourceBarrier::EnhancedGlobal {
                sync_before: BarrierSync(1 << 12), // ALL_SHADING (includes ALL_GRAPHICS!)
                sync_after: BarrierSync(1 << 12),
                access_before: BarrierAccess(0),
                access_after: BarrierAccess(0),
            },
            ResourceBarrier::Transition {
                resource: buf_id,
                subresource: u32::MAX,
                before: ResourceStates::UNORDERED_ACCESS,
                after: ResourceStates::VERTEX_AND_CONSTANT_BUFFER,
            },
        ])
        .expect("record compute barriers");
    let list_compute = rec_compute.close().expect("close compute");
    record_and_submit_on_role(&env, QueueRole::AsyncCompute, |cmd| {
        // SAFETY: `cmd` is recording on AsyncCompute queue.
        unsafe {
            recorder
                .replay_list_into_raw_cmd(
                    &mut ctx,
                    cmd,
                    QueueRole::AsyncCompute,
                    &mut resources,
                    &list_compute,
                )
                .expect("replay compute");
        }
    });
    env.assert_zero_vvl_errors("AsyncCompute sanitized stage/access barriers");

    // 3. AsyncCopy queue: WriteValueFlags::Immediate must not emit COMPUTE_SHADER stage on transfer queue.
    let mut rec_copy = CommandRecorder::new(CommandListType::Copy);
    rec_copy
        .write_value(
            GpuVa(0x20_0000),
            0xDEAD_BEEF_CAFE_BABEu64,
            ValueSize::U64,
            WriteValueFlags::Immediate,
        )
        .expect("record copy write_value");
    let list_copy = rec_copy.close().expect("close copy");
    record_and_submit_on_role(&env, QueueRole::AsyncCopy, |cmd| {
        // SAFETY: `cmd` is recording on AsyncCopy queue.
        unsafe {
            recorder
                .replay_list_into_raw_cmd(
                    &mut ctx,
                    cmd,
                    QueueRole::AsyncCopy,
                    &mut resources,
                    &list_copy,
                )
                .expect("replay copy");
        }
    });
    let written = buf.read_bytes(0, 8).expect("readback");
    assert_eq!(
        u64::from_le_bytes(written.try_into().unwrap()),
        0xDEAD_BEEF_CAFE_BABEu64
    );
    env.assert_zero_vvl_errors("AsyncCopy WriteValue Immediate");

    // 4. AsyncCopy queue: WriteValue Immediate targeting a VA without a VkBuffer span must return
    //    `Err(ReplayError::InvalidArgument(_))` instead of dispatching compute on a transfer queue.
    let mut rec_copy_bad = CommandRecorder::new(CommandListType::Copy);
    rec_copy_bad
        .write_value(
            GpuVa(0x9000_0000),
            0x1234,
            ValueSize::U32,
            WriteValueFlags::Immediate,
        )
        .expect("record unbacked copy write_value");
    let list_copy_bad = rec_copy_bad.close().expect("close bad copy");
    record_and_submit_on_role(&env, QueueRole::AsyncCopy, |cmd| {
        // SAFETY: `cmd` is recording on AsyncCopy queue.
        let err = unsafe {
            recorder.replay_list_into_raw_cmd(
                &mut ctx,
                cmd,
                QueueRole::AsyncCopy,
                &mut resources,
                &list_copy_bad,
            )
        };
        assert!(
            matches!(err, Err(vk_replay::ReplayError::InvalidArgument(_))),
            "AsyncCopy BDA compute fallback must fail with InvalidArgument, got {:?}",
            err.err()
        );
    });
    env.assert_zero_vvl_errors("AsyncCopy BDA compute fallback rejection");
}

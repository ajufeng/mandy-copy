//! Wave 4.1 Test 5: Per-subresource `D16`/`R16` shadow coherence + `VK_KHR_maintenance7`
//! policy (`true` & forced `false`), headless 3-slot mailbox resize/recreate, and simulated
//! `VK_ERROR_DEVICE_LOST` clean shutdown (`FenceX` Slot 12 `u64::MAX`, 0 hangs, 0 leaks).

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use ash::vk;
use vk_backend::QueueRole;
use vk_cmd_ir::{CommandListType, CommandRecorder, GpuVa, RenderTargetView, ResourceId};
use vk_d3d12x::{
    DXGI_ERROR_DEVICE_REMOVED, DeviceXObject, FenceXObject, Guid, HResult, IID_ID3D12_FENCE, S_OK,
    device_slots, fence_slots,
};
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost};
use vk_present::{CapturedFrame, PresentSync, SurfaceExtent, SwapchainState};
use vk_scheduler::{FENCE_DEVICE_LOST_VALUE, WaitSet};
use vk_textures::{
    D16R16ShadowTracker, GpuTexture, GpuTextureCreateInfo, ReadOnlyDsvPolicy, ShadowCoherence,
    ShadowSyncDirection, SurfaceDimension, readback_mip, select_read_only_dsv_policy,
    select_read_only_dsv_policy_from_flag, sync_d16_r16_subresource, upload_linear_mip,
};

use super::{ComGuard, assert_zero_vvl_and_quiescence, try_boot_vvl_host};

/// RAII guard ensuring `DeviceLost` is propagated on panic unwind so a scoped `FenceX` waiter
/// thread always unblocks and joins BEFORE `ComGuard` releases the fence and `host` drops!
struct DeviceLostUnwindGuard<'a> {
    host: &'a VulkanRuntimeHost,
    disarmed: bool,
}

impl Drop for DeviceLostUnwindGuard<'_> {
    fn drop(&mut self) {
        if !self.disarmed {
            self.host
                .scheduler_handle()
                .inject_device_lost("unwind safety DeviceLost");
            self.host
                .present_handle()
                .inject_device_lost("unwind safety DeviceLost");
            self.host.device_x().inner.state.mark_device_lost();
        }
    }
}

fn assert_solid_frame(frame: &CapturedFrame, expected_extent: SurfaceExtent, rgb: [u8; 3], ctx: &str) {
    assert_eq!(frame.extent, expected_extent, "{ctx}: extent mismatch");
    let expected_len = (expected_extent.width as usize) * (expected_extent.height as usize) * 4;
    assert_eq!(frame.pixels.len(), expected_len, "{ctx}: pixel byte len mismatch");
    let (chunks, rem) = frame.pixels.as_chunks::<4>();
    assert!(rem.is_empty());
    let sample_indices = [0usize, chunks.len() / 2, chunks.len() - 1];
    for idx in sample_indices {
        let px = chunks[idx];
        for c in 0..3 {
            assert!(
                (i32::from(px[c]) - i32::from(rgb[c])).abs() <= 5,
                "{ctx}: pixel[{idx}] channel {c} mismatch: got {px:?}, expected rgb={rgb:?}"
            );
        }
        assert!(
            px[3] >= 250,
            "{ctx}: pixel[{idx}] alpha mismatch: got {px:?}"
        );
    }
}

/// Test 5: `VK_KHR_maintenance7` + per-subresource `D16`/`R16` shadow coherence, headless
/// 3-slot mailbox resize/recreate, and simulated `VK_ERROR_DEVICE_LOST` clean shutdown.
pub fn run_maintenance7_dsv_shadow_and_device_lost() {
    let Some(host) = try_boot_vvl_host(RuntimeConfig {
        app_name: "w4-maint7-shadow-devlost".to_owned(),
        surface_extent: SurfaceExtent::new(32, 32),
        enable_capture_readback: true,
        ..RuntimeConfig::default()
    }) else {
        return;
    };

    let sched = host.scheduler_handle();

    // Part A: `VK_KHR_maintenance7` policy (`true` AND forced `false`) + D16/R16 shadow.
    let live_policy =
        select_read_only_dsv_policy(host.device().caps(), vk::ImageAspectFlags::DEPTH, true);
    if host.device().caps().separate_depth_stencil_attachment_access {
        assert!(matches!(
            live_policy,
            ReadOnlyDsvPolicy::GeneralLayoutInPlace { .. }
        ));
    } else {
        assert_eq!(live_policy, ReadOnlyDsvPolicy::IsolatedSampledCopy);
    }
    assert_eq!(
        select_read_only_dsv_policy_from_flag(true, vk::ImageAspectFlags::DEPTH, true),
        ReadOnlyDsvPolicy::GeneralLayoutInPlace {
            attachment_layout: vk::ImageLayout::GENERAL,
            descriptor_layout: vk::ImageLayout::GENERAL,
            load_op: vk::AttachmentLoadOp::LOAD,
            store_op: vk::AttachmentStoreOp::NONE,
        }
    );
    assert_eq!(
        select_read_only_dsv_policy_from_flag(true, vk::ImageAspectFlags::DEPTH, false),
        ReadOnlyDsvPolicy::DedicatedReadOnlyLayout {
            attachment_layout: vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL,
            descriptor_layout: vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL,
            load_op: vk::AttachmentLoadOp::LOAD,
            store_op: vk::AttachmentStoreOp::NONE,
        }
    );
    assert_eq!(
        select_read_only_dsv_policy_from_flag(false, vk::ImageAspectFlags::DEPTH, true),
        ReadOnlyDsvPolicy::IsolatedSampledCopy
    );
    assert_eq!(
        select_read_only_dsv_policy_from_flag(false, vk::ImageAspectFlags::STENCIL, false),
        ReadOnlyDsvPolicy::IsolatedSampledCopy
    );

    let mut depth_tex = GpuTexture::new(
        Arc::clone(host.device()),
        &GpuTextureCreateInfo {
            dimension: SurfaceDimension::Tex2d,
            width: 32,
            height: 32,
            depth_or_layers: 2,
            mip_levels: 2,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::D16_UNORM,
            mutable_formats: Default::default(),
            usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            allow_host_image_copy: false,
        },
    )
    .expect("create D16_UNORM texture");

    let mut color_info = GpuTextureCreateInfo {
        dimension: SurfaceDimension::Tex2d,
        width: 32,
        height: 32,
        depth_or_layers: 2,
        mip_levels: 2,
        samples: vk::SampleCountFlags::TYPE_1,
        format: vk::Format::R16_UNORM,
        mutable_formats: Default::default(),
        usage: vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST,
        aspect_mask: vk::ImageAspectFlags::COLOR,
        allow_host_image_copy: false,
    };
    color_info.mutable_formats.push(vk::Format::R16_UNORM);
    color_info.mutable_formats.push(vk::Format::R16_UINT);
    let mut color_tex = GpuTexture::new(Arc::clone(host.device()), &color_info)
        .expect("create R16_UNORM shadow texture");

    let mut tracker = D16R16ShadowTracker::new(2, 2, 1).expect("D16R16ShadowTracker");
    let pat_m0_l0: Vec<u8> = (0..(32 * 32))
        .flat_map(|i| (((i * 257 + 0x1357) & 0xFFFF) as u16).to_le_bytes())
        .collect();
    let pat_m1_l1: Vec<u8> = (0..(16 * 16))
        .flat_map(|i| (((i * 521 + 0x9ABC) & 0xFFFF) as u16).to_le_bytes())
        .collect();

    upload_linear_mip(
        host.device(),
        &sched,
        &mut color_tex,
        0,
        0,
        &pat_m0_l0,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )
    .expect("upload color (0,0)");
    tracker.mark_color_written(0, 0).unwrap();

    upload_linear_mip(
        host.device(),
        &sched,
        &mut depth_tex,
        1,
        1,
        &pat_m1_l1,
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    )
    .expect("upload depth (1,1)");
    tracker.mark_depth_written(1, 1).unwrap();

    assert_eq!(tracker.coherence(0, 0), ShadowCoherence::ColorCurrent);
    assert_eq!(tracker.coherence(1, 1), ShadowCoherence::DepthCurrent);
    assert_eq!(tracker.coherence(0, 1), ShadowCoherence::BothSynced);

    let p_c2d = tracker.plan_sync_for_depth_read(0, 0).unwrap().unwrap();
    assert_eq!(p_c2d.direction, ShadowSyncDirection::ColorToDepth);
    sync_d16_r16_subresource(
        host.device(),
        &sched,
        &mut depth_tex,
        &mut color_tex,
        &mut tracker,
        0,
        0,
        p_c2d.direction,
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )
    .expect("sync ColorToDepth (0,0)");
    assert_eq!(tracker.coherence(0, 0), ShadowCoherence::BothSynced);
    assert_eq!(tracker.coherence(1, 1), ShadowCoherence::DepthCurrent);
    assert_eq!(
        readback_mip(host.device(), &sched, &mut depth_tex, 0, 0, pat_m0_l0.len())
            .expect("readback depth (0,0)"),
        pat_m0_l0
    );

    let p_d2c = tracker.plan_sync_for_color_read(1, 1).unwrap().unwrap();
    assert_eq!(p_d2c.direction, ShadowSyncDirection::DepthToColor);
    sync_d16_r16_subresource(
        host.device(),
        &sched,
        &mut depth_tex,
        &mut color_tex,
        &mut tracker,
        1,
        1,
        p_d2c.direction,
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )
    .expect("sync DepthToColor (1,1)");
    assert_eq!(tracker.coherence(1, 1), ShadowCoherence::BothSynced);
    assert_eq!(
        readback_mip(host.device(), &sched, &mut color_tex, 1, 1, pat_m1_l1.len())
            .expect("readback color (1,1)"),
        pat_m1_l1
    );
    drop(color_tex);
    drop(depth_tex);

    // Part B: Headless 3-slot mailbox resize, minimize (0x0), restore & surface recreate!
    let rtv_id = ResourceId(901);
    host.submitter()
        .create_render_target_texture(rtv_id, 32, 32, vk::Format::R8G8B8A8_UNORM, 28)
        .expect("create mailbox RTV");
    let present_color = |rgba: [f32; 4], token: u64| {
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.clear_render_target(
            RenderTargetView {
                resource: rtv_id,
                base_va: GpuVa::NULL,
                dxgi_format: 28,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 1,
            },
            rgba,
            &[],
        )
        .unwrap();
        let list = rec.close().expect("close clear");
        host.submitter()
            .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
            .expect("submit clear");
        let on_present = host
            .device_x()
            .inner
            .state
            .on_present
            .as_ref()
            .expect("on_present callback must be wired");
        on_present(vk_d3d12x::PresentEvent {
            plane_count: 1,
            primary_resource: Some(rtv_id),
            primary_plane: None,
            overlay_plane: None,
            frame_token: token,
            sync: PresentSync::Immediate,
        });
    };

    let headless = host.headless_host().expect("headless host");
    present_color([1.0, 0.0, 0.0, 1.0], 1);
    let st1 = host.flush_present().expect("flush initial 32x32");
    assert!(st1.frames_processed >= 1);
    let f1 = headless.last_captured_frame().expect("frame 1");
    assert_solid_frame(&f1, SurfaceExtent::new(32, 32), [255, 0, 0], "mailbox 32x32 RED");

    headless.set_extent(64, 48);
    present_color([0.0, 1.0, 0.0, 1.0], 2);
    let _ = host.flush_present().expect("flush resized 64x48");
    let f2 = headless.last_captured_frame().expect("frame 2");
    assert_solid_frame(&f2, SurfaceExtent::new(64, 48), [0, 255, 0], "mailbox 64x48 GREEN");

    headless.set_extent(0, 0);
    let st_min = host.flush_present().expect("flush minimized");
    assert_eq!(st_min.swapchain_state, Some(SwapchainState::Minimized));
    assert!(
        st_min.swapchain.minimized_skips >= 1,
        "minimized flush must record minimized_skips >= 1 (got {:?})",
        st_min.swapchain
    );

    headless.set_extent(48, 32);
    headless.invalidate_surface();
    present_color([0.0, 0.0, 1.0, 1.0], 3);
    let st3 = host.flush_present().expect("flush restored 48x32");
    assert!(
        st3.swapchain.recreate_count >= 2,
        "expected >= 2 swapchain recreations across resize + recreate, got {:?}",
        st3.swapchain
    );
    assert!(
        st3.swapchain.surface_lost_count >= 1,
        "invalidate_surface() must increment surface_lost_count (got {:?})",
        st3.swapchain
    );
    let f3 = headless.last_captured_frame().expect("frame 3");
    assert_solid_frame(&f3, SurfaceExtent::new(48, 32), [0, 0, 255], "mailbox 48x32 BLUE");

    let gstats = sched.stats().expect("stats before DeviceLost").gates;

    // Part C: Simulated `VK_ERROR_DEVICE_LOST` -> FenceX Slot 12 `u64::MAX`, 0 hangs, 0 leaks!
    let dev = host.device_x_raw();
    // SAFETY: `dev` is a live `DeviceXObject` owned by `host`; vtable slots match `vk-d3d12x`.
    let (fence_guard, slot12_ptr) = unsafe {
        type CreateFenceFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            u64,
            u32,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type FenceSlot12Fn = unsafe extern "win64" fn(
            *mut FenceXObject,
            u64,
            *const c_void,
            u32,
        ) -> *const AtomicU64;

        let create_fence: CreateFenceFn =
            std::mem::transmute((*dev).vtable.slot(device_slots::CREATE_FENCE));
        let mut fence_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_fence(dev, 7, 0, &IID_ID3D12_FENCE, &mut fence_raw), S_OK);
        let guard = ComGuard::new(fence_raw);
        let fence = guard.as_raw().cast::<FenceXObject>();
        let slot12: FenceSlot12Fn = std::mem::transmute(
            (*fence)
                .vtable
                .slot(fence_slots::GET_COMPLETED_VALUE_ADDRESS),
        );
        let ptr = slot12(fence, 0, std::ptr::null(), 0);
        assert!(!ptr.is_null());
        assert_eq!((*ptr).load(Ordering::Acquire), 7);
        (guard, ptr)
    };

    // Run `waiter` inside `thread::scope` with an unwind-safe `DeviceLostUnwindGuard` so `waiter`
    // ALWAYS unblocks and joins strictly BEFORE `fence_guard` releases the COM fence or `host` drops!
    let fence_addr = fence_guard.as_raw() as usize;
    let waiter_entered = AtomicBool::new(false);
    let waiter_hr = thread::scope(|s| {
        let mut unwind_guard = DeviceLostUnwindGuard {
            host: &host,
            disarmed: false,
        };
        let waiter = s.spawn(|| {
            waiter_entered.store(true, Ordering::Release);
            // SAFETY: `fence_guard` outlives this `thread::scope` and `DeviceLostUnwindGuard`
            // guarantees `set_ev` wakes on unwind before `fence_guard` drops.
            unsafe {
                type FenceSetEventFn =
                    unsafe extern "win64" fn(*mut FenceXObject, u64, *mut c_void) -> HResult;
                let fence = fence_addr as *mut FenceXObject;
                let set_ev: FenceSetEventFn = std::mem::transmute(
                    (*fence)
                        .vtable
                        .slot(fence_slots::SET_EVENT_ON_COMPLETION),
                );
                set_ev(fence, 999, std::ptr::null_mut())
            }
        });

        let t_enter = Instant::now();
        while !waiter_entered.load(Ordering::Acquire) {
            assert!(
                t_enter.elapsed() < Duration::from_secs(2),
                "timed out waiting for FenceX waiter thread to enter"
            );
            thread::yield_now();
        }
        thread::sleep(Duration::from_millis(5));

        // 1. Inject `DeviceLost` on `QueueScheduler` FIRST and verify it directly poisons the
        //    shared `FenceX` Slot 12 word to `u64::MAX` BEFORE calling `DeviceState::mark_device_lost`!
        sched.inject_device_lost("simulated Wave 4.1 VK_ERROR_DEVICE_LOST");
        assert!(sched.is_device_lost());
        // SAFETY: `slot12_ptr` is the stable `Arc<AtomicU64>` address owned by `FenceX` & `FenceRegistry`.
        let poisoned = unsafe { (*slot12_ptr).load(Ordering::Acquire) };
        assert_eq!(
            poisoned, FENCE_DEVICE_LOST_VALUE,
            "Scheduler DeviceLost MUST directly poison Console Fence Slot 12 word to u64::MAX"
        );

        // 2. Propagate `DeviceLost` to `PresentWorker` and `DeviceX` so waiters unblock immediately.
        host.present_handle()
            .inject_device_lost("simulated Wave 4.1 VK_ERROR_DEVICE_LOST");
        host.device_x().inner.state.mark_device_lost();
        unwind_guard.disarmed = true;

        assert!(host.present_handle().is_device_lost());
        assert!(host.flush_present().is_err());

        waiter.join().expect("FenceX waiter must unblock without hang")
    });
    assert_eq!(
        waiter_hr, DXGI_ERROR_DEVICE_REMOVED,
        "blocked FenceX waiter must observe DXGI_ERROR_DEVICE_REMOVED on DeviceLost"
    );

    drop(fence_guard);
    let inst = Arc::clone(host.instance());
    drop(host);
    assert_zero_vvl_and_quiescence(
        &inst,
        Some(gstats),
        "w4_maintenance7_dsv_shadow_and_device_lost_recovery",
    );
}

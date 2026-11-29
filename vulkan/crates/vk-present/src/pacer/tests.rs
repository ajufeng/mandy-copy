use super::*;
use std::thread;
use std::time::Duration;


    const PERIOD_60HZ: u32 = 16_667;
    const PERIOD_30HZ: u32 = 33_333;

    #[test]
    fn pacer_steady_60hz_and_30hz_cadence_on_fake_clock() {
        let clock = Arc::new(ManualClock::new());
        let pacer = Arc::new(FramePacer::new(clock.clone(), None, false));

        assert_eq!(
            pacer.wait_frame_event(FrameEventKind::Origin, 0, FrameWaitFlags::NONE).status,
            PacerStatus::InvalidState
        );
        assert_eq!(pacer.set_frame_interval(0, 1), PacerStatus::InvalidArg);
        assert_eq!(pacer.set_frame_interval(PERIOD_60HZ, 1), PacerStatus::Ok);
        assert_eq!(
            pacer.schedule_frame_event(FrameEventKind::Origin, PERIOD_60HZ),
            PacerStatus::InvalidArg
        );
        assert_eq!(
            pacer.schedule_frame_event(FrameEventKind::Origin, 0),
            PacerStatus::Ok
        );
        assert!(pacer.is_registered());

        for expected_tok in 1..=5u64 {
            clock.advance_us(u64::from(PERIOD_60HZ));
            let res = pacer.wait_frame_event(FrameEventKind::Origin, 0, FrameWaitFlags::NONE);
            assert_eq!(res.status, PacerStatus::Ok);
            assert_eq!(res.token, Some(expected_tok));
            pacer.commit_present_token(expected_tok, PresentSync::Vblank);
        }

        let summary = pacer.pacing_summary();
        assert_eq!(summary.frames, 5);
        assert_eq!(summary.p50_us, u64::from(PERIOD_60HZ));
        assert!(summary.drift_us.abs() < 1.0);

        // Switch dynamically to 30 Hz cadence.
        assert_eq!(pacer.set_frame_interval(PERIOD_30HZ, 2), PacerStatus::Ok);
        clock.advance_us(u64::from(PERIOD_30HZ) - 1);
        assert_eq!(
            pacer.wait_frame_event(FrameEventKind::Origin, 0, FrameWaitFlags::NONE).status,
            PacerStatus::Timeout
        );
        clock.advance_us(1);
        let res = pacer.wait_frame_event(FrameEventKind::Origin, 0, FrameWaitFlags::NONE);
        assert_eq!(res.status, PacerStatus::Ok);
        assert_eq!(res.token, Some(6));
    }

    #[test]
    fn pacer_delayed_compose_catchup_and_immediate_threshold_decision() {
        let clock = Arc::new(ManualClock::new());
        let pacer = Arc::new(FramePacer::new(clock.clone(), None, false));
        assert_eq!(pacer.set_frame_interval(16_000, 1), PacerStatus::Ok);
        assert_eq!(
            pacer.schedule_frame_event(FrameEventKind::Origin, 0),
            PacerStatus::Ok
        );

        // Wait at tick 1 (16_000 us); frame is due at tick 2 (32_000 us).
        clock.advance_us(16_000);
        let tok1 = pacer
            .wait_frame_event(FrameEventKind::Origin, 0, FrameWaitFlags::NONE)
            .token
            .unwrap();
        assert_eq!(tok1, 1);

        // Compose delayed past tick 2 by 2_000 us (12.5% of scan).
        clock.advance_us(18_000);
        let timing = pacer.present_timing(tok1);
        assert_eq!(timing.period_us, 16_000);
        assert_eq!(timing.late_us, 2_000);
        assert_eq!(
            decide_present_sync(timing.late_us, timing.period_us, 25.0),
            PresentSync::Immediate
        );
        assert_eq!(
            decide_present_sync(timing.late_us, timing.period_us, 5.0),
            PresentSync::Vblank
        );

        pacer.commit_present_token(tok1, PresentSync::Immediate);
        assert_eq!(pacer.immediate_presents(), 1);
        assert_eq!(pacer.frames_in_flight(), 0);

        let (ok, stats) = pacer.get_frame_statistics(
            tok1,
            FrameStatMask::FRAME_EVENT
                .union(FrameStatMask::PRESENT)
                .union(FrameStatMask::DISPLAY),
        );
        assert!(ok);
        assert_eq!(stats.len(), 3);
        assert!((stats[2].percent_scanned - 12.5).abs() < 0.01);

        // Late wait skips missed ticks without queueing them.
        clock.advance_us(16_000 * 3 + 4_000);
        let tok2 = pacer
            .wait_frame_event(FrameEventKind::Origin, 0, FrameWaitFlags::NONE)
            .token
            .unwrap();
        assert_eq!(tok2, 2);
    }

    #[test]
    fn pacer_latency_throttling_and_minimized_ticking() {
        let clock = Arc::new(ManualClock::new());
        let pacer = Arc::new(FramePacer::new(clock.clone(), None, false));
        assert_eq!(pacer.set_frame_interval(16_000, 1), PacerStatus::Ok);
        assert_eq!(
            pacer.schedule_frame_event(FrameEventKind::Origin, 0),
            PacerStatus::Ok
        );

        clock.advance_us(16_000);
        let tok1 = pacer
            .wait_frame_event(FrameEventKind::Origin, 0, FrameWaitFlags::NONE)
            .token
            .unwrap();
        // Present at 40_000 us -> queued for vblank at 48_000 us.
        clock.advance_us(24_000);
        pacer.commit_present_token(tok1, PresentSync::Vblank);
        assert_eq!(pacer.frames_in_flight(), 1);

        // Spawn blocked waiter while 1 frame is in flight (latency = 1).
        let pacer_bg = pacer.clone();
        let waiter = thread::spawn(move || {
            pacer_bg.wait_frame_event(
                FrameEventKind::Origin,
                INFINITE_TIMEOUT_MS,
                FrameWaitFlags::NONE,
            )
        });

        // Minimized 0x0 ticking advances retirement cleanly when clock reaches 48_000 us.
        clock.advance_us(8_000);
        pacer.tick_minimized(true);
        let outcome = waiter.join().expect("waiter joined");
        assert_eq!(outcome.status, PacerStatus::Ok);
        assert_eq!(outcome.token, Some(2));
        assert_eq!(pacer.minimized_ticks(), 1);
        assert_eq!(pacer.frames_in_flight(), 0);
    }

    #[test]
    fn pacer_wakes_immediately_on_device_lost_and_shutdown() {
        let clock = Arc::new(ManualClock::new());
        let pacer = Arc::new(FramePacer::new(clock.clone(), None, false));
        assert_eq!(pacer.set_frame_interval(16_000, 1), PacerStatus::Ok);
        assert_eq!(
            pacer.schedule_frame_event(FrameEventKind::Origin, 0),
            PacerStatus::Ok
        );

        let pacer_bg = pacer.clone();
        let waiter = thread::spawn(move || {
            pacer_bg.wait_frame_event(
                FrameEventKind::Origin,
                INFINITE_TIMEOUT_MS,
                FrameWaitFlags::NONE,
            )
        });
        thread::sleep(Duration::from_millis(10));
        pacer.mark_device_lost();
        let out = waiter.join().expect("waiter must unblock on device lost");
        assert_eq!(out.status, PacerStatus::DeviceLost);
        assert_eq!(out.token, None);

        // Shutdown also unblocks immediately.
        let pacer2 = Arc::new(FramePacer::new(Arc::new(ManualClock::new()), None, false));
        assert_eq!(pacer2.set_frame_interval(16_000, 1), PacerStatus::Ok);
        assert_eq!(
            pacer2.schedule_frame_event(FrameEventKind::Origin, 0),
            PacerStatus::Ok
        );
        let pacer2_bg = pacer2.clone();
        let waiter2 = thread::spawn(move || {
            pacer2_bg.wait_frame_event(
                FrameEventKind::Origin,
                INFINITE_TIMEOUT_MS,
                FrameWaitFlags::NONE,
            )
        });
        thread::sleep(Duration::from_millis(10));
        pacer2.shutdown();
        let out2 = waiter2.join().expect("waiter2 must unblock on shutdown");
        assert_eq!(out2.status, PacerStatus::InvalidState);
    }

    #[test]
    fn pacer_present_wait_stats_hook_updates_ema() {
        let clock = Arc::new(ManualClock::new());
        let pacer = FramePacer::new(clock, None, false);
        pacer.record_present_wait_sample(1, 10_000);
        pacer.record_present_wait_sample(2, 20_000);
        let s = pacer.present_wait_stats();
        assert_eq!(s.last_completed_present_id, 2);
        assert_eq!(s.samples, 2);
        assert_eq!(s.last_wait_latency_us, 20_000);
        assert!((s.ema_wait_latency_us - 11_500.0).abs() < 1.0);
    }

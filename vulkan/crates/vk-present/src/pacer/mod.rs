//! Clock-model frame pacer (`FramePacer`), faithfully ported from `runtime/src/frame_pacer.h`.

mod inner;
mod types;
#[cfg(test)]
mod tests;

pub use inner::PacerInner;
pub use types::{
    Clock, FRAME_PACING_WINDOW, FrameEventKind, FramePacingSummary, FrameStatMask, FrameStatistic,
    FrameTokenSource, FrameWaitFlags, FrameWaitOutcome, INFINITE_TIMEOUT_MS, ManualClock,
    NO_DEADLINE_US, PacerStatus, PresentSync, PresentTiming, PresentWaitStats, SteadyClock,
    TokenIssue, decide_present_sync, scan_percent,
};

use std::sync::Arc;

use parking_lot::{Condvar, Mutex, MutexGuard};

use inner::{PendingFrame, SharedSync};

/// Clock-model frame pacer driving `SetFrameIntervalX`, `ScheduleFrameEventX`,
/// `WaitFrameEventX`, `GetFrameStatisticsX`, and presentation timing/statistics.
pub struct FramePacer<C: Clock = SteadyClock> {
    clock: Arc<C>,
    tokens: Arc<FrameTokenSource>,
    current_origin_poll: bool,
    sync: Arc<SharedSync>,
}

impl FramePacer<SteadyClock> {
    /// Creates a production [`FramePacer`] backed by [`SteadyClock`].
    pub fn new_steady() -> Self {
        Self::new(Arc::new(SteadyClock::new()), None, false)
    }
}

impl<C: Clock + 'static> FramePacer<C> {
    /// Creates a [`FramePacer`] backed by an injectable `clock`.
    pub fn new(
        clock: Arc<C>,
        tokens: Option<Arc<FrameTokenSource>>,
        current_origin_poll: bool,
    ) -> Self {
        let sync = Arc::new(SharedSync {
            inner: Mutex::new(PacerInner::new()),
            cv: Condvar::new(),
        });
        let wake_sync = Arc::downgrade(&sync);
        clock.set_wake(Some(Arc::new(move || {
            if let Some(s) = wake_sync.upgrade() {
                let _guard = s.inner.lock();
                s.cv.notify_all();
            }
        })));
        Self {
            clock,
            tokens: tokens.unwrap_or_else(|| Arc::new(FrameTokenSource::new())),
            current_origin_poll,
            sync,
        }
    }

    /// Configures the vblank period in microseconds and maximum in-flight frame latency (`>= 1`).
    pub fn set_frame_interval(&self, period_us: u32, latency: u32) -> PacerStatus {
        if period_us == 0 {
            return PacerStatus::InvalidArg;
        }
        let mut inner = self.sync.inner.lock();
        if inner.device_lost {
            return PacerStatus::DeviceLost;
        }
        if inner.suspended || inner.shutdown {
            return PacerStatus::InvalidState;
        }
        let now = self.clock.now_us();
        if inner.period_us != period_us {
            inner.retire(now);
            let mut next_flip = now;
            for frame in &mut inner.pending {
                next_flip = next_flip.saturating_add(u64::from(period_us));
                frame.flip_us = next_flip;
            }
        }
        inner.period_us = period_us;
        inner.latency = latency.max(1);
        inner.epoch_us = now;
        inner.interval_set = true;
        for k in 0..FrameEventKind::COUNT {
            inner.event_offset_us[k] = inner.event_offset_us[k].min(period_us - 1);
            inner.last_event_tick[k] = 0;
        }
        self.sync.cv.notify_all();
        PacerStatus::Ok
    }

    /// Arms a periodic frame event (`Origin`, `Vblank`, or `Flip`) at `offset_us < period_us`.
    pub fn schedule_frame_event(&self, event: FrameEventKind, offset_us: u32) -> PacerStatus {
        let mut inner = self.sync.inner.lock();
        if inner.device_lost {
            return PacerStatus::DeviceLost;
        }
        if inner.suspended || inner.shutdown || !inner.interval_set {
            return PacerStatus::InvalidState;
        }
        if offset_us >= inner.period_us {
            return PacerStatus::InvalidArg;
        }
        let idx = event.index();
        inner.event_offset_us[idx] = offset_us;
        inner.event_armed[idx] = true;
        let now = self.clock.now_us();
        let first = inner.epoch_us.saturating_add(u64::from(offset_us));
        inner.last_event_tick[idx] = if now >= first {
            (now - first) / u64::from(inner.period_us)
        } else {
            0
        };
        self.sync.cv.notify_all();
        PacerStatus::Ok
    }

    /// Waits for the next `event` tick, respecting in-flight latency bounds for `Origin`.
    ///
    /// When `flags` includes [`FrameWaitFlags::TOKEN_ON_TIMEOUT`] and the wait times out,
    /// `Origin` returns [`PacerStatus::TimedOutWithToken`] with a consecutive token, whereas
    /// non-`Origin` events (`Vblank`/`Flip`) return [`PacerStatus::TimedOutWithToken`] (`S_FALSE`)
    /// with `token: None` matching `frame_pacer.h`.
    pub fn wait_frame_event(
        &self,
        event: FrameEventKind,
        timeout_ms: u32,
        flags: FrameWaitFlags,
    ) -> FrameWaitOutcome {
        let mut inner = self.sync.inner.lock();
        if self.current_origin_poll
            && event == FrameEventKind::Origin
            && timeout_ms == 0
            && flags.token_on_timeout()
        {
            return self.current_token_locked(&mut inner);
        }

        inner.waiters += 1;
        let outcome = self.wait_locked(&mut inner, event, timeout_ms, flags);
        inner.waiters -= 1;
        if inner.waiters == 0 {
            self.sync.cv.notify_all();
        }
        outcome
    }

    fn current_token_locked(&self, inner: &mut PacerInner) -> FrameWaitOutcome {
        if inner.device_lost {
            return FrameWaitOutcome {
                status: PacerStatus::DeviceLost,
                token: None,
            };
        }
        if inner.shutdown || inner.suspended {
            return FrameWaitOutcome {
                status: PacerStatus::InvalidState,
                token: None,
            };
        }
        let origin_idx = FrameEventKind::Origin.index();
        if !inner.interval_set || !inner.event_armed[origin_idx] {
            return FrameWaitOutcome {
                status: PacerStatus::Ok,
                token: Some(self.tokens.issue()),
            };
        }
        let now = self.clock.now_us();
        inner.retire(now);
        let offset = u64::from(inner.event_offset_us[origin_idx]);
        let period = u64::from(inner.period_us);
        let first = inner.epoch_us.saturating_add(offset);
        let newest = if now >= first {
            (now - first) / period
        } else {
            0
        };
        inner.last_event_tick[origin_idx] = inner.last_event_tick[origin_idx].max(newest);
        let tick = inner.last_event_tick[origin_idx];
        let origin = first.saturating_add(tick.saturating_mul(period));
        let due = origin.saturating_sub(offset).saturating_add(period);
        let tok = inner.issue_token(&self.tokens, origin.min(now), due);
        FrameWaitOutcome {
            status: PacerStatus::Ok,
            token: Some(tok),
        }
    }

    fn wait_locked(
        &self,
        inner: &mut MutexGuard<'_, PacerInner>,
        event: FrameEventKind,
        timeout_ms: u32,
        flags: FrameWaitFlags,
    ) -> FrameWaitOutcome {
        let generation = inner.suspend_generation;
        let is_origin = event == FrameEventKind::Origin;
        let token_on_timeout = flags.token_on_timeout();
        let start = self.clock.now_us();
        let give_up = if timeout_ms == INFINITE_TIMEOUT_MS {
            NO_DEADLINE_US
        } else {
            start.saturating_add(u64::from(timeout_ms).saturating_mul(1000))
        };

        loop {
            if inner.device_lost {
                return FrameWaitOutcome {
                    status: PacerStatus::DeviceLost,
                    token: None,
                };
            }
            if inner.shutdown
                || inner.suspended
                || !inner.interval_set
                || generation != inner.suspend_generation
            {
                return FrameWaitOutcome {
                    status: PacerStatus::InvalidState,
                    token: None,
                };
            }
            let idx = event.index();
            let origin_idx = FrameEventKind::Origin.index();
            let armed = if is_origin {
                inner.event_armed[origin_idx]
            } else {
                inner.event_armed[idx] || inner.event_armed[origin_idx]
            };
            if !armed {
                return FrameWaitOutcome {
                    status: PacerStatus::InvalidState,
                    token: None,
                };
            }

            let now = self.clock.now_us();
            inner.retire(now);

            if inner.uncapped {
                let tok = is_origin.then(|| inner.issue_token(&self.tokens, now, now));
                return FrameWaitOutcome {
                    status: PacerStatus::Ok,
                    token: tok,
                };
            }

            let offset = u64::from(inner.event_offset_us[idx]);
            let period = u64::from(inner.period_us);
            let first = inner.epoch_us.saturating_add(offset);
            let next = inner.last_event_tick[idx].saturating_add(1);
            let next_us = first.saturating_add(next.saturating_mul(period));
            let mut wake = next_us;

            if now >= next_us {
                if !is_origin || inner.pending.len() < inner.latency as usize {
                    let newest = (now - first) / period;
                    let tick = next.max(newest);
                    inner.last_event_tick[idx] = tick;
                    let tok = if is_origin {
                        let origin_us = first.saturating_add(tick.saturating_mul(period));
                        let due_us = origin_us.saturating_sub(offset).saturating_add(period);
                        Some(inner.issue_token(&self.tokens, origin_us, due_us))
                    } else {
                        None
                    };
                    return FrameWaitOutcome {
                        status: PacerStatus::Ok,
                        token: tok,
                    };
                }
                if let Some(front) = inner.pending.front() {
                    wake = front.flip_us;
                }
            }

            if give_up != NO_DEADLINE_US && now >= give_up {
                if is_origin && token_on_timeout {
                    let due = next_us.saturating_sub(offset).saturating_add(period);
                    let tok = inner.issue_token(&self.tokens, now, due);
                    return FrameWaitOutcome {
                        status: PacerStatus::TimedOutWithToken,
                        token: Some(tok),
                    };
                }
                return FrameWaitOutcome {
                    status: if token_on_timeout {
                        PacerStatus::TimedOutWithToken
                    } else {
                        PacerStatus::Timeout
                    },
                    token: None,
                };
            }

            let deadline = if give_up == NO_DEADLINE_US {
                wake
            } else {
                wake.min(give_up)
            };
            self.clock.wait(inner, &self.sync.cv, deadline);
        }
    }

    /// Queries recorded `GetFrameStatisticsX` entries for `token` matching `mask`.
    ///
    /// Returns `(all_requested_present, entries)`.
    pub fn get_frame_statistics(
        &self,
        token: u64,
        mask: FrameStatMask,
    ) -> (bool, Vec<FrameStatistic>) {
        let mut inner = self.sync.inner.lock();
        inner.retire(self.clock.now_us());
        let record = inner.records.iter().find(|r| r.token == token).copied();
        let mut out = Vec::with_capacity(3);
        let mut expected = 0usize;

        let mut push_if = |flag: FrameStatMask, present: bool, time_us: u64, pct: f32| {
            if !mask.contains(flag) {
                return;
            }
            expected += 1;
            if present {
                out.push(FrameStatistic {
                    stat_type: flag.0,
                    plane_index: 0,
                    token,
                    time_us,
                    percent_scanned: pct,
                });
            }
        };

        if let Some(rec) = record {
            push_if(FrameStatMask::FRAME_EVENT, true, rec.origin_us, 0.0);
            push_if(FrameStatMask::PRESENT, rec.presented, rec.present_us, 0.0);
            push_if(
                FrameStatMask::DISPLAY,
                rec.displayed,
                rec.display_us,
                rec.percent_scanned,
            );
        } else {
            for flag in [
                FrameStatMask::FRAME_EVENT,
                FrameStatMask::PRESENT,
                FrameStatMask::DISPLAY,
            ] {
                if mask.contains(flag) {
                    expected += 1;
                }
            }
        }

        let complete = !out.is_empty() && out.len() == expected;
        (complete, out)
    }

    /// Validates a frame token before queuing a present.
    pub fn check_present_token(&self, token: u64) -> Result<TokenIssue, PacerStatus> {
        let inner = self.sync.inner.lock();
        if inner.device_lost {
            return Err(PacerStatus::DeviceLost);
        }
        if inner.suspended || inner.shutdown {
            return Err(PacerStatus::InvalidState);
        }
        if token > self.tokens.issued() {
            return Err(PacerStatus::InvalidArg);
        }
        let issue = if token == 0 {
            TokenIssue::NullToken
        } else if token == inner.last_presented {
            TokenIssue::Repeated
        } else if token < inner.last_presented {
            TokenIssue::Stale
        } else {
            TokenIssue::None
        };
        Ok(issue)
    }

    /// Computes how late `token` is if presented right now.
    pub fn present_timing(&self, token: u64) -> PresentTiming {
        let mut inner = self.sync.inner.lock();
        if !inner.interval_set || inner.uncapped || token == 0 {
            return PresentTiming::default();
        }
        let now = self.clock.now_us();
        inner.retire(now);
        let mut timing = PresentTiming {
            late_us: 0,
            period_us: inner.period_us,
        };
        if !inner.pending.is_empty() {
            return timing;
        }
        if let Some(rec) = inner.records.iter().find(|r| r.token == token)
            && !rec.presented
            && token > inner.last_presented
            && now > rec.due_us
        {
            timing.late_us = now - rec.due_us;
        }
        timing
    }

    /// Records that a frame carrying `token` was committed for presentation.
    pub fn commit_present_token(&self, token: u64, sync: PresentSync) {
        let mut inner = self.sync.inner.lock();
        let now = self.clock.now_us();
        inner.retire(now);
        inner.record_present_timing(now, token);
        inner.last_presented = inner.last_presented.max(token);

        if !inner.interval_set || !inner.any_armed() || inner.uncapped {
            for rec in &mut inner.records {
                if rec.token == token {
                    rec.presented = true;
                    rec.displayed = true;
                    rec.present_us = now;
                    rec.display_us = now;
                }
            }
            return;
        }

        let queued_before = !inner.pending.is_empty();
        let mut flip = inner.queue_flip(now);
        let mut pct = 0.0f32;
        if sync == PresentSync::Immediate && !queued_before {
            flip = now;
            let late_us = inner
                .records
                .iter()
                .find(|r| r.token == token)
                .map(|r| now.saturating_sub(r.due_us))
                .unwrap_or(0);
            pct = scan_percent(late_us, inner.period_us);
            inner.immediate_presents += 1;
        }
        inner.pending.push_back(PendingFrame {
            token,
            flip_us: flip,
            percent_scanned: pct,
        });
        for rec in &mut inner.records {
            if rec.token == token {
                rec.presented = true;
                rec.present_us = now;
            }
        }
        inner.retire(now);
        self.sync.cv.notify_all();
    }

    /// Records a blank / untokened present (or minimized tick).
    pub fn note_untokened_present(&self) {
        let mut inner = self.sync.inner.lock();
        let now = self.clock.now_us();
        inner.record_present_timing(now, 0);
        if !inner.interval_set || !inner.any_armed() || inner.uncapped {
            return;
        }
        inner.retire(now);
        let flip = inner.queue_flip(now);
        inner.pending.push_back(PendingFrame {
            token: 0,
            flip_us: flip,
            percent_scanned: 0.0,
        });
        self.sync.cv.notify_all();
    }

    /// Updates minimized state and retires any due vblanks so title threads stay alive
    /// while `0x0` extent skips swapchain acquire/present.
    pub fn tick_minimized(&self, minimized: bool) {
        let mut inner = self.sync.inner.lock();
        inner.minimized = minimized;
        if minimized {
            inner.minimized_ticks += 1;
        }
        inner.retire(self.clock.now_us());
        self.sync.cv.notify_all();
    }

    /// Records an optional `VK_KHR_present_id` / `VK_KHR_present_wait` retirement measurement.
    pub fn record_present_wait_sample(&self, present_id: u64, wait_latency_us: u64) {
        let mut inner = self.sync.inner.lock();
        let s = &mut inner.present_wait_stats;
        s.last_completed_present_id = s.last_completed_present_id.max(present_id);
        s.last_wait_latency_us = wait_latency_us;
        s.samples += 1;
        if s.samples == 1 {
            s.ema_wait_latency_us = wait_latency_us as f64;
        } else {
            s.ema_wait_latency_us = 0.85 * s.ema_wait_latency_us + 0.15 * wait_latency_us as f64;
        }
    }

    /// Returns the optional `VK_KHR_present_wait` statistics snapshot.
    pub fn present_wait_stats(&self) -> PresentWaitStats {
        self.sync.inner.lock().present_wait_stats
    }

    /// Suspends presentation (`SuspendX`), clearing registrations and waking waiters.
    pub fn suspend(&self) {
        let mut inner = self.sync.inner.lock();
        inner.suspend_generation += 1;
        inner.suspended = true;
        inner.interval_set = false;
        inner.has_last_present = false;
        inner.event_armed = [false; FrameEventKind::COUNT];
        inner.pending.clear();
        self.sync.cv.notify_all();
    }

    /// Resumes presentation (`ResumeX`); caller must re-configure interval and events.
    pub fn resume(&self) {
        let mut inner = self.sync.inner.lock();
        inner.suspended = false;
        inner.interval_set = false;
        inner.event_armed = [false; FrameEventKind::COUNT];
        self.sync.cv.notify_all();
    }

    /// Marks the Vulkan device lost, immediately unblocking all waiters with `DeviceLost`.
    pub fn mark_device_lost(&self) {
        let mut inner = self.sync.inner.lock();
        inner.device_lost = true;
        inner.pending.clear();
        self.sync.cv.notify_all();
    }

    /// Signals clean shutdown and wakes all blocked waiters immediately.
    pub fn shutdown(&self) {
        let mut inner = self.sync.inner.lock();
        inner.shutdown = true;
        inner.pending.clear();
        self.sync.cv.notify_all();
    }

    /// Enables or disables uncapped mode (`LEONIDA_PRESENT_UNCAP`).
    pub fn set_uncapped(&self, uncapped: bool) {
        let mut inner = self.sync.inner.lock();
        inner.uncapped = uncapped;
        self.sync.cv.notify_all();
    }

    /// Returns `true` if uncapped mode is enabled.
    pub fn is_uncapped(&self) -> bool {
        self.sync.inner.lock().uncapped
    }

    /// Returns `true` if the pacer is currently suspended.
    pub fn is_suspended(&self) -> bool {
        self.sync.inner.lock().suspended
    }

    /// Returns `true` if device loss has been latched.
    pub fn is_device_lost(&self) -> bool {
        self.sync.inner.lock().device_lost
    }

    /// Returns `true` if an interval and at least one event are armed.
    pub fn is_registered(&self) -> bool {
        let inner = self.sync.inner.lock();
        inner.interval_set && inner.any_armed()
    }

    /// Returns the number of currently in-flight frames after retiring elapsed vblanks.
    pub fn frames_in_flight(&self) -> u32 {
        let mut inner = self.sync.inner.lock();
        inner.retire(self.clock.now_us());
        inner.pending.len() as u32
    }

    /// Returns the total count of tokens issued so far.
    pub fn tokens_issued(&self) -> u64 {
        self.tokens.issued()
    }

    /// Returns the shared [`FrameTokenSource`].
    pub fn token_source(&self) -> &Arc<FrameTokenSource> {
        &self.tokens
    }

    /// Returns the count of immediate (tearing) presents recorded.
    pub fn immediate_presents(&self) -> u64 {
        self.sync.inner.lock().immediate_presents
    }

    /// Returns the count of minimized ticks processed.
    pub fn minimized_ticks(&self) -> u64 {
        self.sync.inner.lock().minimized_ticks
    }

    /// Computes frame-interval and origin-to-present latency percentiles.
    pub fn pacing_summary(&self) -> FramePacingSummary {
        let (frames, target_interval_us, mut intervals, mut latencies) = {
            let inner = self.sync.inner.lock();
            let target = if inner.interval_set && !inner.uncapped {
                inner.period_us
            } else {
                0
            };
            (
                inner.presents_recorded,
                target,
                inner.interval_ring[..inner.interval_count].to_vec(),
                inner.latency_ring[..inner.latency_count].to_vec(),
            )
        };

        let percentile = |sorted: &[u64], pct: usize| -> u64 {
            if sorted.is_empty() {
                return 0;
            }
            let idx = (pct * sorted.len()).div_ceil(100).saturating_sub(1);
            sorted[idx.min(sorted.len() - 1)]
        };

        let mut out = FramePacingSummary {
            frames,
            target_interval_us,
            ..FramePacingSummary::default()
        };
        if !intervals.is_empty() {
            out.samples = intervals.len() as u64;
            let sum: f64 = intervals.iter().map(|&v| v as f64).sum();
            out.mean_us = sum / intervals.len() as f64;
            if out.target_interval_us != 0 {
                out.drift_us = out.mean_us - f64::from(out.target_interval_us);
            }
            intervals.sort_unstable();
            out.p50_us = percentile(&intervals, 50);
            out.p95_us = percentile(&intervals, 95);
            out.p99_us = percentile(&intervals, 99);
        }
        if !latencies.is_empty() {
            out.latency_samples = latencies.len() as u64;
            latencies.sort_unstable();
            out.latency_p50_us = percentile(&latencies, 50);
            out.latency_p95_us = percentile(&latencies, 95);
            out.latency_p99_us = percentile(&latencies, 99);
        }
        out
    }
}

impl<C: Clock> Drop for FramePacer<C> {
    fn drop(&mut self) {
        self.clock.set_wake(None);
        let mut inner = self.sync.inner.lock();
        inner.shutdown = true;
        self.sync.cv.notify_all();
        while inner.waiters > 0 {
            self.sync.cv.wait(&mut inner);
        }
    }
}


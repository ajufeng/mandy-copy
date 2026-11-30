//! Internal mutex-protected state for [`super::FramePacer`].

use std::collections::VecDeque;

use parking_lot::{Condvar, Mutex};

use super::types::{
    FRAME_PACING_WINDOW, FrameEventKind, FrameTokenSource, MAX_STAT_RECORDS, PresentWaitStats,
};

#[derive(Clone, Copy, Debug)]
pub(super) struct PendingFrame {
    pub(super) token: u64,
    pub(super) flip_us: u64,
    pub(super) percent_scanned: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct TokenRecord {
    pub(super) token: u64,
    pub(super) origin_us: u64,
    pub(super) present_us: u64,
    pub(super) display_us: u64,
    pub(super) due_us: u64,
    pub(super) percent_scanned: f32,
    pub(super) presented: bool,
    pub(super) displayed: bool,
}

/// Internal mutex-guarded state of [`crate::FramePacer`] (exposed only as opaque type for [`crate::Clock::wait`]).
pub struct PacerInner {
    pub(super) shutdown: bool,
    pub(super) device_lost: bool,
    pub(super) waiters: u32,
    pub(super) suspended: bool,
    pub(super) suspend_generation: u64,
    pub(super) interval_set: bool,
    pub(super) event_armed: [bool; FrameEventKind::COUNT],
    pub(super) uncapped: bool,
    pub(super) minimized: bool,
    pub(super) period_us: u32,
    pub(super) latency: u32,
    pub(super) event_offset_us: [u32; FrameEventKind::COUNT],
    pub(super) epoch_us: u64,
    pub(super) last_event_tick: [u64; FrameEventKind::COUNT],
    pub(super) last_presented: u64,
    pub(super) immediate_presents: u64,
    pub(super) presents_recorded: u64,
    pub(super) minimized_ticks: u64,
    pub(super) has_last_present: bool,
    pub(super) last_present_us: u64,
    pub(super) interval_ring: Vec<u64>,
    pub(super) interval_head: usize,
    pub(super) interval_count: usize,
    pub(super) latency_ring: Vec<u64>,
    pub(super) latency_head: usize,
    pub(super) latency_count: usize,
    pub(super) pending: VecDeque<PendingFrame>,
    pub(super) records: VecDeque<TokenRecord>,
    pub(super) present_wait_stats: PresentWaitStats,
}

impl PacerInner {
    pub(super) fn new() -> Self {
        Self {
            shutdown: false,
            device_lost: false,
            waiters: 0,
            suspended: false,
            suspend_generation: 0,
            interval_set: false,
            event_armed: [false; FrameEventKind::COUNT],
            uncapped: false,
            minimized: false,
            period_us: 0,
            latency: 1,
            event_offset_us: [0; FrameEventKind::COUNT],
            epoch_us: 0,
            last_event_tick: [0; FrameEventKind::COUNT],
            last_presented: 0,
            immediate_presents: 0,
            presents_recorded: 0,
            minimized_ticks: 0,
            has_last_present: false,
            last_present_us: 0,
            interval_ring: vec![0; FRAME_PACING_WINDOW],
            interval_head: 0,
            interval_count: 0,
            latency_ring: vec![0; FRAME_PACING_WINDOW],
            latency_head: 0,
            latency_count: 0,
            pending: VecDeque::new(),
            records: VecDeque::new(),
            present_wait_stats: PresentWaitStats::default(),
        }
    }

    pub(super) fn any_armed(&self) -> bool {
        self.event_armed.iter().any(|&a| a)
    }

    pub(super) fn retire(&mut self, now: u64) {
        while let Some(&front) = self.pending.front() {
            if front.flip_us > now {
                break;
            }
            if front.token != 0 {
                for rec in &mut self.records {
                    if rec.token == front.token {
                        rec.displayed = true;
                        rec.display_us = front.flip_us;
                        rec.percent_scanned = front.percent_scanned;
                    }
                }
            }
            self.pending.pop_front();
        }
    }

    pub(super) fn queue_flip(&mut self, now: u64) -> u64 {
        let cap = self.latency.max(1) as usize;
        if self.pending.len() >= cap {
            let mut flip = 0;
            while self.pending.len() >= cap {
                if let Some(dropped) = self.pending.pop_back() {
                    flip = dropped.flip_us;
                }
            }
            return flip;
        }
        let period = u64::from(self.period_us);
        let since = now.saturating_sub(self.epoch_us);
        let mut flip = self
            .epoch_us
            .saturating_add((since / period).saturating_add(1).saturating_mul(period));
        if let Some(back) = self.pending.back() {
            flip = flip.max(back.flip_us.saturating_add(period));
        }
        flip
    }

    pub(super) fn record_present_timing(&mut self, now: u64, token: u64) {
        self.presents_recorded += 1;
        if self.has_last_present && now >= self.last_present_us {
            self.interval_ring[self.interval_head] = now - self.last_present_us;
            self.interval_head = (self.interval_head + 1) % FRAME_PACING_WINDOW;
            if self.interval_count < FRAME_PACING_WINDOW {
                self.interval_count += 1;
            }
        }
        self.has_last_present = true;
        self.last_present_us = now;
        if token != 0
            && let Some(rec) = self.records.iter().find(|r| r.token == token)
            && now >= rec.origin_us
        {
            self.latency_ring[self.latency_head] = now - rec.origin_us;
            self.latency_head = (self.latency_head + 1) % FRAME_PACING_WINDOW;
            if self.latency_count < FRAME_PACING_WINDOW {
                self.latency_count += 1;
            }
        }
    }

    pub(super) fn issue_token(&mut self, tokens: &FrameTokenSource, origin_us: u64, due_us: u64) -> u64 {
        let tok = tokens.issue();
        self.records.push_back(TokenRecord {
            token: tok,
            origin_us,
            due_us,
            ..TokenRecord::default()
        });
        if self.records.len() > MAX_STAT_RECORDS {
            self.records.pop_front();
        }
        tok
    }
}

pub(super) struct SharedSync {
    pub(super) inner: Mutex<PacerInner>,
    pub(super) cv: Condvar,
}

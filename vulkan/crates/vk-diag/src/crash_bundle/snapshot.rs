//! Serializable diagnostic snapshots for breadcrumbs, scheduler stats, and device faults.

use serde::{Deserialize, Serialize};
use vk_backend::DeviceFaultReport;
use vk_replay::{
    BREADCRUMB_RING_CAPACITY, BreadcrumbEntry, BreadcrumbKind, BreadcrumbRing, BreadcrumbTracker,
    GpuBreadcrumbBackend,
};
use vk_scheduler::{ALL_QUEUE_ROLES, QUEUE_ROLE_COUNT, SchedulerStats};

use crate::api_ring::DiagQueueRole;

/// Serializable mirror of [`vk_replay::BreadcrumbKind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CapturedBreadcrumbKind {
    Empty,
    Draw,
    DrawIndexed,
    DrawIndirect,
    Dispatch,
    DispatchMesh,
    DispatchIndirect,
    Copy,
    Clear,
    XdxrBuild,
}

impl From<BreadcrumbKind> for CapturedBreadcrumbKind {
    fn from(k: BreadcrumbKind) -> Self {
        match k {
            BreadcrumbKind::Empty => Self::Empty,
            BreadcrumbKind::Draw => Self::Draw,
            BreadcrumbKind::DrawIndexed => Self::DrawIndexed,
            BreadcrumbKind::DrawIndirect => Self::DrawIndirect,
            BreadcrumbKind::Dispatch => Self::Dispatch,
            BreadcrumbKind::DispatchMesh => Self::DispatchMesh,
            BreadcrumbKind::DispatchIndirect => Self::DispatchIndirect,
            BreadcrumbKind::Copy => Self::Copy,
            BreadcrumbKind::Clear => Self::Clear,
            BreadcrumbKind::XdxrBuild => Self::XdxrBuild,
        }
    }
}

/// Serializable breadcrumb entry captured from [`vk_replay::BreadcrumbRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapturedBreadcrumbEntry {
    pub seq: u64,
    pub queue_role: Option<DiagQueueRole>,
    pub kind: CapturedBreadcrumbKind,
    pub list_generation: u64,
    pub command_index: u32,
    pub pipeline_id: u64,
    pub arg0: u32,
    pub arg1: u32,
}

impl From<BreadcrumbEntry> for CapturedBreadcrumbEntry {
    fn from(e: BreadcrumbEntry) -> Self {
        let queue_role = match e.queue_index {
            0 => Some(DiagQueueRole::Direct),
            1 => Some(DiagQueueRole::AsyncCompute),
            2 => Some(DiagQueueRole::AsyncCopy),
            3 => Some(DiagQueueRole::SparseBind),
            4 => Some(DiagQueueRole::Present),
            _ => None,
        };
        Self {
            seq: e.seq,
            queue_role,
            kind: e.kind.into(),
            list_generation: e.list_generation,
            command_index: e.command_index,
            pipeline_id: e.pipeline_id.0,
            arg0: e.arg0,
            arg1: e.arg1,
        }
    }
}

/// Per-queue last begun/finished GPU breadcrumb status.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueueBreadcrumbStatus {
    pub queue_role: DiagQueueRole,
    /// Last GPU-observed started marker sequence (low 32 bits), when GPU markers are active.
    pub gpu_started_seq: Option<u32>,
    /// Last GPU-observed finished marker sequence (low 32 bits), when GPU markers are active.
    pub gpu_finished_seq: Option<u32>,
    /// `true` when `gpu_started_seq != gpu_finished_seq` (indicates an in-flight/hung GPU op).
    pub in_flight_mismatch: bool,
    /// CPU ring entry matching `gpu_started_seq` (or latest CPU-recorded entry on this queue).
    pub last_begun: Option<CapturedBreadcrumbEntry>,
    /// CPU ring entry matching `gpu_finished_seq` (when available).
    pub last_finished: Option<CapturedBreadcrumbEntry>,
}

/// Complete diagnostic snapshot of GPU & CPU breadcrumbs across all 5 logical queues.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BreadcrumbSnapshot {
    /// Active GPU breadcrumb backend (`BufferMarker`, `DiagnosticCheckpoints`, or `CpuRingOnly`).
    pub backend: String,
    /// Latest monotonic sequence issued by [`BreadcrumbRing`].
    pub latest_seq: u64,
    /// Per-queue begun/finished marker status.
    pub queues: Vec<QueueBreadcrumbStatus>,
    /// Recent CPU breadcrumb entries in chronological (oldest-to-newest) order.
    pub recent_entries: Vec<CapturedBreadcrumbEntry>,
}

impl BreadcrumbSnapshot {
    /// Captures GPU markers and CPU ring entries from a live [`BreadcrumbTracker`].
    pub fn from_tracker(tracker: &BreadcrumbTracker, recent_limit: usize) -> Self {
        let backend = match tracker.backend() {
            GpuBreadcrumbBackend::BufferMarker => "BufferMarker",
            GpuBreadcrumbBackend::DiagnosticCheckpoints => "DiagnosticCheckpoints",
            GpuBreadcrumbBackend::CpuRingOnly => "CpuRingOnly",
        }
        .to_owned();
        let ring = tracker.ring();
        let (latest_seq, all_entries, recent) = collect_ring_snapshot(ring, recent_limit);

        let mut queues = Vec::with_capacity(QUEUE_ROLE_COUNT);
        for &role in &ALL_QUEUE_ROLES {
            let diag_role = DiagQueueRole::from(role);
            let pair = tracker.read_queue_markers(role);
            let (gpu_started_seq, gpu_finished_seq, in_flight_mismatch) = match pair {
                Some(p) => (Some(p.started), Some(p.finished), p.started != p.finished),
                None => (None, None, false),
            };
            let last_begun = match gpu_started_seq {
                Some(s) => find_entry_by_role_and_lo32(&all_entries, diag_role, s),
                None => find_latest_entry_for_role(&all_entries, diag_role),
            };
            let last_finished =
                gpu_finished_seq.and_then(|s| find_entry_by_role_and_lo32(&all_entries, diag_role, s));
            queues.push(QueueBreadcrumbStatus {
                queue_role: diag_role,
                gpu_started_seq,
                gpu_finished_seq,
                in_flight_mismatch,
                last_begun,
                last_finished,
            });
        }

        Self {
            backend,
            latest_seq,
            queues,
            recent_entries: recent,
        }
    }

    /// Captures a portable CPU-only snapshot from a [`BreadcrumbRing`].
    pub fn from_ring(ring: &BreadcrumbRing, recent_limit: usize) -> Self {
        let (latest_seq, all_entries, recent) = collect_ring_snapshot(ring, recent_limit);

        let mut queues = Vec::with_capacity(QUEUE_ROLE_COUNT);
        for &role in &ALL_QUEUE_ROLES {
            let diag_role = DiagQueueRole::from(role);
            let last_begun = find_latest_entry_for_role(&all_entries, diag_role);
            queues.push(QueueBreadcrumbStatus {
                queue_role: diag_role,
                gpu_started_seq: None,
                gpu_finished_seq: None,
                in_flight_mismatch: false,
                last_begun,
                last_finished: None,
            });
        }

        Self {
            backend: "CpuRingOnly".to_owned(),
            latest_seq,
            queues,
            recent_entries: recent,
        }
    }

    /// Returns `true` if any queue shows a begun-vs-finished GPU breadcrumb mismatch.
    pub fn has_mismatch(&self) -> bool {
        self.queues.iter().any(|q| q.in_flight_mismatch)
    }
}

/// Captures `latest_seq` once and collects all live ring entries (newest-first) plus the
/// chronological `recent_limit` tail from that same consistent `latest_seq`.
fn collect_ring_snapshot(
    ring: &BreadcrumbRing,
    recent_limit: usize,
) -> (u64, Vec<CapturedBreadcrumbEntry>, Vec<CapturedBreadcrumbEntry>) {
    let latest = ring.latest_seq();
    let max_scan = latest.min(BREADCRUMB_RING_CAPACITY as u64);
    let mut newest_first = Vec::with_capacity(max_scan as usize);
    for offset in 0..max_scan {
        if let Some(entry) = ring.get(latest - offset) {
            newest_first.push(CapturedBreadcrumbEntry::from(entry));
        }
    }
    let keep = recent_limit.min(newest_first.len());
    let mut recent = newest_first[..keep].to_vec();
    recent.reverse();
    (latest, newest_first, recent)
}

pub(crate) fn find_entry_by_role_and_lo32(
    newest_first: &[CapturedBreadcrumbEntry],
    role: DiagQueueRole,
    lo32: u32,
) -> Option<CapturedBreadcrumbEntry> {
    if lo32 == 0 {
        return None;
    }
    newest_first
        .iter()
        .find(|e| e.queue_role == Some(role) && (e.seq as u32) == lo32)
        .copied()
}

fn find_latest_entry_for_role(
    newest_first: &[CapturedBreadcrumbEntry],
    role: DiagQueueRole,
) -> Option<CapturedBreadcrumbEntry> {
    newest_first
        .iter()
        .find(|e| e.queue_role == Some(role))
        .copied()
}

/// Summary of one held `WaitValue` or fence gate pending inside `vk-scheduler`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingGateSummary {
    pub queue_role: DiagQueueRole,
    pub target_va: u64,
    pub expected_value: u64,
    pub mask: u64,
    pub compare_op: String,
    pub held_ms: u64,
    pub note: String,
}

/// Serializable mirror of [`vk_scheduler::GateStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateStatsSummary {
    pub satisfied_immediately: u64,
    pub satisfied_by_cpu_poll: u64,
    pub satisfied_by_gpu_relay: u64,
    pub cycle_releases: u64,
    pub present_blocked_releases: u64,
    pub watchdog_releases: u64,
    pub value_wait_budget_releases: u64,
    pub budget_demotions: u64,
    pub budget_restorations: u64,
    pub quiescence_heuristic_releases: u64,
    pub tainted: bool,
}

/// Serializable snapshot of [`vk_scheduler::SchedulerStats`] plus pending gate details.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerSummary {
    pub gates: GateStatsSummary,
    pub pending_ops: usize,
    pub total_work_submits: u64,
    pub total_sparse_submits: u64,
    pub last_submitted: [u64; QUEUE_ROLE_COUNT],
    pub last_completed: [u64; QUEUE_ROLE_COUNT],
    pub pending_gates: Vec<PendingGateSummary>,
}

impl SchedulerSummary {
    /// Constructs a [`SchedulerSummary`] from `vk-scheduler`'s [`SchedulerStats`].
    pub fn from_stats(stats: SchedulerStats, pending_gates: Vec<PendingGateSummary>) -> Self {
        let g = stats.gates;
        Self {
            gates: GateStatsSummary {
                satisfied_immediately: g.satisfied_immediately,
                satisfied_by_cpu_poll: g.satisfied_by_cpu_poll,
                satisfied_by_gpu_relay: g.satisfied_by_gpu_relay,
                cycle_releases: g.cycle_releases,
                present_blocked_releases: g.present_blocked_releases,
                watchdog_releases: g.watchdog_releases,
                value_wait_budget_releases: g.value_wait_budget_releases,
                budget_demotions: g.budget_demotions,
                budget_restorations: g.budget_restorations,
                quiescence_heuristic_releases: g.quiescence_heuristic_releases,
                tainted: g.is_tainted(),
            },
            pending_ops: stats.pending_ops,
            total_work_submits: stats.total_work_submits,
            total_sparse_submits: stats.total_sparse_submits,
            last_submitted: stats.last_submitted,
            last_completed: stats.last_completed,
            pending_gates,
        }
    }
}

/// Serializable record from `VkDeviceFaultAddressInfoEXT`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceFaultAddressSummary {
    pub address_type: String,
    pub reported_address: u64,
    pub address_precision: u64,
}

/// Serializable record from `VkDeviceFaultVendorInfoEXT`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceFaultVendorSummary {
    pub description: String,
    pub fault_code: u64,
    pub fault_data: u64,
}

/// Serializable snapshot of [`vk_backend::DeviceFaultReport`] (`VK_EXT_device_fault`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceFaultSummary {
    pub description: String,
    pub address_infos: Vec<DeviceFaultAddressSummary>,
    pub vendor_infos: Vec<DeviceFaultVendorSummary>,
}

impl From<&DeviceFaultReport> for DeviceFaultSummary {
    fn from(report: &DeviceFaultReport) -> Self {
        let address_infos = report
            .address_infos
            .iter()
            .map(|a| DeviceFaultAddressSummary {
                address_type: format!("{:?}", a.address_type),
                reported_address: a.reported_address,
                address_precision: a.address_precision,
            })
            .collect();
        let vendor_infos = report
            .vendor_infos
            .iter()
            .map(|v| DeviceFaultVendorSummary {
                description: c_char_slice_to_string(&v.description),
                fault_code: v.vendor_fault_code,
                fault_data: v.vendor_fault_data,
            })
            .collect();
        Self {
            description: report.description.clone(),
            address_infos,
            vendor_infos,
        }
    }
}

fn c_char_slice_to_string(chars: &[std::ffi::c_char]) -> String {
    let bytes: Vec<u8> = chars
        .iter()
        .map(|&c| c as u8)
        .take_while(|&b| b != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}


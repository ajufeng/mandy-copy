//! 10-second memory breakdown line (`LEONIDA_MEM_LINE_10S=1`; off by default).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Soft cap on DXGI non-local (shared) VRAM usage in bytes
/// (`LEONIDA_SHARED_VRAM_CAP_MB`; 0 / unset: off).
pub(crate) fn shared_vram_cap_bytes() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("LEONIDA_SHARED_VRAM_CAP_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb > 0)
            .map(|mb| mb << 20)
    })
}

/// Whether DXGI shared VRAM usage (`memory[3]`) has reached or exceeded `cap`.
pub(crate) fn shared_vram_pressured(memory: Option<[u64; 4]>, cap: Option<u64>) -> bool {
    matches!((memory, cap), (Some([_, _, _, shared]), Some(limit)) if shared >= limit)
}

fn mem_line_10s_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_MEM_LINE_10S").is_some_and(|v| v == "1"))
}

fn mem_line_10s_due(now_ms: u64, last_ms: u64) -> bool {
    now_ms >= last_ms.saturating_add(10_000)
}

fn process_memory_bytes() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

pub(super) fn tick(now: u64) {
    if !mem_line_10s_on() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let last = LAST.load(Ordering::Relaxed);
    if !mem_line_10s_due(now, last)
        || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err()
    {
        return;
    }
    let (working, private) = process_memory_bytes();
    let ram_free = super::available_physical_ram().unwrap_or(0);
    let [vram_budget, vram_used, shared_budget, shared_used] =
        super::host().and_then(|h| h.video_memory()).unwrap_or_default();
    let [shadows_n, shadows_b, win_pc_n, win_pc_b, win_bar_b, win_card_b] = crate::shadow::mem_line_stats();
    let [win_reused_n, win_reused_b] = crate::shadow::window_reused_stats();
    let [pool_tex_mb, pool_tex_held_mb, pool_stg_mb] = crate::pool::mem_line_stats();
    let [small_up_mb, small_sh_mb, small_up_held_mb, small_sh_held_mb] = crate::pool::small::mem_line_stats();
    let tex_n = crate::resource::KINDS[0].load(Ordering::Relaxed);
    let tex_b = crate::resource::KINDS[1].load(Ordering::Relaxed) + crate::tiles::given_total();
    let title_other_b = private.saturating_sub(shared_used);
    tracing::info!(
        "mem10s: private={} MB (ws={} MB, ram_free={} MB, title_other~={} MB) | \
         vram_ded={}/{} MB, vram_shared={}/{} MB | \
         shadows={} ({} MB) | \
         win_pc_live={} ({} MB), win_reused={} ({} MB), win_bar={} MB, win_card={} MB | \
         textures={} ({} MB) | \
         pools: tex={}/{} MB, staging={} MB, small_shared={}/{} MB, small_upload={}/{} MB",
        private >> 20,
        working >> 20,
        ram_free >> 20,
        title_other_b >> 20,
        vram_used >> 20,
        vram_budget >> 20,
        shared_used >> 20,
        shared_budget >> 20,
        shadows_n,
        shadows_b >> 20,
        win_pc_n,
        win_pc_b >> 20,
        win_reused_n,
        win_reused_b >> 20,
        win_bar_b >> 20,
        win_card_b >> 20,
        tex_n,
        tex_b >> 20,
        pool_tex_mb,
        pool_tex_held_mb,
        pool_stg_mb,
        small_sh_mb,
        small_sh_held_mb,
        small_up_mb,
        small_up_held_mb,
    );
}

#[cfg(test)]
mod tests {
    use super::{mem_line_10s_due, shared_vram_pressured};

    #[test]
    fn shared_vram_pressured_checks_non_local_usage_against_cap() {
        const GIB: u64 = 1 << 30;
        let mem = Some([15 * GIB, 12 * GIB, 16 * GIB, 4 * GIB]);
        assert!(!shared_vram_pressured(mem, None));
        assert!(!shared_vram_pressured(None, Some(4 * GIB)));
        assert!(!shared_vram_pressured(mem, Some(5 * GIB)));
        assert!(shared_vram_pressured(mem, Some(4 * GIB)));
        assert!(shared_vram_pressured(mem, Some(3 * GIB)));
    }

    #[test]
    fn mem_line_10s_respects_ten_second_interval() {
        assert!(!mem_line_10s_due(9_999, 0));
        assert!(mem_line_10s_due(10_000, 0));
        assert!(!mem_line_10s_due(15_000, 10_000));
        assert!(mem_line_10s_due(20_000, 10_000));
        assert!(!mem_line_10s_due(u64::MAX - 1, u64::MAX - 5));
    }
}

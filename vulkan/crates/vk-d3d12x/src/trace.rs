//! Zero-overhead opt-in `LEONIDA_VK_TRACE_D3D12=1` stderr diagnostics for `vk-d3d12x`.
//!
//! Disabled by default (single `OnceLock<u8>` branch with zero heap allocation). When enabled,
//! logs COM device/queue/heap/resource/PSO calls and any unimplemented COM vtable slots to stderr
//! for native bring-up diagnostics.

use std::sync::OnceLock;

use parking_lot::Mutex;
use rustc_hash::FxHashSet;

/// Returns the configured trace verbosity level from `LEONIDA_VK_TRACE_D3D12` (`0` = off,
/// `1` = device/queue/resource/PSO, `2` = verbose including command-list recording calls).
#[inline]
pub fn d3d12_trace_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let Ok(v) = std::env::var("LEONIDA_VK_TRACE_D3D12") else {
            return 0;
        };
        if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("false") {
            0
        } else {
            v.parse::<u8>().unwrap_or(1)
        }
    })
}

/// Returns `true` when `LEONIDA_VK_TRACE_D3D12` is set to a truthy non-zero value.
#[inline]
pub fn d3d12_trace_enabled() -> bool {
    d3d12_trace_level() >= 1
}

/// Returns `true` when `LEONIDA_VK_TRACE_D3D12` is set to `>= 2`.
#[inline]
pub fn d3d12_trace_verbose() -> bool {
    d3d12_trace_level() >= 2
}

/// Logs a deduplicated warning the first time an unimplemented `(class_name, slot)` vtable entry
/// is invoked, and always prints to stderr when `LEONIDA_VK_TRACE_D3D12=1`.
pub(crate) fn note_unimplemented_slot(class_name: &'static str, slot: usize, a0: usize, a1: usize, a2: usize, a3: usize) {
    static SEEN: OnceLock<Mutex<FxHashSet<(&'static str, usize)>>> = OnceLock::new();
    let first = SEEN
        .get_or_init(|| Mutex::new(FxHashSet::default()))
        .lock()
        .insert((class_name, slot));
    if d3d12_trace_enabled() {
        eprintln!(
            "[d3d12x] UNIMPL {class_name}::slot({slot}) args=({a0:#x}, {a1:#x}, {a2:#x}, {a3:#x})"
        );
    } else if first {
        tracing::warn!(
            class = class_name,
            slot,
            a0 = format_args!("{a0:#x}"),
            a1 = format_args!("{a1:#x}"),
            a2 = format_args!("{a2:#x}"),
            a3 = format_args!("{a3:#x}"),
            "unimplemented D3D12-X COM vtable slot called"
        );
    }
}

/// Emits a formatted stderr trace line only when `LEONIDA_VK_TRACE_D3D12` is `>= 1`.
#[macro_export]
macro_rules! d3d12_trace {
    ($($arg:tt)*) => {
        if $crate::trace::d3d12_trace_enabled() {
            eprintln!("[d3d12x] {}", format_args!($($arg)*));
        }
    };
}

/// Emits a formatted stderr trace line only when `LEONIDA_VK_TRACE_D3D12` is `>= 2`.
#[macro_export]
macro_rules! d3d12_trace_v {
    ($($arg:tt)*) => {
        if $crate::trace::d3d12_trace_verbose() {
            eprintln!("[d3d12x] {}", format_args!($($arg)*));
        }
    };
}

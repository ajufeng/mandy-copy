//! Lock-free, async-signal-safe HLE API call trace ring and opt-in live call logger.
//!
//! Records the most recent [`HLE_TRACE_RING_LEN`] (64) Win32/UCRT/Xbox/D3D12 HLE API invocations
//! in a fixed-size atomic ring buffer with ~zero steady-state overhead, zero heap allocations,
//! and zero locks on the recording/reading paths so unhandled-trap signal handlers can dump recent
//! HLE activity safely to stderr.
//!
//! Setting `LEONIDA_VK_TRACE_API=1` (or `true`/`yes`) enables live per-call tracing to stderr
//! (never stdout, preserving `--json` output).

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use parking_lot::Mutex;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use rustc_hash::FxHashMap;

use crate::host_state::current_tid_u32;

/// Number of entries retained in the lock-free HLE API call ring buffer (power of two).
pub const HLE_TRACE_RING_LEN: usize = 64;

const RING_MASK: usize = HLE_TRACE_RING_LEN - 1;
const MAX_SLOT_NAME_BYTES: usize = 64;
/// Maximum number of unique `(dll!sym, target)` pairs wrapped by static `.text` trace stubs.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const MAX_TRACE_THUNK_SLOTS: usize = 2048;

/// One snapshot record read from the lock-free HLE API trace ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HleTraceEntry {
    /// Monotonic 1-based sequence number.
    pub seq: u64,
    /// Calling OS/guest thread ID.
    pub tid: u32,
    /// API symbol name (`dll!Symbol` or `Symbol`).
    pub name: String,
    /// Primary Win64 argument (`RCX`) or context value.
    pub arg0: u64,
    /// Secondary Win64 argument (`RDX`) or return/status value.
    pub status: u64,
}

struct RingSlot {
    /// Odd while being written; even `seq * 2` when committed and readable.
    stamp: AtomicU64,
    name_ptr: AtomicPtr<u8>,
    name_len: AtomicUsize,
    tid: AtomicU32,
    arg0: AtomicU64,
    status: AtomicU64,
}

impl RingSlot {
    const fn new() -> Self {
        Self {
            stamp: AtomicU64::new(0),
            name_ptr: AtomicPtr::new(std::ptr::null_mut()),
            name_len: AtomicUsize::new(0),
            tid: AtomicU32::new(0),
            arg0: AtomicU64::new(0),
            status: AtomicU64::new(0),
        }
    }
}

static TRACE_CURSOR: AtomicU64 = AtomicU64::new(0);
static TRACE_RING: [RingSlot; HLE_TRACE_RING_LEN] = [const { RingSlot::new() }; HLE_TRACE_RING_LEN];

/// Cached `LEONIDA_VK_TRACE_API` env state: `0 = uninit`, `1 = disabled`, `2 = enabled`.
static LIVE_TRACE_MODE: AtomicU8 = AtomicU8::new(0);

/// Returns whether live stderr HLE API tracing (`LEONIDA_VK_TRACE_API=1`) is enabled.
#[inline]
pub fn live_api_trace_enabled() -> bool {
    match LIVE_TRACE_MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => refresh_live_api_trace_from_env(),
    }
}

/// Re-reads `LEONIDA_VK_TRACE_API` from the process environment (useful for tests).
pub fn refresh_live_api_trace_from_env() -> bool {
    let enabled = std::env::var("LEONIDA_VK_TRACE_API")
        .ok()
        .is_some_and(|v| {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("yes")
        });
    LIVE_TRACE_MODE.store(if enabled { 2 } else { 1 }, Ordering::Release);
    enabled
}

/// Explicitly overrides live stderr HLE API tracing state (returns previous value).
pub fn set_live_api_trace_enabled(enabled: bool) -> bool {
    let prev = live_api_trace_enabled();
    LIVE_TRACE_MODE.store(if enabled { 2 } else { 1 }, Ordering::Release);
    prev
}

/// Clears all recorded entries in the lock-free HLE API trace ring (primarily for unit tests).
pub fn clear_hle_trace_ring() {
    for slot in &TRACE_RING {
        slot.stamp.store(0, Ordering::Release);
        slot.name_ptr.store(std::ptr::null_mut(), Ordering::Relaxed);
        slot.name_len.store(0, Ordering::Relaxed);
    }
}

/// Records one HLE API call into the lock-free 64-entry ring buffer and emits a stderr trace line
/// when `LEONIDA_VK_TRACE_API=1` is active.
///
/// Strictly zero heap allocations and zero locks.
#[inline]
pub fn record_hle_call(name: &'static str, arg0: u64, status: u64) {
    record_hle_call_raw(name.as_ptr(), name.len(), current_tid_u32(), arg0, status);
}

#[inline]
fn record_hle_call_raw(name_ptr: *const u8, name_len: usize, tid: u32, arg0: u64, status: u64) {
    let seq = TRACE_CURSOR.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let slot = &TRACE_RING[(seq as usize) & RING_MASK];
    // Mark slot in-progress (odd stamp) before writing payload fields, then commit even stamp.
    let in_prog = seq.wrapping_mul(2).wrapping_sub(1);
    let done = seq.wrapping_mul(2);
    slot.stamp.store(in_prog, Ordering::Release);
    std::sync::atomic::fence(Ordering::Release);
    slot.name_ptr.store(name_ptr.cast_mut(), Ordering::Relaxed);
    slot.name_len.store(name_len, Ordering::Relaxed);
    slot.tid.store(tid, Ordering::Relaxed);
    slot.arg0.store(arg0, Ordering::Relaxed);
    slot.status.store(status, Ordering::Relaxed);
    slot.stamp.store(done, Ordering::Release);

    if LIVE_TRACE_MODE.load(Ordering::Relaxed) == 2 {
        emit_live_trace_line(seq, tid, name_ptr, name_len, arg0, status);
    }
}

/// Writes one live trace line directly to stderr without heap allocations or locks.
fn emit_live_trace_line(
    seq: u64,
    tid: u32,
    name_ptr: *const u8,
    name_len: usize,
    arg0: u64,
    status: u64,
) {
    let mut buf = StackBuf::<256>::new();
    buf.push_bytes(b"[hle-api #");
    buf.push_u64_dec(seq);
    buf.push_bytes(b" tid=");
    buf.push_u64_dec(u64::from(tid));
    buf.push_bytes(b"] ");
    if !name_ptr.is_null() && name_len > 0 {
        let len = name_len.min(MAX_SLOT_NAME_BYTES);
        // SAFETY: `name_ptr` points to static or immutable interned ASCII bytes of length >= `len`.
        let bytes = unsafe { std::slice::from_raw_parts(name_ptr, len) };
        buf.push_bytes(bytes);
    } else {
        buf.push_bytes(b"<unknown>");
    }
    buf.push_bytes(b" arg0=0x");
    buf.push_u64_hex(arg0);
    buf.push_bytes(b" arg1=0x");
    buf.push_u64_hex(status);
    buf.push_bytes(b"\n");
    write_stderr_raw(buf.as_bytes());
}

/// Snapshots up to the last `max_entries` (clamped to [`HLE_TRACE_RING_LEN`]) recorded HLE calls
/// in chronological (oldest-to-newest) order.
pub fn snapshot_recent_hle_calls(max_entries: usize) -> Vec<HleTraceEntry> {
    let want = max_entries.min(HLE_TRACE_RING_LEN);
    let head = TRACE_CURSOR.load(Ordering::Acquire);
    if head == 0 || want == 0 {
        return Vec::new();
    }
    let start = head.saturating_sub(want as u64).saturating_add(1);
    let mut out = Vec::with_capacity(want);
    for seq in start..=head {
        if let Some((tid, bytes, len, arg0, status)) = read_slot_lock_free(seq) {
            let name = String::from_utf8_lossy(&bytes[..len]).into_owned();
            out.push(HleTraceEntry {
                seq,
                tid,
                name,
                arg0,
                status,
            });
        }
    }
    out
}

/// Async-signal-safe helper reading a committed ring slot into stack storage (zero allocs/locks).
fn read_slot_lock_free(seq: u64) -> Option<(u32, [u8; MAX_SLOT_NAME_BYTES], usize, u64, u64)> {
    let slot = &TRACE_RING[(seq as usize) & RING_MASK];
    let expected = seq.wrapping_mul(2);
    let s1 = slot.stamp.load(Ordering::Acquire);
    if s1 != expected || expected == 0 {
        return None;
    }
    let name_ptr = slot.name_ptr.load(Ordering::Relaxed);
    let name_len = slot.name_len.load(Ordering::Relaxed).min(MAX_SLOT_NAME_BYTES);
    let tid = slot.tid.load(Ordering::Relaxed);
    let arg0 = slot.arg0.load(Ordering::Relaxed);
    let status = slot.status.load(Ordering::Relaxed);
    // Validate the seqlock stamp BEFORE dereferencing `(name_ptr, name_len)` so a concurrent
    // writer swapping a shorter `&'static str` can never cause a torn out-of-bounds read.
    std::sync::atomic::fence(Ordering::Acquire);
    let s2 = slot.stamp.load(Ordering::Relaxed);
    if s2 != expected {
        return None;
    }
    let mut name_buf = [0u8; MAX_SLOT_NAME_BYTES];
    if !name_ptr.is_null() && name_len > 0 {
        // SAFETY: `s1 == s2 == expected` confirms `(name_ptr, name_len)` are a consistent pair
        // from a single `&'static str` / arena-pinned interned string valid for process lifetime.
        let src = unsafe { std::slice::from_raw_parts(name_ptr, name_len) };
        name_buf[..name_len].copy_from_slice(src);
    }
    Some((tid, name_buf, name_len, arg0, status))
}

/// Async-signal-safe stderr dump of the last `max_entries` HLE API calls (zero allocs, zero locks).
pub(crate) fn dump_recent_hle_calls_signal_safe(max_entries: usize) {
    let want = max_entries.min(HLE_TRACE_RING_LEN);
    let head = TRACE_CURSOR.load(Ordering::Acquire);
    let mut hdr = StackBuf::<128>::new();
    hdr.push_bytes(b"  last_hle_calls (total=");
    hdr.push_u64_dec(head);
    hdr.push_bytes(b"):\n");
    write_stderr_raw(hdr.as_bytes());
    if head == 0 || want == 0 {
        write_stderr_raw(b"    <none>\n");
        return;
    }
    let start = head.saturating_sub(want as u64).saturating_add(1);
    let mut printed = 0usize;
    for seq in start..=head {
        if let Some((tid, name_buf, name_len, arg0, status)) = read_slot_lock_free(seq) {
            let mut line = StackBuf::<256>::new();
            line.push_bytes(b"    #");
            line.push_u64_dec(seq);
            line.push_bytes(b" tid=");
            line.push_u64_dec(u64::from(tid));
            line.push_bytes(b" ");
            if name_len > 0 {
                line.push_bytes(&name_buf[..name_len]);
            } else {
                line.push_bytes(b"<unknown>");
            }
            line.push_bytes(b" (rcx=0x");
            line.push_u64_hex(arg0);
            line.push_bytes(b", rdx=0x");
            line.push_u64_hex(status);
            line.push_bytes(b")\n");
            write_stderr_raw(line.as_bytes());
            printed += 1;
        }
    }
    if printed == 0 {
        write_stderr_raw(b"    <none>\n");
    }
}

/// Fixed-capacity stack byte buffer for async-signal-safe formatting.
pub(crate) struct StackBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackBuf<N> {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            buf: [0; N],
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    #[inline]
    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) {
        let avail = N.saturating_sub(self.len);
        let take = bytes.len().min(avail);
        self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
        self.len += take;
    }

    pub(crate) fn push_u64_dec(&mut self, mut val: u64) {
        let mut tmp = [0u8; 20];
        let mut i = tmp.len();
        if val == 0 {
            self.push_bytes(b"0");
            return;
        }
        while val > 0 {
            i -= 1;
            tmp[i] = b'0' + (val % 10) as u8;
            val /= 10;
        }
        self.push_bytes(&tmp[i..]);
    }

    pub(crate) fn push_u64_hex(&mut self, val: u64) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut tmp = [0u8; 16];
        for (i, slot) in tmp.iter_mut().enumerate() {
            let nibble = ((val >> ((15 - i) * 4)) & 0xF) as usize;
            *slot = HEX[nibble];
        }
        // Trim leading zeros while keeping at least 1 digit.
        let first_nz = tmp.iter().position(|&b| b != b'0').unwrap_or(15);
        self.push_bytes(&tmp[first_nz..]);
    }

    pub(crate) fn push_u32_hex_padded(&mut self, val: u32) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut tmp = [0u8; 8];
        for (i, slot) in tmp.iter_mut().enumerate() {
            let nibble = ((val >> ((7 - i) * 4)) & 0xF) as usize;
            *slot = HEX[nibble];
        }
        self.push_bytes(&tmp);
    }

    pub(crate) fn push_u64_hex_padded(&mut self, val: u64) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut tmp = [0u8; 16];
        for (i, slot) in tmp.iter_mut().enumerate() {
            let nibble = ((val >> ((15 - i) * 4)) & 0xF) as usize;
            *slot = HEX[nibble];
        }
        self.push_bytes(&tmp);
    }
}

/// Writes `bytes` directly to stderr (`fd = 2`) using async-signal-safe `libc::write` on Linux.
#[inline]
pub(crate) fn write_stderr_raw(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        let mut written = 0usize;
        while written < bytes.len() {
            // SAFETY: `libc::write` to fd 2 is strictly async-signal-safe and `bytes` is valid.
            let rc = unsafe {
                libc::write(
                    libc::STDERR_FILENO,
                    bytes[written..].as_ptr().cast(),
                    bytes.len() - written,
                )
            };
            if rc > 0 {
                written += rc as usize;
            } else {
                break;
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        use std::io::Write;
        let _ = std::io::stderr().write_all(bytes);
    }
}

// ---- Static `.text` W^X Win64-ABI tail-call tracing thunks (Linux x86-64 only) ----

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct ThunkSlot {
    target: AtomicUsize,
    name_len: AtomicUsize,
    name_bytes: UnsafeCell<[u8; MAX_SLOT_NAME_BYTES]>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
// SAFETY: `name_bytes` is written once under `THUNK_REG_LOCK` before `target` is published with
// `Ordering::Release`, and only read after `target.load(Ordering::Acquire) != 0`.
unsafe impl Sync for ThunkSlot {}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl ThunkSlot {
    const fn new() -> Self {
        Self {
            target: AtomicUsize::new(0),
            name_len: AtomicUsize::new(0),
            name_bytes: UnsafeCell::new([0; MAX_SLOT_NAME_BYTES]),
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
struct ThunkRegistry {
    next_slot: usize,
    by_key: FxHashMap<(usize, String), usize>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
static THUNK_SLOTS: [ThunkSlot; MAX_TRACE_THUNK_SLOTS] =
    [const { ThunkSlot::new() }; MAX_TRACE_THUNK_SLOTS];

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
static THUNK_REG_LOCK: std::sync::OnceLock<Mutex<ThunkRegistry>> = std::sync::OnceLock::new();

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[unsafe(no_mangle)]
extern "win64" fn __leonida_vk_hle_trace_dispatch(sym_id: u32, arg0: u64, arg1: u64) -> usize {
    let idx = sym_id as usize;
    if idx >= MAX_TRACE_THUNK_SLOTS {
        return 0;
    }
    let slot = &THUNK_SLOTS[idx];
    let target = slot.target.load(Ordering::Acquire);
    if target == 0 {
        return 0;
    }
    let name_len = slot.name_len.load(Ordering::Relaxed);
    // SAFETY: `name_bytes` was written once before `target` was published with `Release`,
    // and we observed `target != 0` with `Acquire`.
    let name_ptr = unsafe { (*slot.name_bytes.get()).as_ptr() };
    let tid = {
        // SAFETY: `SYS_gettid` is always safe and avoids Rust TLS access if called early.
        let raw = unsafe { libc::syscall(libc::SYS_gettid) };
        if raw > 0 && raw <= i64::from(u32::MAX) {
            raw as u32
        } else {
            0
        }
    };
    record_hle_call_raw(name_ptr, name_len, tid, arg0, arg1);
    target
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
core::arch::global_asm!(
    ".section .text.hle_trace_stubs,\"ax\",@progbits",
    ".p2align 4",
    "__leonida_vk_hle_trace_trampoline:",
    // Entry from Win64 `call [iat]`: `rsp % 16 == 8`, `r10d = sym_id`.
    // Use `extern \"win64\"` for `__leonida_vk_hle_trace_dispatch` so rustc preserves ALL Win64
    // non-volatile registers (`rbx, rbp, rdi, rsi, r12..r15, xmm6..xmm15`) automatically.
    "pushfq",
    "push rax",
    "push rcx",
    "push rdx",
    "push r8",
    "push r9",
    // 6 pushes = 48 bytes (`rsp % 16 == 8`); `sub rsp, 104` aligns `rsp % 16 == 0` with
    // `[rsp + 0x00..0x20]` Win64 shadow space and `[rsp + 0x20..0x60]` for `xmm0..xmm3`.
    "sub rsp, 104",
    "movaps [rsp + 0x20], xmm0",
    "movaps [rsp + 0x30], xmm1",
    "movaps [rsp + 0x40], xmm2",
    "movaps [rsp + 0x50], xmm3",
    "mov r8, rdx",
    "mov rdx, rcx",
    "mov ecx, r10d",
    "call __leonida_vk_hle_trace_dispatch",
    "mov r11, rax",
    "movaps xmm3, [rsp + 0x50]",
    "movaps xmm2, [rsp + 0x40]",
    "movaps xmm1, [rsp + 0x30]",
    "movaps xmm0, [rsp + 0x20]",
    "add rsp, 104",
    "pop r9",
    "pop r8",
    "pop rdx",
    "pop rcx",
    "pop rax",
    "popfq",
    "jmp r11",
    ".p2align 4",
    "__leonida_vk_hle_trace_stub_table:",
    ".set __hle_stub_idx, 0",
    ".rept 2048",
    "mov r10d, __hle_stub_idx",
    "jmp __leonida_vk_hle_trace_trampoline",
    ".p2align 4",
    ".set __hle_stub_idx, __hle_stub_idx + 1",
    ".endr",
    ".previous",
);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe extern "C" {
    static __leonida_vk_hle_trace_stub_table: [u8; MAX_TRACE_THUNK_SLOTS * 16];
}

/// Wraps a resolved `extern "win64"` shim address in a pure-`.text` W^X tail-call tracing stub
/// that records `(dll!sym, rcx, rdx)` into the lock-free trace ring before jumping to `target`.
///
/// Symbols that inspect exact entry register/stack state without indirection (e.g.
/// `RtlCaptureContext`) are returned unmodified. Falls back cleanly to `target` if the static
/// stub table is full or on non-Linux-x86-64 targets.
pub fn wrap_resolved_export(dll: &str, symbol: &str, target: usize) -> usize {
    if target == 0 || symbol == "RtlCaptureContext" {
        return target;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        // Initialize env cache eagerly during IAT resolution (off hot call path).
        let _ = live_api_trace_enabled();
        let label = format!("{dll}!{symbol}");
        let reg_mutex = THUNK_REG_LOCK.get_or_init(|| {
            Mutex::new(ThunkRegistry {
                next_slot: 0,
                by_key: FxHashMap::default(),
            })
        });
        let mut reg = reg_mutex.lock();
        if let Some(&stub_addr) = reg.by_key.get(&(target, label.clone())) {
            return stub_addr;
        }
        if reg.next_slot >= MAX_TRACE_THUNK_SLOTS {
            return target;
        }
        let idx = reg.next_slot;
        reg.next_slot += 1;

        let slot = &THUNK_SLOTS[idx];
        let label_bytes = label.as_bytes();
        let copy_len = label_bytes.len().min(MAX_SLOT_NAME_BYTES);
        // SAFETY: Exclusive write to unused `THUNK_SLOTS[idx]` under `THUNK_REG_LOCK` before
        // publishing `slot.target` with `Ordering::Release`.
        unsafe {
            let dst = &mut *slot.name_bytes.get();
            dst[..copy_len].copy_from_slice(&label_bytes[..copy_len]);
        }
        slot.name_len.store(copy_len, Ordering::Relaxed);
        slot.target.store(target, Ordering::Release);

        // SAFETY: Taking address of static `.text` stub table entry `idx * 16` (within 2048 slots).
        let base = unsafe { __leonida_vk_hle_trace_stub_table.as_ptr() as usize };
        let stub_addr = base + idx * 16;
        reg.by_key.insert((target, label), stub_addr);
        stub_addr
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let _ = (dll, symbol);
        target
    }
}

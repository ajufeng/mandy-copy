//! Native Linux x86-64 **`extern "win64"`** `chad.dll` (Custom Hardware Audio DSP) shim:
//! - `XDspConnectWithMaximumStreamLimit`
//! - `XDspDisconnect`
//! - `XDspActivate`
//! - `XDspDeactivate`
//! - `XDspSubmitCommand`
//!
//! Provides strict per-host isolation, per-stream heap-pinned atomic [`XDspStatus`] blocks
//! (owned via raw `Box::into_raw` pointers so guest pointers are never invalidated by moves),
//! checked silence zeroing of `XDspCommand::output` (`frames * channels` `f32` samples), and
//! monotonic completion ticket advancement matching the console audio DSP ABI.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_POINTER, HResult, S_OK};

use crate::abi::hle_ffi_guard;
use crate::host_state::{HleHostState, with_active_host};

/// Maximum simultaneous DSP clients per host.
pub const XDSP_MAX_CLIENTS: usize = 8;
/// Maximum streams per client.
pub const XDSP_MAX_STREAMS_PER_CLIENT: u32 = 256;
/// Maximum aggregate impulse response duration in seconds.
pub const XDSP_MAX_AGGREGATE_IMPULSE_RESPONSE: u32 = 128;
/// Maximum base buffer byte length (`500 MiB`).
const XDSP_MAX_BASE_BUFFER_BYTES: u32 = 500 * 1024 * 1024;

/// `E_OUTOFMEMORY` (`0x8007_000E`).
pub const XDSP_E_OUTOFMEMORY: HResult = 0x8007_000Eu32 as i32;
/// `XDSP_E_MAX_CLIENTS_EXCEEDED` (`0x8004E401`).
pub const XDSP_E_MAX_CLIENTS_EXCEEDED: HResult = 0x8004_E401u32 as i32;
/// `XDSP_E_MAX_AGGREGATE_IMPULSE_RESPONSE_EXCEEDED` (`0x8004E402`).
pub const XDSP_E_MAX_AGGREGATE_IMPULSE_RESPONSE_EXCEEDED: HResult = 0x8004_E402u32 as i32;

const XDSP_KIND_CONVOLUTION: u32 = 1;
const XDSP_STEREO_OPTIONS: u32 = 2 | 8;
const XDSP_NOT_FOR_CONVOLUTION: u32 = 4;

/// Stream description passed to `XDspActivate` (`#[repr(C, packed)]`, 28 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug)]
pub struct XDspStreamDesc {
    pub kind: u32,
    pub options: u32,
    pub frames: u32,
    pub channels: u32,
    pub ir_floats: u32,
    pub ir: *const f32,
}

/// Per-stream heap-pinned 256-byte DSP status block polled concurrently by guest audio threads.
///
/// Layout: `+0x00 submitted`, `+0x04 completed`, `+0x08 reserved`, `+0x0C result`.
#[repr(C, align(16))]
pub struct XDspStatus {
    pub submitted: AtomicU32,
    pub completed: AtomicU32,
    pub reserved: AtomicU32,
    pub result: AtomicI32,
    pub _pad: [u8; 240],
}

impl XDspStatus {
    fn new_raw() -> *mut Self {
        Box::into_raw(Box::new(Self {
            submitted: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            reserved: AtomicU32::new(0),
            result: AtomicI32::new(S_OK),
            _pad: [0u8; 240],
        }))
    }
}

/// One block of work submitted to `XDspSubmitCommand` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XDspCommand {
    pub gains: [f32; 2],
    pub input: *const f32,
    pub output: *mut f32,
    pub reserved: u64,
}

const _: () = {
    assert!(size_of::<XDspStreamDesc>() == 28);
    assert!(size_of::<XDspStatus>() == 256);
    assert!(offset_of!(XDspStatus, submitted) == 0x00);
    assert!(offset_of!(XDspStatus, completed) == 0x04);
    assert!(offset_of!(XDspStatus, reserved) == 0x08);
    assert!(offset_of!(XDspStatus, result) == 0x0C);
    assert!(size_of::<XDspCommand>() == 32);
};

struct XDspStream {
    frames: u32,
    channels: u32,
    /// Heap allocation created via `Box::into_raw`; shared with guest pollers until `Drop`.
    status: *mut XDspStatus,
    /// Heap allocation created via `Box::into_raw`; its address serves as the stream handle.
    stream_block: *mut [u8; 256],
}

// SAFETY: `XDspStream` exclusively owns its heap allocations and is synchronized behind
// `ChadRegistry`'s mutex; status updates use atomic operations on `&XDspStatus`.
unsafe impl Send for XDspStream {}

impl Drop for XDspStream {
    fn drop(&mut self) {
        // SAFETY: Both pointers were created by `Box::into_raw` in `XDspActivate` and are freed
        // exactly once when the stream is deactivated, disconnected, or its host drops.
        unsafe {
            drop(Box::from_raw(self.status));
            drop(Box::from_raw(self.stream_block));
        }
    }
}

struct XDspClient {
    max_stream_count: u32,
    max_channel_count: u32,
    submitted_commands: u64,
    streams: FxHashMap<usize, XDspStream>,
}

struct HostChadState {
    owner: Option<Weak<HleHostState>>,
    clients: FxHashMap<usize, XDspClient>,
}

struct ChadRegistry {
    next_handle: usize,
    hosts: FxHashMap<usize, HostChadState>,
}

impl ChadRegistry {
    fn new() -> Self {
        Self {
            next_handle: 0x0000_4348_4144_0010,
            hosts: FxHashMap::default(),
        }
    }

    fn prune(&mut self) -> usize {
        let before = self.hosts.len();
        self.hosts
            .retain(|_, h| h.owner.as_ref().is_none_or(|w| w.strong_count() > 0));
        before - self.hosts.len()
    }

    fn alloc_handle(&mut self) -> usize {
        let mut h = self.next_handle;
        while h == 0 || self.hosts.values().any(|host| host.clients.contains_key(&h)) {
            h = h.wrapping_add(0x10);
            if h == 0 {
                h = 0x10;
            }
        }
        self.next_handle = h.wrapping_add(0x10);
        h
    }
}

fn chad_registry() -> &'static Mutex<ChadRegistry> {
    static REG: OnceLock<Mutex<ChadRegistry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(ChadRegistry::new()))
}

fn current_host_key() -> (usize, Option<Weak<HleHostState>>) {
    with_active_host((0usize, None), |host| {
        (Arc::as_ptr(host) as usize, Some(Arc::downgrade(host)))
    })
}

/// Immediately drops all `chad.dll` clients and per-stream `XDspStatus` blocks for `host_key`.
pub(crate) fn cleanup_host_chad(host_key: usize) {
    let mut reg = chad_registry().lock();
    reg.hosts.remove(&host_key);
    reg.prune();
}

/// Drops any `chad.dll` per-host connections whose owning [`HleHostState`] has already been
/// dropped, returning the number of reclaimed host entries.
#[cfg(test)]
pub fn prune_dead_chad_hosts() -> usize {
    chad_registry().lock().prune()
}

fn valid_stream_desc(desc: &XDspStreamDesc) -> bool {
    let kind = desc.kind;
    let options = desc.options;
    let frames = desc.frames;
    let channels = desc.channels;
    let shape = if kind == XDSP_KIND_CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && (options & XDSP_NOT_FOR_CONVOLUTION) == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && ((options & XDSP_STEREO_OPTIONS) == 0 || channels == 2)
}

/// `chad!XDspConnectWithMaximumStreamLimit` (`extern "win64"`).
///
/// # Safety
/// `handle` must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn XDspConnectWithMaximumStreamLimit(
    base_buffer: *mut c_void,
    base_buffer_length: u32,
    aggregate_impulse_response_in_seconds: u32,
    maximum_stream_count: u32,
    maximum_channel_count: u32,
    handle: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if handle.is_null() {
            return E_POINTER;
        }
        if !handle.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Verified non-null and aligned.
        unsafe { handle.write(ptr::null_mut()) };

        if base_buffer.is_null() || base_buffer_length > XDSP_MAX_BASE_BUFFER_BYTES {
            return E_INVALIDARG;
        }
        if maximum_stream_count == 0 || maximum_stream_count > XDSP_MAX_STREAMS_PER_CLIENT {
            return E_INVALIDARG;
        }
        if maximum_channel_count != 1 && maximum_channel_count != 2 {
            return E_INVALIDARG;
        }
        if aggregate_impulse_response_in_seconds > XDSP_MAX_AGGREGATE_IMPULSE_RESPONSE {
            return XDSP_E_MAX_AGGREGATE_IMPULSE_RESPONSE_EXCEEDED;
        }

        let (host_key, owner) = current_host_key();
        let mut reg = chad_registry().lock();
        reg.prune();
        let current_count = reg.hosts.get(&host_key).map_or(0, |h| h.clients.len());
        if current_count >= XDSP_MAX_CLIENTS {
            return XDSP_E_MAX_CLIENTS_EXCEEDED;
        }
        let h = reg.alloc_handle();
        let host_entry = reg.hosts.entry(host_key).or_insert_with(|| HostChadState {
            owner,
            clients: FxHashMap::default(),
        });
        host_entry.clients.insert(
            h,
            XDspClient {
                max_stream_count: maximum_stream_count,
                max_channel_count: maximum_channel_count,
                submitted_commands: 0,
                streams: FxHashMap::default(),
            },
        );
        // SAFETY: `handle` verified non-null and aligned above.
        unsafe { handle.write(h as *mut c_void) };
        S_OK
    })
}

/// `chad!XDspDisconnect` (`extern "win64"`).
pub extern "win64" fn XDspDisconnect(client_handle: *mut c_void) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let key = client_handle as usize;
        if key == 0 {
            return E_INVALIDARG;
        }
        let (host_key, _) = current_host_key();
        let mut reg = chad_registry().lock();
        reg.prune();
        if reg
            .hosts
            .get_mut(&host_key)
            .and_then(|host| host.clients.remove(&key))
            .is_some()
        {
            S_OK
        } else {
            E_INVALIDARG
        }
    })
}

/// `chad!XDspActivate` (`extern "win64"`).
///
/// Allocates an independent heap-pinned 256-byte atomic [`XDspStatus`] and stream handle per
/// activated stream so concurrent streams track independent completion tickets and clean up on
/// deactivation or host teardown.
///
/// # Safety
/// When non-null, `description` must point to a readable [`XDspStreamDesc`], and `status_out` /
/// `stream_out` must point to aligned writable `*mut c_void`.
pub unsafe extern "win64" fn XDspActivate(
    handle: *mut c_void,
    description: *const XDspStreamDesc,
    status_out: *mut *mut c_void,
    stream_out: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if (!status_out.is_null() && !status_out.is_aligned())
            || (!stream_out.is_null() && !stream_out.is_aligned())
        {
            return E_INVALIDARG;
        }
        if !status_out.is_null() {
            // SAFETY: `status_out` verified non-null and aligned above.
            unsafe { status_out.write(ptr::null_mut()) };
        }
        if !stream_out.is_null() {
            // SAFETY: `stream_out` verified non-null and aligned above.
            unsafe { stream_out.write(ptr::null_mut()) };
        }

        let key = handle as usize;
        if key == 0 {
            return E_INVALIDARG;
        }
        let (frames, channels) = if !description.is_null() {
            // SAFETY: `XDspStreamDesc` is `#[repr(C, packed)]`; unaligned read is always safe.
            let desc = unsafe { ptr::read_unaligned(description) };
            if !valid_stream_desc(&desc) {
                return E_INVALIDARG;
            }
            (desc.frames, desc.channels)
        } else {
            (0, 0)
        };

        let (host_key, _) = current_host_key();
        let mut reg = chad_registry().lock();
        reg.prune();
        let Some(client) = reg
            .hosts
            .get_mut(&host_key)
            .and_then(|host| host.clients.get_mut(&key))
        else {
            return E_INVALIDARG;
        };
        if channels > client.max_channel_count {
            return E_INVALIDARG;
        }
        if client.streams.len() >= client.max_stream_count as usize {
            return XDSP_E_OUTOFMEMORY;
        }

        let status_raw = XDspStatus::new_raw();
        let stream_block_raw = Box::into_raw(Box::new([0u8; 256]));
        let stream_key = stream_block_raw as usize;
        client.streams.insert(
            stream_key,
            XDspStream {
                frames,
                channels,
                status: status_raw,
                stream_block: stream_block_raw,
            },
        );
        if !status_out.is_null() {
            // SAFETY: `status_out` verified non-null and aligned above.
            unsafe { status_out.write(status_raw.cast::<c_void>()) };
        }
        if !stream_out.is_null() {
            // SAFETY: `stream_out` verified non-null and aligned above.
            unsafe { stream_out.write(stream_block_raw.cast::<c_void>()) };
        }
        S_OK
    })
}

/// `chad!XDspDeactivate` (`extern "win64"`).
///
/// Accepts either a per-stream handle returned by [`XDspActivate`] (releasing that stream's
/// pinned status block) or a client handle (removing one active stream if any).
pub extern "win64" fn XDspDeactivate(
    stream_or_client: *mut c_void,
    _a1: u64,
    _a2: u64,
    _a3: u64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let key = stream_or_client as usize;
        if key == 0 {
            return E_INVALIDARG;
        }
        let (host_key, _) = current_host_key();
        let mut reg = chad_registry().lock();
        reg.prune();
        let Some(host) = reg.hosts.get_mut(&host_key) else {
            return E_INVALIDARG;
        };
        for client in host.clients.values_mut() {
            if client.streams.remove(&key).is_some() {
                return S_OK;
            }
        }
        if let Some(client) = host.clients.get_mut(&key) {
            if let Some(&first_stream) = client.streams.keys().next() {
                client.streams.remove(&first_stream);
            }
            return S_OK;
        }
        E_INVALIDARG
    })
}

/// `chad!XDspSubmitCommand` (`extern "win64"`).
///
/// Zeroes `command.output` (`frames * channels` `f32` samples with overflow/null checks) and
/// advances the stream's monotonic completion ticket in both `*id_out` and its pinned atomic
/// [`XDspStatus`] block (`submitted`, `result = S_OK`, `completed` with `Ordering::Release`).
///
/// # Safety
/// When non-null, `cmd` must point to a valid readable [`XDspCommand`] (whose non-null `output`
/// buffer holds `frames * channels` writable `f32` samples) and `id_out` must be aligned writable.
pub unsafe extern "win64" fn XDspSubmitCommand(
    stream_or_handle: *mut c_void,
    cmd: *const XDspCommand,
    id_out: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let key = stream_or_handle as usize;
        if key == 0 {
            return E_INVALIDARG;
        }
        if !cmd.is_null() && !cmd.is_aligned() {
            return E_INVALIDARG;
        }
        if !id_out.is_null() && !id_out.is_aligned() {
            return E_INVALIDARG;
        }

        let (host_key, _) = current_host_key();
        let mut reg = chad_registry().lock();
        reg.prune();
        let Some(host) = reg.hosts.get_mut(&host_key) else {
            return E_INVALIDARG;
        };

        let mut target_stream: Option<&XDspStream> = None;
        for client in host.clients.values_mut() {
            if let Some(stream) = client.streams.get(&key) {
                client.submitted_commands = client.submitted_commands.saturating_add(1);
                target_stream = Some(stream);
                break;
            }
        }
        let Some(stream) = target_stream else {
            return E_INVALIDARG;
        };

        if !cmd.is_null() {
            // SAFETY: Validated non-null and aligned above.
            let command = unsafe { *cmd };
            if !command.output.is_null() && stream.frames > 0 && stream.channels > 0 {
                let Some(byte_len) = (stream.frames as usize)
                    .checked_mul(stream.channels as usize)
                    .and_then(|samples| samples.checked_mul(size_of::<f32>()))
                    .filter(|&bytes| bytes <= isize::MAX as usize)
                else {
                    return E_INVALIDARG;
                };
                // SAFETY: Caller supplies a writable output buffer for `frames * channels` `f32`s.
                unsafe { ptr::write_bytes(command.output.cast::<u8>(), 0, byte_len) };
            }
        }

        // SAFETY: `stream.status` is a live heap-pinned `XDspStatus` owned by `stream` under
        // `ChadRegistry`'s mutex; shared `&` reference avoids `&mut` aliasing with guest pollers.
        let status: &XDspStatus = unsafe { &*stream.status };
        let next = match status.submitted.load(Ordering::Relaxed).wrapping_add(1) {
            0 => 1,
            n => n,
        };
        status.submitted.store(next, Ordering::Relaxed);
        status.result.store(S_OK, Ordering::Relaxed);
        status.completed.store(next, Ordering::Release);
        if !id_out.is_null() {
            // SAFETY: Verified non-null and aligned above.
            unsafe { id_out.write(next) };
        }
        S_OK
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dead_host_eviction_reclaims_chad_clients() {
        {
            let host = HleHostState::new();
            let _guard = host.activate();
            let mut buf = [0u8; 64];
            let mut handle: *mut c_void = ptr::null_mut();
            assert_eq!(
                // SAFETY: Valid buffer and aligned out pointer.
                unsafe {
                    XDspConnectWithMaximumStreamLimit(
                        buf.as_mut_ptr().cast(),
                        64,
                        16,
                        8,
                        1,
                        &mut handle,
                    )
                },
                S_OK
            );
            assert!(!handle.is_null());
            let mut status: *mut c_void = ptr::null_mut();
            let mut stream: *mut c_void = ptr::null_mut();
            assert_eq!(
                // SAFETY: Valid client handle and aligned out pointers.
                unsafe { XDspActivate(handle, ptr::null(), &mut status, &mut stream) },
                S_OK
            );
            assert!(!status.is_null());
            assert!(!stream.is_null());
        }
        // Host Drop calls `cleanup_host_chad`, immediately reclaiming clients and streams.
        assert_eq!(prune_dead_chad_hosts(), 0);
    }
}

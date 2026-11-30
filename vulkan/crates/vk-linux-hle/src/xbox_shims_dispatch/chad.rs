//! Native Linux x86-64 **`extern "win64"`** `chad.dll` (Custom Hardware Audio DSP) shim:
//! - `XDspConnectWithMaximumStreamLimit`
//! - `XDspDisconnect`
//! - `XDspActivate`
//! - `XDspDeactivate`
//! - `XDspSubmitCommand`
//!
//! Matches the exact live retail `runtime/shims/xapu_chad.cpp` ABI with strict per-host isolation:
//! - Each connection owns heap-pinned 256-byte zeroed `status` and `stream` blocks whose addresses
//!   are returned by `XDspActivate(handle, description, status_out, stream_out)` so guest polls of
//!   `*(status + 4)` and `*(status + 0xC)` read `0` safely without faulting.
//! - `XDspSubmitCommand(stream, cmd, id)` leaves `*id` untouched (`0`), so the zeroed status block
//!   immediately reports command `0` complete with no error.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;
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

/// `XDSP_E_MAX_CLIENTS_EXCEEDED` (`0x8004E401`).
pub const XDSP_E_MAX_CLIENTS_EXCEEDED: HResult = 0x8004_E401u32 as i32;
/// `XDSP_E_MAX_AGGREGATE_IMPULSE_RESPONSE_EXCEEDED` (`0x8004E402`).
pub const XDSP_E_MAX_AGGREGATE_IMPULSE_RESPONSE_EXCEEDED: HResult = 0x8004_E402u32 as i32;

/// Heap-pinned 256-byte zeroed DSP status & stream blocks (`runtime/shims/xapu_chad.cpp:34-37`).
#[repr(C, align(16))]
struct DspBuffers {
    status: [u8; 256],
    stream: [u8; 256],
}

impl DspBuffers {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            status: [0u8; 256],
            stream: [0u8; 256],
        })
    }
}

#[allow(dead_code)]
struct XDspClient {
    base_buffer: usize,
    base_buffer_length: u32,
    aggregate_ir_seconds: u32,
    max_stream_count: u32,
    max_channel_count: u32,
    active_count: u32,
    submitted_commands: u64,
    buffers: Box<DspBuffers>,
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

/// Drops any `chad.dll` per-host connections whose owning [`HleHostState`] has already been
/// dropped, returning the number of reclaimed host entries.
#[cfg(test)]
pub fn prune_dead_chad_hosts() -> usize {
    chad_registry().lock().prune()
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
                base_buffer: base_buffer as usize,
                base_buffer_length,
                aggregate_ir_seconds: aggregate_impulse_response_in_seconds,
                max_stream_count: maximum_stream_count,
                max_channel_count: maximum_channel_count,
                active_count: 0,
                submitted_commands: 0,
                buffers: DspBuffers::new_boxed(),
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

/// `chad!XDspActivate` (`extern "win64"`, 4-arg live retail ABI:
/// `runtime/shims/xapu_chad.cpp:73`).
///
/// Populates optional `status_out` and `stream_out` with stable pointers into the connection's
/// zeroed 256-byte DSP status and stream blocks so guest status polls never fault.
///
/// # Safety
/// When non-null, `status_out` and `stream_out` must point to aligned writable `*mut c_void`.
pub unsafe extern "win64" fn XDspActivate(
    handle: *mut c_void,
    _description: *const c_void,
    status_out: *mut *mut c_void,
    stream_out: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let key = handle as usize;
        if key == 0 {
            return E_INVALIDARG;
        }
        if (!status_out.is_null() && !status_out.is_aligned())
            || (!stream_out.is_null() && !stream_out.is_aligned())
        {
            return E_INVALIDARG;
        }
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
        client.active_count = client.active_count.saturating_add(1);
        let status_ptr = client.buffers.status.as_mut_ptr().cast::<c_void>();
        let stream_ptr = client.buffers.stream.as_mut_ptr().cast::<c_void>();
        if !status_out.is_null() {
            // SAFETY: `status_out` verified non-null and aligned above.
            unsafe { status_out.write(status_ptr) };
        }
        if !stream_out.is_null() {
            // SAFETY: `stream_out` verified non-null and aligned above.
            unsafe { stream_out.write(stream_ptr) };
        }
        S_OK
    })
}

/// `chad!XDspDeactivate` (`extern "win64"`, 4-arg retail ABI).
pub extern "win64" fn XDspDeactivate(
    handle: *mut c_void,
    _a1: u64,
    _a2: u64,
    _a3: u64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let key = handle as usize;
        if key == 0 {
            return E_INVALIDARG;
        }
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
        client.active_count = client.active_count.saturating_sub(1);
        S_OK
    })
}

/// `chad!XDspSubmitCommand` (`extern "win64"`, 3-arg live retail ABI:
/// `runtime/shims/xapu_chad.cpp:90`).
///
/// Leaves `*id_out` untouched (`0`), matching the zeroed status block at `+4` and `+0xC` so the
/// caller immediately observes command completion with no error.
pub extern "win64" fn XDspSubmitCommand(
    stream_or_handle: *mut c_void,
    _cmd: *const c_void,
    _id_out: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let ptr_addr = stream_or_handle as usize;
        if ptr_addr != 0 {
            let (host_key, _) = current_host_key();
            let mut reg = chad_registry().lock();
            reg.prune();
            if let Some(host) = reg.hosts.get_mut(&host_key) {
                if let Some(client) = host.clients.get_mut(&ptr_addr) {
                    client.submitted_commands = client.submitted_commands.saturating_add(1);
                } else if let Some(client) = host
                    .clients
                    .values_mut()
                    .find(|c| c.buffers.stream.as_ptr() as usize == ptr_addr)
                {
                    client.submitted_commands = client.submitted_commands.saturating_add(1);
                }
            }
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
        }
        assert!(prune_dead_chad_hosts() >= 1);
    }
}

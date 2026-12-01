//! Native Linux x86-64 **`extern "win64"`** `xapu.dll` shim (`XApuConnect`, `XApuDisconnect`,
//! `XApuEnqueueCommand`, `XApuDequeueResult`, `XApuGetResultCount`), decoding RFC 6716 Opus audio
//! into 48 kHz interleaved or planar (`XAPU_OPT_DEINTERLEAVED_OUTPUT`) `f32` PCM.

#![allow(non_snake_case)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::{Arc, OnceLock, Weak};

use opus_pure::OpusDecoder;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY, HResult, S_OK};

use crate::abi::hle_ffi_guard;
use crate::host_state::{HandleEntry, HleHostState, with_active_host};

/// `XAPU_E_QUEUE_FULL` (`0x8AC81000`): stream already holds `commands_per_stream` pending results.
pub const XAPU_E_QUEUE_FULL: HResult = 0x8AC8_1000u32 as i32;
/// `XAPU_E_NO_RESULTS` (`0x8AC81001`): no completed result is queued for dequeue.
pub const XAPU_E_NO_RESULTS: HResult = 0x8AC8_1001u32 as i32;
/// `XAPU_E_INVALID_COMMAND` (`0x8AC81002`): command kind outside `1..=5`.
pub const XAPU_E_INVALID_COMMAND: HResult = 0x8AC8_1002u32 as i32;
/// `XAPU_E_INVALID_STREAM` (`0x8AC81003`): stream index out of range or inactive on process.
pub const XAPU_E_INVALID_STREAM: HResult = 0x8AC8_1003u32 as i32;
/// `XAPU_E_ALREADY_ACTIVE` (`0x8AC81005`): activate issued for an already-active stream.
pub const XAPU_E_ALREADY_ACTIVE: HResult = 0x8AC8_1005u32 as i32;
/// `XAPU_E_BAD_PACKET` (`0x8AC81008`): malformed Opus packet TOC/frame count.
pub const XAPU_E_BAD_PACKET: HResult = 0x8AC8_1008u32 as i32;

/// Processing kind `1` = Opus decoding to 48 kHz 32-bit float PCM.
pub const XAPU_PROCESSING_DECODE_OPUS: u32 = 1;

/// `XApuCommandId::kind` constants.
pub const XAPU_CMD_ACTIVATE: u32 = 1;
pub const XAPU_CMD_DEACTIVATE: u32 = 2;
pub const XAPU_CMD_PROCESS: u32 = 3;
pub const XAPU_CMD_NOTIFY: u32 = 4;
pub const XAPU_CMD_RESET: u32 = 5;

/// `XApuCommandId::options`: signal the connection's result event when the result is enqueued.
pub const XAPU_OPT_SIGNAL_WHEN_DONE: u32 = 0x1;
/// `XApuConnectInput::options`: output stereo PCM as planar L0..Ln, R0..Rn (`options & 4`).
pub const XAPU_OPT_DEINTERLEAVED_OUTPUT: u32 = 0x4;
/// `XApuConnectInput::options`: create an auto-reset event handle in `XApuConnectOutput`.
pub const XAPU_OPT_RESULT_EVENT: u32 = 0x8;

/// Maximum streams per connection (`runtime/shims/xapu_queue.cpp:87`).
pub const XAPU_MAX_STREAMS: u32 = 500;
/// Maximum outstanding commands per stream (`runtime/shims/xapu_queue.cpp:88`).
pub const XAPU_MAX_COMMANDS_PER_STREAM: u32 = 16;
/// Maximum Opus packet duration: 120 ms at 48 kHz = 5760 frames (RFC 6716 §3.2.5).
const XAPU_MAX_OPUS_FRAMES: u32 = 5760;

/// Exact 24-byte packed `XApuConnect` read-only input (`runtime/shims/xapu_queue.cpp:92`).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XApuConnectInput {
    pub processing: u32,
    pub streams: u32,
    pub commands_per_stream: u32,
    pub memory_bytes: u32,
    pub frames_per_output: u32,
    pub options: u32,
}

/// Exact 16-byte packed `XApuConnect` output (`runtime/shims/xapu_queue.cpp:100`).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug)]
pub struct XApuConnectOutput {
    pub memory: *mut c_void,
    pub result_event: usize,
}

impl Default for XApuConnectOutput {
    fn default() -> Self {
        Self {
            memory: ptr::null_mut(),
            result_event: 0,
        }
    }
}

/// Exact 24-byte packed command header (`runtime/shims/xapu_queue.cpp:104`).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XApuCommandId {
    pub kind: u32,
    pub stream: u32,
    pub sequence: u32,
    pub options: u32,
    pub context: u64,
}

/// Exact 56-byte packed activate command (`runtime/shims/xapu_queue.cpp:111`).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug)]
pub struct XApuActivateCommand {
    pub id: XApuCommandId,
    pub channels: u32,
    pub init_bytes: u32,
    pub init: *const c_void,
    pub start_pitch: f32,
    pub processing_bytes: u32,
    pub processing: *mut c_void,
}

impl Default for XApuActivateCommand {
    fn default() -> Self {
        Self {
            id: XApuCommandId::default(),
            channels: 0,
            init_bytes: 0,
            init: ptr::null(),
            start_pitch: 1.0,
            processing_bytes: 0,
            processing: ptr::null_mut(),
        }
    }
}

/// Exact 64-byte packed process command (`runtime/shims/xapu_queue.cpp:120`).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug)]
pub struct XApuProcessCommand {
    pub id: XApuCommandId,
    pub pitch_ramp: f32,
    pub target_pitch: f32,
    pub first_frame: u32,
    pub frame_count: u32,
    pub input_bytes: u32,
    pub input: *const u8,
    pub output_bytes: u32,
    pub output: *mut u8,
}

impl Default for XApuProcessCommand {
    fn default() -> Self {
        Self {
            id: XApuCommandId::default(),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 0,
            input_bytes: 0,
            input: ptr::null(),
            output_bytes: 0,
            output: ptr::null_mut(),
        }
    }
}

/// Exact `0x50`-byte (80-byte) packed result written by `XApuDequeueResult`
/// (`runtime/shims/xapu_queue.cpp:131-154`).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug)]
pub struct XApuResult {
    pub id: XApuCommandId,
    pub state: u32,
    pub state_data: u64,
    pub usec: u64,
    pub error: HResult,
    pub frames: u32,
    pub output_bytes: u32,
    pub output: *mut u8,
    pub pitch: f32,
    pub input_bytes: u32,
    pub input: *const u8,
}

impl Default for XApuResult {
    fn default() -> Self {
        Self {
            id: XApuCommandId::default(),
            state: 0,
            state_data: 0,
            usec: 0,
            error: S_OK,
            frames: 0,
            output_bytes: 0,
            output: ptr::null_mut(),
            pitch: 1.0,
            input_bytes: 0,
            input: ptr::null(),
        }
    }
}

const _: () = {
    assert!(size_of::<XApuConnectInput>() == 24);
    assert!(size_of::<XApuConnectOutput>() == 16);
    assert!(size_of::<XApuCommandId>() == 24);
    assert!(size_of::<XApuActivateCommand>() == 56);
    assert!(size_of::<XApuProcessCommand>() == 64);
    assert!(size_of::<XApuResult>() == 0x50);
    assert!(offset_of!(XApuResult, state) == 0x18);
    assert!(offset_of!(XApuResult, error) == 0x2C);
    assert!(offset_of!(XApuResult, frames) == 0x30);
    assert!(offset_of!(XApuResult, output_bytes) == 0x34);
    assert!(offset_of!(XApuResult, pitch) == 0x40);
    assert!(offset_of!(XApuResult, input) == 0x48);
};

#[derive(Default)]
struct XApuStream {
    active: bool,
    channels: u32,
    pending: u32,
    decoder: Option<OpusDecoder>,
}

struct XApuConnection {
    memory: *mut u8,
    layout: Layout,
    event_handle: usize,
    options: u32,
    commands_per_stream: u32,
    streams: Vec<XApuStream>,
    pcm_scratch: Vec<f32>,
    results: VecDeque<XApuResult>,
    accepted: u32,
    dequeued: u32,
}

// SAFETY: `XApuConnection` owns a disjoint global-allocator buffer guarded by `xapu_registry()`.
unsafe impl Send for XApuConnection {}

impl Drop for XApuConnection {
    fn drop(&mut self) {
        if !self.memory.is_null() {
            // SAFETY: `self.memory` was allocated with `self.layout` in `XApuConnect`.
            unsafe {
                dealloc(self.memory, self.layout);
            }
            self.memory = ptr::null_mut();
        }
    }
}

struct HostXApuState {
    owner: Option<Weak<HleHostState>>,
    clients: FxHashMap<usize, XApuConnection>,
}

struct XApuRegistry {
    next_handle: usize,
    hosts: FxHashMap<usize, HostXApuState>,
}

impl XApuRegistry {
    fn new() -> Self {
        Self {
            next_handle: 0x0000_5841_5055_0010,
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

fn xapu_registry() -> &'static Mutex<XApuRegistry> {
    static REG: OnceLock<Mutex<XApuRegistry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(XApuRegistry::new()))
}

fn current_host_key() -> (usize, Option<Weak<HleHostState>>) {
    with_active_host((0usize, None), |host| {
        (Arc::as_ptr(host) as usize, Some(Arc::downgrade(host)))
    })
}

/// Drops any `xapu.dll` per-host connections whose owning [`HleHostState`] has already been
/// dropped, returning the number of reclaimed host entries.
#[cfg(test)]
pub fn prune_dead_xapu_hosts() -> usize {
    xapu_registry().lock().prune()
}

/// Populates a `PROCESS` command result by decoding one RFC 6716 Opus packet through the stream's
/// persistent [`OpusDecoder`] into 48 kHz `f32` PCM (honoring `first_frame`, `frame_count`,
/// `output_bytes`, and `XAPU_OPT_DEINTERLEAVED_OUTPUT`).
///
/// # Safety
/// `cmd.input` (when non-null) must point to `cmd.input_bytes` readable bytes, and `cmd.output`
/// (when non-null) must point to `cmd.output_bytes` writable bytes.
unsafe fn fill_process_result(
    stream: &mut XApuStream,
    pcm_scratch: &mut Vec<f32>,
    conn_options: u32,
    cmd: &XApuProcessCommand,
    res: &mut XApuResult,
) {
    let (input, input_bytes, output, output_bytes) =
        (cmd.input, cmd.input_bytes, cmd.output, cmd.output_bytes);
    res.input = input;
    res.input_bytes = input_bytes;
    res.output = output;
    if input.is_null() || output.is_null() || input_bytes == 0 || stream.channels == 0 {
        res.error = E_INVALIDARG;
        return;
    }
    let Some(decoder) = stream.decoder.as_mut() else {
        res.error = XAPU_E_INVALID_STREAM;
        return;
    };
    let channels = decoder.channels();
    if channels == 0 {
        res.error = XAPU_E_INVALID_STREAM;
        return;
    }
    // SAFETY: Caller supplies readable `input` of length `input_bytes`.
    let packet = unsafe { std::slice::from_raw_parts(input, input_bytes as usize) };
    let max_frames = XAPU_MAX_OPUS_FRAMES as usize;
    let needed = max_frames * channels;
    if pcm_scratch.len() < needed {
        pcm_scratch.resize(needed, 0.0);
    }
    let pcm = &mut pcm_scratch[..needed];
    let decoded = match decoder.decode(packet, max_frames, pcm) {
        Ok(n) if n > 0 => n,
        _ => {
            res.error = XAPU_E_BAD_PACKET;
            return;
        }
    };
    let first = (cmd.first_frame as usize).min(decoded);
    let frame_stride = 4usize.saturating_mul(channels);
    let frames = (decoded - first)
        .min(cmd.frame_count as usize)
        .min((output_bytes as usize) / frame_stride);
    let bytes = frames.saturating_mul(frame_stride);
    if bytes > 0 {
        let kept = &pcm[first * channels..(first + frames) * channels];
        // SAFETY: `bytes <= output_bytes` and caller supplies writable `output`.
        let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
        if (conn_options & XAPU_OPT_DEINTERLEAVED_OUTPUT) != 0 && channels == 2 {
            let (left_b, right_b) = out.split_at_mut(frames * 4);
            let ((left, _), (right, _)) = (left_b.as_chunks_mut::<4>(), right_b.as_chunks_mut::<4>());
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                let l = if frame[0].is_finite() { frame[0] } else { 0.0 };
                let r = if frame[1].is_finite() { frame[1] } else { 0.0 };
                (left[i], right[i]) = (l.to_le_bytes(), r.to_le_bytes());
            }
        } else {
            let (dst, _) = out.as_chunks_mut::<4>();
            for (d, &s) in dst.iter_mut().zip(kept) {
                let v = if s.is_finite() { s } else { 0.0 };
                *d = v.to_le_bytes();
            }
        }
    }
    res.frames = frames as u32;
    res.output_bytes = bytes as u32;
}

/// `xapu!XApuConnect` (`extern "win64"`).
///
/// Reads the 24-byte [`XApuConnectInput`] without modifying it, allocates the zeroed shared
/// memory buffer (plus an optional auto-reset event handle when `options & 0x8 != 0`), writes
/// [`XApuConnectOutput`], and stores the host-scoped connection handle in `*out`.
///
/// # Safety
/// `input` (>= 24 readable bytes), `output` (>= 16 writable bytes), and `out` (aligned writable
/// `*mut c_void`) must be valid guest pointers when non-null.
pub unsafe extern "win64" fn XApuConnect(
    input: *const XApuConnectInput,
    output: *mut XApuConnectOutput,
    out: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if input.is_null() || output.is_null() || out.is_null() || !out.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: `out` verified non-null and aligned.
        unsafe { out.write(ptr::null_mut()) };

        let mut cfg = XApuConnectInput::default();
        // SAFETY: `input` verified non-null; unaligned copy safely reads 24-byte `XApuConnectInput`.
        unsafe {
            ptr::copy_nonoverlapping(
                input.cast::<u8>(),
                ptr::from_mut(&mut cfg).cast::<u8>(),
                size_of::<XApuConnectInput>(),
            );
        }
        let processing = cfg.processing;
        let streams = cfg.streams;
        let commands_per_stream = cfg.commands_per_stream;
        let memory_bytes = cfg.memory_bytes;
        let frames_per_output = cfg.frames_per_output;
        let options = cfg.options;

        if streams == 0
            || streams > XAPU_MAX_STREAMS
            || commands_per_stream == 0
            || commands_per_stream > XAPU_MAX_COMMANDS_PER_STREAM
            || memory_bytes == 0
        {
            return E_INVALIDARG;
        }
        if processing != XAPU_PROCESSING_DECODE_OPUS {
            return E_NOTIMPL;
        }
        if frames_per_output != 0 {
            return E_INVALIDARG;
        }

        let Ok(layout) = Layout::from_size_align(memory_bytes as usize, 64) else {
            return E_OUTOFMEMORY;
        };
        // SAFETY: Non-zero size and 64-byte power-of-two alignment.
        let memory = unsafe { alloc_zeroed(layout) };
        if memory.is_null() {
            return E_OUTOFMEMORY;
        }

        let event_handle = if (options & XAPU_OPT_RESULT_EVENT) != 0 {
            let created = with_active_host(None, |host| {
                host.ntsync
                    .create_event(false, false)
                    .ok()
                    .map(|ev| host.handles.lock().insert(HandleEntry::Event(Arc::new(ev))))
            });
            let Some(ev_h) = created else {
                // SAFETY: `memory` was allocated with `layout` above.
                unsafe { dealloc(memory, layout) };
                return E_OUTOFMEMORY;
            };
            ev_h
        } else {
            0
        };

        let mut stream_vec = Vec::with_capacity(streams as usize);
        stream_vec.resize_with(streams as usize, XApuStream::default);

        let (host_key, owner) = current_host_key();
        let h = {
            let mut reg = xapu_registry().lock();
            reg.prune();
            let h = reg.alloc_handle();
            let entry = reg.hosts.entry(host_key).or_insert_with(|| HostXApuState {
                owner,
                clients: FxHashMap::default(),
            });
            entry.clients.insert(
                h,
                XApuConnection {
                    memory,
                    layout,
                    event_handle,
                    options,
                    commands_per_stream,
                    streams: stream_vec,
                    pcm_scratch: Vec::with_capacity(XAPU_MAX_OPUS_FRAMES as usize * 2),
                    results: VecDeque::new(),
                    accepted: 0,
                    dequeued: 0,
                },
            );
            h
        };

        let out_val = XApuConnectOutput {
            memory: memory.cast::<c_void>(),
            result_event: event_handle,
        };
        // SAFETY: `output` verified non-null; unaligned copy writes 16-byte `XApuConnectOutput`.
        unsafe {
            ptr::copy_nonoverlapping(
                ptr::from_ref(&out_val).cast::<u8>(),
                output.cast::<u8>(),
                size_of::<XApuConnectOutput>(),
            );
        }
        // SAFETY: `out` verified non-null and aligned above.
        unsafe { out.write(h as *mut c_void) };
        S_OK
    })
}

/// `xapu!XApuDisconnect` (`extern "win64"`, 2-arg retail ABI).
pub extern "win64" fn XApuDisconnect(handle: *mut c_void, _flags: u32) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let key = handle as usize;
        if key == 0 {
            return E_INVALIDARG;
        }
        let (host_key, _) = current_host_key();
        let removed = {
            let mut reg = xapu_registry().lock();
            reg.prune();
            reg.hosts
                .get_mut(&host_key)
                .and_then(|host| host.clients.remove(&key))
        };
        let Some(conn) = removed else {
            return E_INVALIDARG;
        };
        if conn.event_handle != 0 {
            with_active_host((), |host| {
                let _ = host.handles.lock().remove(conn.event_handle);
            });
        }
        drop(conn);
        S_OK
    })
}

/// `xapu!XApuEnqueueCommand` (`extern "win64"`).
///
/// # Safety
/// `command` must point to a readable command record (`24` B header, `56` B for Activate, `64` B
/// for Process); when non-null, `accepted_so_far` must point to 4 writable bytes.
pub unsafe extern "win64" fn XApuEnqueueCommand(
    handle: *mut c_void,
    command: *const c_void,
    accepted_so_far: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let key = handle as usize;
        if key == 0 || command.is_null() {
            return E_INVALIDARG;
        }
        let mut id = XApuCommandId::default();
        // SAFETY: `command` verified non-null; unaligned copy reads 24-byte `XApuCommandId`.
        unsafe {
            ptr::copy_nonoverlapping(
                command.cast::<u8>(),
                ptr::from_mut(&mut id).cast::<u8>(),
                size_of::<XApuCommandId>(),
            );
        }
        let kind = id.kind;
        let stream_idx = id.stream as usize;
        let cmd_options = id.options;
        if !(XAPU_CMD_ACTIVATE..=XAPU_CMD_RESET).contains(&kind) {
            return XAPU_E_INVALID_COMMAND;
        }

        let (host_key, _) = current_host_key();
        let outcome = {
            let mut reg = xapu_registry().lock();
            reg.prune();
            let Some(host_entry) = reg.hosts.get_mut(&host_key) else {
                return E_INVALIDARG;
            };
            let Some(conn) = host_entry.clients.get_mut(&key) else {
                return E_INVALIDARG;
            };
            if stream_idx >= conn.streams.len() {
                return XAPU_E_INVALID_STREAM;
            }
            if conn.streams[stream_idx].pending >= conn.commands_per_stream {
                return XAPU_E_QUEUE_FULL;
            }

            let mut res = XApuResult {
                id,
                pitch: 1.0,
                ..Default::default()
            };
            let conn_options = conn.options;
            let stream = &mut conn.streams[stream_idx];
            let pcm_scratch = &mut conn.pcm_scratch;
            match kind {
                XAPU_CMD_ACTIVATE => {
                    let mut act = XApuActivateCommand::default();
                    // SAFETY: Caller supplies readable 56-byte `XApuActivateCommand`.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            command.cast::<u8>(),
                            ptr::from_mut(&mut act).cast::<u8>(),
                            size_of::<XApuActivateCommand>(),
                        );
                    }
                    let channels = act.channels;
                    if stream.active {
                        res.error = XAPU_E_ALREADY_ACTIVE;
                    } else if !(1..=2).contains(&channels) {
                        res.error = E_INVALIDARG;
                    } else {
                        match OpusDecoder::new(48_000, channels as usize) {
                            Ok(decoder) => {
                                stream.active = true;
                                stream.channels = channels;
                                stream.decoder = Some(decoder);
                            }
                            Err(_) => {
                                res.error = E_INVALIDARG;
                            }
                        }
                    }
                }
                XAPU_CMD_DEACTIVATE => {
                    stream.active = false;
                    stream.channels = 0;
                    stream.decoder = None;
                }
                XAPU_CMD_PROCESS => {
                    let mut proc_cmd = XApuProcessCommand::default();
                    // SAFETY: Caller supplies readable 64-byte `XApuProcessCommand`.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            command.cast::<u8>(),
                            ptr::from_mut(&mut proc_cmd).cast::<u8>(),
                            size_of::<XApuProcessCommand>(),
                        );
                    }
                    if !stream.active {
                        res.error = XAPU_E_INVALID_STREAM;
                    } else {
                        // SAFETY: Caller supplies valid input/output buffers inside `proc_cmd`.
                        unsafe {
                            fill_process_result(
                                stream,
                                pcm_scratch,
                                conn_options,
                                &proc_cmd,
                                &mut res,
                            );
                        }
                    }
                }
                XAPU_CMD_NOTIFY => {}
                XAPU_CMD_RESET => {
                    if let Some(decoder) = stream.decoder.as_mut() {
                        let _ = decoder.reset_state();
                    }
                }
                _ => unreachable!("kind validated above"),
            }
            stream.pending = stream.pending.saturating_add(1);
            conn.results.push_back(res);
            conn.accepted = conn.accepted.wrapping_add(1);
            (conn.accepted, conn.event_handle)
        };

        let (accepted, event_handle) = outcome;
        if !accepted_so_far.is_null() {
            // SAFETY: Caller supplies 4 writable bytes when `accepted_so_far` is non-null.
            unsafe {
                ptr::copy_nonoverlapping(
                    accepted.to_le_bytes().as_ptr(),
                    accepted_so_far.cast::<u8>(),
                    4,
                );
            }
        }
        if (cmd_options & XAPU_OPT_SIGNAL_WHEN_DONE) != 0 && event_handle != 0 {
            let signaled_hle = with_active_host(false, |host| {
                if let Some(ev) = host.handles.lock().get_event(event_handle) {
                    let _ = ev.set_event();
                    true
                } else {
                    false
                }
            });
            if !signaled_hle {
                let _ = vk_os_pal::signal_native_event_handle(event_handle);
            }
        }
        S_OK
    })
}

/// `xapu!XApuDequeueResult` (`extern "win64"`).
///
/// Dequeues the oldest completed `0x50`-byte [`XApuResult`] into `command_result` and returns
/// `S_OK`, or [`XAPU_E_NO_RESULTS`] (`0x8AC81001`) while no result is ready.
///
/// # Safety
/// `command_result` must point to at least `0x50` (80) writable bytes when non-null.
pub unsafe extern "win64" fn XApuDequeueResult(
    handle: *mut c_void,
    command_result: *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let key = handle as usize;
        if key == 0 || command_result.is_null() {
            return E_INVALIDARG;
        }
        let (host_key, _) = current_host_key();
        let res = {
            let mut reg = xapu_registry().lock();
            reg.prune();
            let Some(host_entry) = reg.hosts.get_mut(&host_key) else {
                return E_INVALIDARG;
            };
            let Some(conn) = host_entry.clients.get_mut(&key) else {
                return E_INVALIDARG;
            };
            let Some(res) = conn.results.pop_front() else {
                return XAPU_E_NO_RESULTS;
            };
            let stream_idx = res.id.stream as usize;
            if let Some(st) = conn.streams.get_mut(stream_idx) {
                st.pending = st.pending.saturating_sub(1);
            }
            conn.dequeued = conn.dequeued.wrapping_add(1);
            res
        };
        // SAFETY: `command_result` verified non-null; caller supplies at least `0x50` writable bytes.
        unsafe {
            ptr::copy_nonoverlapping(
                ptr::from_ref(&res).cast::<u8>(),
                command_result.cast::<u8>(),
                size_of::<XApuResult>(),
            );
        }
        S_OK
    })
}

/// `xapu!XApuGetResultCount` (`extern "win64"`).
///
/// # Safety
/// When non-null, `dequeued_so_far` must point to 4 writable bytes.
pub unsafe extern "win64" fn XApuGetResultCount(
    handle: *mut c_void,
    dequeued_so_far: *mut u32,
) -> u32 {
    hle_ffi_guard(0, || {
        let key = handle as usize;
        if key == 0 {
            return 0;
        }
        let (host_key, _) = current_host_key();
        let snapshot = {
            let mut reg = xapu_registry().lock();
            reg.prune();
            reg.hosts
                .get(&host_key)
                .and_then(|host| host.clients.get(&key))
                .map(|c| (c.results.len() as u32, c.dequeued))
        };
        let Some((ready, dequeued)) = snapshot else {
            return 0;
        };
        if !dequeued_so_far.is_null() {
            // SAFETY: Caller supplies 4 writable bytes when `dequeued_so_far` is non-null.
            unsafe {
                ptr::copy_nonoverlapping(
                    dequeued.to_le_bytes().as_ptr(),
                    dequeued_so_far.cast::<u8>(),
                    4,
                );
            }
        }
        ready
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dead_host_eviction_reclaims_xapu_connections() {
        {
            let host = HleHostState::new();
            let _guard = host.activate();
            let cfg = XApuConnectInput {
                processing: XAPU_PROCESSING_DECODE_OPUS,
                streams: 4,
                commands_per_stream: 2,
                memory_bytes: 4096,
                frames_per_output: 0,
                options: 0,
            };
            let mut out = XApuConnectOutput::default();
            let mut handle: *mut c_void = ptr::null_mut();
            // SAFETY: Valid local input/output structs and aligned handle pointer.
            assert_eq!(unsafe { XApuConnect(&cfg, &mut out, &mut handle) }, S_OK);
            assert!(!handle.is_null());
        }
        assert!(prune_dead_xapu_hosts() >= 1);
    }
}

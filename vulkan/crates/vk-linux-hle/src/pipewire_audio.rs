//! Lock-free SPSC PCM audio ring buffer and live native Linux PipeWire audio sink
//! (`libpipewire-0.3.so.0` via `dlopen`/`dlsym`) with automatic [`SilentAudioSink`] +
//! ring-drain fallback when PipeWire is absent or `audio_enabled == false`.

use std::cell::UnsafeCell;
#[cfg(target_os = "linux")]
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use vk_os_pal::{AudioFormat, AudioSink, PalError, SilentAudioSink};

/// Default ring buffer capacity in `f32` samples (8192 stereo frames @ 48 kHz ≈ 170 ms).
pub const DEFAULT_AUDIO_RING_SAMPLES: usize = 16_384;

#[repr(align(64))]
struct CachePaddedAtomicUsize(AtomicUsize);

#[repr(align(64))]
struct CachePaddedAtomicBool(AtomicBool);

struct TrySideGuard<'a>(&'a AtomicBool);

impl<'a> TrySideGuard<'a> {
    #[inline]
    fn try_acquire(flag: &'a AtomicBool) -> Option<Self> {
        flag.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| Self(flag))
    }
}

impl Drop for TrySideGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Lock-free single-producer / single-consumer (SPSC) ring buffer for interleaved `f32` PCM.
///
/// Both producer ([`Self::push_interleaved`]) and consumer ([`Self::pop_interleaved`]) perform
/// zero heap allocations and zero blocking syscalls, and enforce mutual exclusion per side via
/// lock-free atomic try-acquire guards so concurrent `&self` callers can never induce data-race UB.
pub struct AudioRingBuffer {
    buf: Box<[UnsafeCell<f32>]>,
    mask: usize,
    write_pos: CachePaddedAtomicUsize,
    read_pos: CachePaddedAtomicUsize,
    producer_busy: CachePaddedAtomicBool,
    consumer_busy: CachePaddedAtomicBool,
}

// SAFETY: Slots between `read_pos` and `write_pos` are synchronized via `Acquire`/`Release`
// index orderings, and per-side `producer_busy` / `consumer_busy` atomic guards guarantee at
// most one producer writes and at most one consumer reads `UnsafeCell<f32>` concurrently.
unsafe impl Send for AudioRingBuffer {}
// SAFETY: See `Send` safety invariant above.
unsafe impl Sync for AudioRingBuffer {}

impl AudioRingBuffer {
    /// Creates a new SPSC ring buffer with power-of-two capacity `>= min_samples.max(1024)`.
    pub fn new(min_samples: usize) -> Self {
        let cap = min_samples.max(1024).next_power_of_two();
        let mut v = Vec::with_capacity(cap);
        for _ in 0..cap {
            v.push(UnsafeCell::new(0.0));
        }
        Self {
            buf: v.into_boxed_slice(),
            mask: cap - 1,
            write_pos: CachePaddedAtomicUsize(AtomicUsize::new(0)),
            read_pos: CachePaddedAtomicUsize(AtomicUsize::new(0)),
            producer_busy: CachePaddedAtomicBool(AtomicBool::new(false)),
            consumer_busy: CachePaddedAtomicBool(AtomicBool::new(false)),
        }
    }

    /// Total capacity in `f32` samples (always a power of two).
    #[inline]
    pub fn capacity_samples(&self) -> usize {
        self.buf.len()
    }

    /// Number of `f32` samples currently queued and readable by the consumer.
    #[inline]
    pub fn available_samples(&self) -> usize {
        // Load `read_pos` first, then `write_pos` so `w` is monotonically ahead of `r`
        // (preventing underflow to `usize::MAX` under concurrent produce + consume).
        let r = self.read_pos.0.load(Ordering::Acquire);
        let w = self.write_pos.0.load(Ordering::Acquire);
        w.wrapping_sub(r).min(self.buf.len())
    }

    /// Number of complete multi-channel frames currently buffered.
    #[inline]
    pub fn available_frames(&self, channels: u16) -> u32 {
        let ch = usize::from(channels.max(1));
        u32::try_from(self.available_samples() / ch).unwrap_or(u32::MAX)
    }

    /// Producer-side non-blocking push of interleaved `f32` PCM samples (zero heap allocations).
    ///
    /// Returns `0` if the ring is full or another producer is concurrently active.
    pub fn push_interleaved(&self, samples: &[f32]) -> usize {
        let Some(_guard) = TrySideGuard::try_acquire(&self.producer_busy.0) else {
            return 0;
        };
        let cap = self.buf.len();
        let w = self.write_pos.0.load(Ordering::Relaxed);
        let r = self.read_pos.0.load(Ordering::Acquire);
        let free = cap.saturating_sub(w.wrapping_sub(r));
        let to_write = samples.len().min(free);
        if to_write == 0 {
            return 0;
        }
        for (i, &sample) in samples[..to_write].iter().enumerate() {
            let slot = (w.wrapping_add(i)) & self.mask;
            // SAFETY: `_guard` guarantees exclusive producer ownership of slots `[w, w + to_write)`
            // disjoint from the consumer window `[r, w)`.
            unsafe { *self.buf[slot].get() = sample; }
        }
        self.write_pos.0.store(w.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Consumer-side RT-safe pop of interleaved `f32` PCM samples into `out` (zero allocations).
    ///
    /// Returns `0` if empty or another consumer is concurrently active.
    pub fn pop_interleaved(&self, out: &mut [f32]) -> usize {
        let Some(_guard) = TrySideGuard::try_acquire(&self.consumer_busy.0) else {
            return 0;
        };
        let r = self.read_pos.0.load(Ordering::Relaxed);
        let w = self.write_pos.0.load(Ordering::Acquire);
        let to_read = out.len().min(w.wrapping_sub(r));
        if to_read == 0 {
            return 0;
        }
        for (i, dst) in out[..to_read].iter_mut().enumerate() {
            let slot = (r.wrapping_add(i)) & self.mask;
            // SAFETY: `_guard` guarantees exclusive consumer ownership of `[r, r + to_read)`
            // after observing producer `Release` store via `Acquire` load of `write_pos`.
            *dst = unsafe { *self.buf[slot].get() };
        }
        self.read_pos.0.store(r.wrapping_add(to_read), Ordering::Release);
        to_read
    }

    /// Consumer-side fast clear discarding all queued samples without allocations.
    pub fn discard_all(&self) {
        let Some(_guard) = TrySideGuard::try_acquire(&self.consumer_busy.0) else {
            return;
        };
        let w = self.write_pos.0.load(Ordering::Acquire);
        self.read_pos.0.store(w, Ordering::Release);
    }
}

/// Active backend mode of [`PipeWireAudioSink`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PipeWireSinkMode {
    /// Connected live `libpipewire-0.3.so.0` real-time playback stream (Linux).
    LivePipeWire,
    /// Connected live shared-mode event-driven WASAPI playback stream (Windows).
    LiveWasapi,
    /// Silent fallback (`SilentAudioSink` + in-memory SPSC ring buffer drain).
    SilentRingFallback,
}

impl PipeWireSinkMode {
    /// Returns `true` when audio is streaming to a live OS backend (`LivePipeWire` or `LiveWasapi`).
    #[inline]
    pub const fn is_live(self) -> bool {
        matches!(self, Self::LivePipeWire | Self::LiveWasapi)
    }
}

/// Host audio sink implementing [`vk_os_pal::AudioSink`] over a lock-free SPSC
/// [`AudioRingBuffer`]: uses PipeWire on Linux and `vk_os_pal::WasapiAudioSink` on Windows,
/// falling back cleanly to [`SilentAudioSink`] + ring buffer when `audio_enabled == false` or no
/// live audio endpoint is reachable.
pub struct PipeWireAudioSink {
    format: AudioFormat,
    mode: PipeWireSinkMode,
    ring: Arc<AudioRingBuffer>,
    silent: SilentAudioSink,
    running: bool,
    #[cfg(target_os = "linux")]
    live: Option<linux_pw::LivePipeWireStream>,
    #[cfg(windows)]
    wasapi: Option<vk_os_pal::WasapiAudioSink>,
}

impl PipeWireAudioSink {
    /// Opens a live host stream (PipeWire on Linux, WASAPI on Windows) when `audio_enabled` is
    /// `true` and an endpoint is reachable, otherwise falls back cleanly to
    /// [`PipeWireSinkMode::SilentRingFallback`].
    pub fn open(format: AudioFormat, audio_enabled: bool) -> Self {
        let ring = Arc::new(AudioRingBuffer::new(DEFAULT_AUDIO_RING_SAMPLES));
        #[cfg(target_os = "linux")]
        if audio_enabled
            && probe_pipewire_socket().is_some()
            && let Some(live) = linux_pw::LivePipeWireStream::connect(format, Arc::clone(&ring))
        {
            return Self {
                format,
                mode: PipeWireSinkMode::LivePipeWire,
                ring,
                silent: SilentAudioSink::new(format),
                running: false,
                live: Some(live),
            };
        }
        #[cfg(windows)]
        if audio_enabled {
            let mut sink = vk_os_pal::WasapiAudioSink::open(format, true);
            if sink.mode() == vk_os_pal::WasapiSinkMode::LiveWasapi {
                let _ = sink.start();
                return Self {
                    format,
                    mode: PipeWireSinkMode::LiveWasapi,
                    ring,
                    silent: SilentAudioSink::new(format),
                    running: true,
                    wasapi: Some(sink),
                };
            }
        }

        let _ = audio_enabled;
        Self {
            format,
            mode: PipeWireSinkMode::SilentRingFallback,
            ring,
            silent: SilentAudioSink::new(format),
            running: false,
            #[cfg(target_os = "linux")]
            live: None,
            #[cfg(windows)]
            wasapi: None,
        }
    }

    /// Creates a sink forced into silent/ring fallback mode (zero OS audio calls).
    pub fn new_silent(format: AudioFormat) -> Self {
        Self::open(format, false)
    }

    /// Returns the active backend mode.
    #[inline]
    pub const fn mode(&self) -> PipeWireSinkMode {
        self.mode
    }

    /// Returns the shared lock-free SPSC [`AudioRingBuffer`].
    #[inline]
    pub const fn ring(&self) -> &Arc<AudioRingBuffer> {
        &self.ring
    }

    /// Drains interleaved `f32` PCM samples from the SPSC ring (intended for silent/CI fallback
    /// verification when no live RT consumer thread is active).
    pub fn drain_ring(&self, out: &mut [f32]) -> usize {
        if self.mode.is_live() {
            return 0;
        }
        self.ring.pop_interleaved(out)
    }

    /// Returns total frames accepted by the silent fallback counter.
    #[inline]
    pub const fn silent_frames_accepted(&self) -> u64 {
        self.silent.frames_discarded()
    }
}

impl AudioSink for PipeWireAudioSink {
    fn format(&self) -> AudioFormat {
        self.format
    }

    fn start(&mut self) -> Result<(), PalError> {
        self.running = true;
        #[cfg(target_os = "linux")]
        if let Some(ref mut live) = self.live {
            live.set_active(true);
        }
        #[cfg(windows)]
        if let Some(ref mut wasapi) = self.wasapi {
            let _ = wasapi.start();
        }
        self.silent.start()
    }

    fn stop(&mut self) -> Result<(), PalError> {
        self.running = false;
        #[cfg(target_os = "linux")]
        if let Some(ref mut live) = self.live {
            live.set_active(false);
        } else {
            self.ring.discard_all();
        }
        #[cfg(windows)]
        if let Some(ref mut wasapi) = self.wasapi {
            let _ = wasapi.stop();
        } else {
            self.ring.discard_all();
        }
        #[cfg(not(any(target_os = "linux", windows)))]
        self.ring.discard_all();
        self.silent.stop()
    }

    fn write_interleaved_f32(&mut self, samples: &[f32]) -> Result<usize, PalError> {
        #[cfg(windows)]
        if let Some(ref mut wasapi) = self.wasapi {
            return wasapi.write_interleaved_f32(samples);
        }
        let ch = usize::from(self.format.channels.max(1));
        let slice = &samples[..(samples.len() / ch) * ch];
        let frames = self.ring.push_interleaved(slice) / ch;
        if self.mode == PipeWireSinkMode::SilentRingFallback {
            let _ = self.silent.write_interleaved_f32(&slice[..frames * ch]);
        }
        Ok(frames)
    }

    fn buffered_frames(&self) -> u32 {
        #[cfg(windows)]
        if let Some(ref wasapi) = self.wasapi {
            return wasapi.buffered_frames();
        }
        self.ring.available_frames(self.format.channels)
    }

    fn is_silent(&self) -> bool {
        self.mode == PipeWireSinkMode::SilentRingFallback
    }
}

#[cfg(target_os = "linux")]
fn probe_pipewire_socket() -> Option<PathBuf> {
    let remote = std::env::var_os("PIPEWIRE_REMOTE")
        .unwrap_or_else(|| std::ffi::OsString::from("pipewire-0"));
    let remote_path = PathBuf::from(&remote);
    let candidate = if remote_path.is_absolute() {
        remote_path
    } else {
        PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR")?).join(remote_path)
    };
    candidate.exists().then_some(candidate)
}

#[cfg(target_os = "linux")]
mod linux_pw {
    use std::ffi::{CStr, c_char, c_int, c_void};
    use std::mem::{align_of, offset_of, size_of};
    use std::ptr;
    use std::sync::{Arc, OnceLock};

    use vk_os_pal::AudioFormat;

    use super::AudioRingBuffer;

    const PW_VERSION_STREAM_EVENTS: u32 = 2;
    const PW_DIRECTION_OUTPUT: c_int = 1;
    const PW_ID_ANY: u32 = u32::MAX;
    const PW_STREAM_FLAG_AUTOCONNECT: u32 = 1 << 0;
    const PW_STREAM_FLAG_INACTIVE: u32 = 1 << 1;
    const PW_STREAM_FLAG_MAP_BUFFERS: u32 = 1 << 2;
    const PW_STREAM_FLAG_RT_PROCESS: u32 = 1 << 4;

    const SPA_TYPE_ID: u32 = 3;
    const SPA_TYPE_INT: u32 = 4;
    const SPA_TYPE_OBJECT: u32 = 15;
    const SPA_TYPE_OBJECT_FORMAT: u32 = 262_147;
    const SPA_PARAM_ENUM_FORMAT: u32 = 3;
    const SPA_FORMAT_MEDIA_TYPE: u32 = 1;
    const SPA_FORMAT_MEDIA_SUBTYPE: u32 = 2;
    const SPA_MEDIA_TYPE_AUDIO: u32 = 1;
    const SPA_MEDIA_SUBTYPE_RAW: u32 = 1;
    const SPA_FORMAT_AUDIO_FORMAT: u32 = 65_537;
    const SPA_FORMAT_AUDIO_RATE: u32 = 65_539;
    const SPA_FORMAT_AUDIO_CHANNELS: u32 = 65_540;
    const SPA_AUDIO_FORMAT_F32: u32 = 283;

    #[repr(C)]
    struct SpaChunk {
        offset: u32,
        size: u32,
        stride: i32,
        flags: i32,
    }

    #[repr(C)]
    struct SpaData {
        data_type: u32,
        flags: u32,
        fd: i64,
        mapoffset: u32,
        maxsize: u32,
        data: *mut c_void,
        chunk: *mut SpaChunk,
    }

    #[repr(C)]
    struct SpaBuffer {
        n_metas: u32,
        n_datas: u32,
        metas: *mut c_void,
        datas: *mut SpaData,
    }

    #[repr(C)]
    struct PwBuffer {
        buffer: *mut SpaBuffer,
        user_data: *mut c_void,
        size: u64,
        requested: u64,
        time: u64,
    }

    #[repr(C)]
    struct PwStreamEvents {
        version: u32,
        _pad: u32,
        destroy: Option<unsafe extern "C" fn(*mut c_void)>,
        state_changed: Option<unsafe extern "C" fn(*mut c_void, c_int, c_int, *const c_char)>,
        control_info: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
        io_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *mut c_void, u32)>,
        param_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
        add_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut PwBuffer)>,
        remove_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut PwBuffer)>,
        process: Option<unsafe extern "C" fn(*mut c_void)>,
        drained: Option<unsafe extern "C" fn(*mut c_void)>,
        command: Option<unsafe extern "C" fn(*mut c_void, *const c_void)>,
        trigger_done: Option<unsafe extern "C" fn(*mut c_void)>,
    }

    /// 8-byte aligned SPA POD storage satisfying `SPA_POD_ALIGN == 8`.
    #[repr(C, align(8))]
    struct AlignedSpaPod([u32; 34]);

    const _: () = {
        assert!(size_of::<SpaChunk>() == 16);
        assert!(size_of::<SpaData>() == 40);
        assert!(offset_of!(SpaData, maxsize) == 20);
        assert!(offset_of!(SpaData, data) == 24);
        assert!(offset_of!(SpaData, chunk) == 32);
        assert!(size_of::<SpaBuffer>() == 24);
        assert!(offset_of!(SpaBuffer, n_datas) == 4);
        assert!(offset_of!(SpaBuffer, datas) == 16);
        assert!(size_of::<PwBuffer>() == 40);
        assert!(offset_of!(PwBuffer, size) == 16);
        assert!(offset_of!(PwBuffer, requested) == 24);
        assert!(size_of::<PwStreamEvents>() == 96);
        assert!(offset_of!(PwStreamEvents, process) == 64);
        assert!(align_of::<AlignedSpaPod>() == 8);
    };

    type FnPwInit = unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char);
    type FnThreadLoopNew = unsafe extern "C" fn(*const c_char, *const c_void) -> *mut c_void;
    type FnThreadLoopDestroy = unsafe extern "C" fn(*mut c_void);
    type FnThreadLoopGetLoop = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
    type FnThreadLoopStart = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnThreadLoopStop = unsafe extern "C" fn(*mut c_void);
    type FnThreadLoopLock = unsafe extern "C" fn(*mut c_void);
    type FnThreadLoopUnlock = unsafe extern "C" fn(*mut c_void);
    type FnPropsNewString = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type FnStreamNewSimple = unsafe extern "C" fn(
        *mut c_void, *const c_char, *mut c_void, *const PwStreamEvents, *mut c_void,
    ) -> *mut c_void;
    type FnStreamConnect = unsafe extern "C" fn(
        *mut c_void, c_int, u32, u32, *mut *const c_void, u32,
    ) -> c_int;
    type FnStreamDisconnect = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnStreamDestroy = unsafe extern "C" fn(*mut c_void);
    type FnStreamSetActive = unsafe extern "C" fn(*mut c_void, bool) -> c_int;
    type FnStreamDequeue = unsafe extern "C" fn(*mut c_void) -> *mut PwBuffer;
    type FnStreamQueue = unsafe extern "C" fn(*mut c_void, *mut PwBuffer) -> c_int;

    /// Process-wide PipeWire library handle initialized at most once (`pw_init`) and never
    /// torn down per stream instance so overlapping `PipeWireAudioSink` lifetimes remain sound.
    static GLOBAL_PW_LIB: OnceLock<Option<PwLib>> = OnceLock::new();

    struct PwLib {
        _dl_handle: *mut c_void,
        thread_loop_new: FnThreadLoopNew,
        thread_loop_destroy: FnThreadLoopDestroy,
        thread_loop_get_loop: FnThreadLoopGetLoop,
        thread_loop_start: FnThreadLoopStart,
        thread_loop_stop: FnThreadLoopStop,
        thread_loop_lock: FnThreadLoopLock,
        thread_loop_unlock: FnThreadLoopUnlock,
        props_new_string: FnPropsNewString,
        stream_new_simple: FnStreamNewSimple,
        stream_connect: FnStreamConnect,
        stream_disconnect: FnStreamDisconnect,
        stream_destroy: FnStreamDestroy,
        stream_set_active: FnStreamSetActive,
        stream_dequeue_buffer: FnStreamDequeue,
        stream_queue_buffer: FnStreamQueue,
    }

    // SAFETY: `PwLib` stores immutable `dlsym` function pointers and an immutable `dlopen`
    // handle held for the lifetime of the process inside `GLOBAL_PW_LIB`.
    unsafe impl Send for PwLib {}
    // SAFETY: All PipeWire function pointers are safe to invoke concurrently across independent
    // thread loops once process-global `pw_init` has completed inside `OnceLock::get_or_init`.
    unsafe impl Sync for PwLib {}

    impl PwLib {
        fn global() -> Option<&'static Self> {
            GLOBAL_PW_LIB.get_or_init(Self::load_and_init).as_ref()
        }

        fn load_and_init() -> Option<Self> {
            // SAFETY: Local-scope dynamic load of `libpipewire-0.3.so.0`.
            let handle = unsafe {
                libc::dlopen(c"libpipewire-0.3.so.0".as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL)
            };
            if handle.is_null() {
                return None;
            }
            let sym = |name: &CStr| -> Option<*mut c_void> {
                // SAFETY: `handle` is valid and `name` is NUL-terminated.
                let p = unsafe { libc::dlsym(handle, name.as_ptr()) };
                if p.is_null() { None } else { Some(p) }
            };
            let loaded = (|| -> Option<(FnPwInit, Self)> {
                // SAFETY: All symbols match PipeWire's stream and thread-loop C ABI.
                unsafe {
                    let pw_init = std::mem::transmute::<*mut c_void, FnPwInit>(sym(c"pw_init")?);
                    let lib = Self {
                        _dl_handle: handle,
                        thread_loop_new: std::mem::transmute::<*mut c_void, FnThreadLoopNew>(sym(c"pw_thread_loop_new")?),
                        thread_loop_destroy: std::mem::transmute::<*mut c_void, FnThreadLoopDestroy>(sym(c"pw_thread_loop_destroy")?),
                        thread_loop_get_loop: std::mem::transmute::<*mut c_void, FnThreadLoopGetLoop>(sym(c"pw_thread_loop_get_loop")?),
                        thread_loop_start: std::mem::transmute::<*mut c_void, FnThreadLoopStart>(sym(c"pw_thread_loop_start")?),
                        thread_loop_stop: std::mem::transmute::<*mut c_void, FnThreadLoopStop>(sym(c"pw_thread_loop_stop")?),
                        thread_loop_lock: std::mem::transmute::<*mut c_void, FnThreadLoopLock>(sym(c"pw_thread_loop_lock")?),
                        thread_loop_unlock: std::mem::transmute::<*mut c_void, FnThreadLoopUnlock>(sym(c"pw_thread_loop_unlock")?),
                        props_new_string: std::mem::transmute::<*mut c_void, FnPropsNewString>(sym(c"pw_properties_new_string")?),
                        stream_new_simple: std::mem::transmute::<*mut c_void, FnStreamNewSimple>(sym(c"pw_stream_new_simple")?),
                        stream_connect: std::mem::transmute::<*mut c_void, FnStreamConnect>(sym(c"pw_stream_connect")?),
                        stream_disconnect: std::mem::transmute::<*mut c_void, FnStreamDisconnect>(sym(c"pw_stream_disconnect")?),
                        stream_destroy: std::mem::transmute::<*mut c_void, FnStreamDestroy>(sym(c"pw_stream_destroy")?),
                        stream_set_active: std::mem::transmute::<*mut c_void, FnStreamSetActive>(sym(c"pw_stream_set_active")?),
                        stream_dequeue_buffer: std::mem::transmute::<*mut c_void, FnStreamDequeue>(sym(c"pw_stream_dequeue_buffer")?),
                        stream_queue_buffer: std::mem::transmute::<*mut c_void, FnStreamQueue>(sym(c"pw_stream_queue_buffer")?),
                    };
                    Some((pw_init, lib))
                }
            })();
            match loaded {
                Some((pw_init, lib)) => {
                    // SAFETY: Called exactly once per process inside `OnceLock::get_or_init`;
                    // intentionally never followed by per-instance `pw_deinit`/`dlclose`.
                    unsafe { pw_init(ptr::null_mut(), ptr::null_mut()); }
                    Some(lib)
                }
                None => {
                    // SAFETY: `handle` is non-null and unused when lookup fails.
                    unsafe { libc::dlclose(handle); }
                    None
                }
            }
        }
    }

    /// Builds an 8-byte aligned `SPA_PARAM_EnumFormat` object (`audio/raw`, `F32`, `rate`, `ch`).
    fn build_spa_audio_format_pod(rate: u32, channels: u32) -> AlignedSpaPod {
        AlignedSpaPod([
            128, SPA_TYPE_OBJECT, SPA_TYPE_OBJECT_FORMAT, SPA_PARAM_ENUM_FORMAT,
            SPA_FORMAT_MEDIA_TYPE, 0, 4, SPA_TYPE_ID, SPA_MEDIA_TYPE_AUDIO, 0,
            SPA_FORMAT_MEDIA_SUBTYPE, 0, 4, SPA_TYPE_ID, SPA_MEDIA_SUBTYPE_RAW, 0,
            SPA_FORMAT_AUDIO_FORMAT, 0, 4, SPA_TYPE_ID, SPA_AUDIO_FORMAT_F32, 0,
            SPA_FORMAT_AUDIO_RATE, 0, 4, SPA_TYPE_INT, rate, 0,
            SPA_FORMAT_AUDIO_CHANNELS, 0, 4, SPA_TYPE_INT, channels, 0,
        ])
    }

    struct PwCallbackCtx {
        stream: *mut c_void,
        dequeue: FnStreamDequeue,
        queue: FnStreamQueue,
        ring: Arc<AudioRingBuffer>,
        channels: usize,
        default_period: usize,
    }

    static PW_STREAM_EVENTS: PwStreamEvents = PwStreamEvents {
        version: PW_VERSION_STREAM_EVENTS,
        _pad: 0,
        destroy: None,
        state_changed: None,
        control_info: None,
        io_changed: None,
        param_changed: None,
        add_buffer: None,
        remove_buffer: None,
        process: Some(on_pw_process),
        drained: None,
        command: None,
        trigger_done: None,
    };

    /// Real-time PipeWire audio callback: zero locks, zero heap allocations.
    unsafe extern "C" fn on_pw_process(userdata: *mut c_void) {
        if userdata.is_null() {
            return;
        }
        // SAFETY: `userdata` points to raw-allocated `PwCallbackCtx` alive until stream destroy.
        let ctx = unsafe { &*userdata.cast::<PwCallbackCtx>() };
        if ctx.stream.is_null() {
            return;
        }
        // SAFETY: Dequeueing buffer from `ctx.stream` inside its own `process` callback.
        let pw_buf = unsafe { (ctx.dequeue)(ctx.stream) };
        if pw_buf.is_null() {
            return;
        }
        // SAFETY: `pw_buf` was returned by `pw_stream_dequeue_buffer`.
        let spa_buf = unsafe { (*pw_buf).buffer };
        if !spa_buf.is_null() {
            // SAFETY: `spa_buf` is valid for this process cycle.
            let (n_datas, datas) = unsafe { ((*spa_buf).n_datas, (*spa_buf).datas) };
            if n_datas > 0 && !datas.is_null() {
                // SAFETY: `datas[0]` is valid when `n_datas > 0`.
                let d0 = unsafe { &mut *datas };
                let stride = ctx.channels * size_of::<f32>();
                if !d0.data.is_null() && !d0.chunk.is_null() && stride > 0 {
                    // SAFETY: `d0.chunk` is non-null and owned by this dequeued buffer.
                    let chunk = unsafe { &mut *d0.chunk };
                    let data_f32 = d0.data.cast::<f32>();
                    let max_frames = (d0.maxsize as usize) / stride;
                    // SAFETY: Reading `pw_buf.requested` suggested frame count.
                    let req = unsafe { (*pw_buf).requested as usize };
                    let target_frames = if req > 0 { req.min(max_frames) } else { ctx.default_period.min(max_frames) };
                    let total_samples = target_frames * ctx.channels;
                    if total_samples > 0 && data_f32.is_aligned() {
                        // SAFETY: `data_f32` is aligned and mapped for `d0.maxsize >= total_samples * 4`.
                        let dst = unsafe { std::slice::from_raw_parts_mut(data_f32, total_samples) };
                        let read = ctx.ring.pop_interleaved(dst);
                        if read < total_samples {
                            dst[read..].fill(0.0);
                        }
                        chunk.offset = 0;
                        chunk.stride = stride as i32;
                        chunk.size = (total_samples * size_of::<f32>()) as u32;
                        // SAFETY: Recording produced frame count on `pw_buf`.
                        unsafe { (*pw_buf).size = target_frames as u64; }
                    } else {
                        chunk.offset = 0;
                        chunk.stride = stride as i32;
                        chunk.size = 0;
                        // SAFETY: Zeroing produced frame count when no aligned samples can be written.
                        unsafe { (*pw_buf).size = 0; }
                    }
                }
            }
        }
        // SAFETY: Returning `pw_buf` to `ctx.stream`.
        unsafe { let _ = (ctx.queue)(ctx.stream, pw_buf); }
    }

    pub(super) struct LivePipeWireStream {
        thread_loop: *mut c_void,
        stream: *mut c_void,
        // Owning raw pointer (`Box::into_raw`) so moving `LivePipeWireStream` never violates
        // `Box` `noalias` invariants while the PipeWire RT thread reads `*ctx`.
        ctx: *mut PwCallbackCtx,
        lib: &'static PwLib,
    }

    // SAFETY: `LivePipeWireStream` exclusively owns its PipeWire thread loop, stream, and raw
    // callback context; control calls synchronize through `pw_thread_loop_lock`/`unlock`.
    unsafe impl Send for LivePipeWireStream {}

    impl LivePipeWireStream {
        pub(super) fn connect(format: AudioFormat, ring: Arc<AudioRingBuffer>) -> Option<Self> {
            let lib = PwLib::global()?;
            // SAFETY: Creating named PipeWire thread loop with default properties.
            let thread_loop = unsafe { (lib.thread_loop_new)(c"leonida-audio".as_ptr(), ptr::null()) };
            if thread_loop.is_null() {
                return None;
            }
            // SAFETY: `thread_loop` is non-null.
            let raw_loop = unsafe { (lib.thread_loop_get_loop)(thread_loop) };
            let ctx = Box::into_raw(Box::new(PwCallbackCtx {
                stream: ptr::null_mut(),
                dequeue: lib.stream_dequeue_buffer,
                queue: lib.stream_queue_buffer,
                ring,
                channels: usize::from(format.channels.max(1)),
                default_period: format.period_frames.max(128) as usize,
            }));

            // SAFETY: Locking `thread_loop` before creating and connecting the stream.
            unsafe { (lib.thread_loop_lock)(thread_loop); }
            // SAFETY: Non-variadic property creation; ownership transfers to `pw_stream_new_simple`.
            let props = unsafe {
                (lib.props_new_string)(c"media.type=Audio media.category=Playback media.role=Game".as_ptr())
            };
            // SAFETY: Creating stream attached to `raw_loop` with static events table and raw `ctx`.
            let stream = unsafe {
                (lib.stream_new_simple)(
                    raw_loop,
                    c"Leonida".as_ptr(),
                    props,
                    ptr::addr_of!(PW_STREAM_EVENTS),
                    ctx.cast::<c_void>(),
                )
            };
            if stream.is_null() {
                // SAFETY: Unlock, destroy loop, and reclaim `ctx` on failure.
                unsafe {
                    (lib.thread_loop_unlock)(thread_loop);
                    (lib.thread_loop_destroy)(thread_loop);
                    drop(Box::from_raw(ctx));
                }
                return None;
            }
            // SAFETY: RT thread has not started yet; write `stream` pointer into `ctx`.
            unsafe { (*ctx).stream = stream; }

            let pod = build_spa_audio_format_pod(format.sample_rate_hz, u32::from(format.channels.max(1)));
            let mut params = [ptr::addr_of!(pod).cast::<c_void>()];
            let flags = PW_STREAM_FLAG_AUTOCONNECT
                | PW_STREAM_FLAG_MAP_BUFFERS
                | PW_STREAM_FLAG_RT_PROCESS
                | PW_STREAM_FLAG_INACTIVE;
            // SAFETY: Connecting playback stream with 8-byte aligned SPA format POD.
            let rc = unsafe {
                (lib.stream_connect)(stream, PW_DIRECTION_OUTPUT, PW_ID_ANY, flags, params.as_mut_ptr(), 1)
            };
            if rc < 0 {
                // SAFETY: Destroy stream while holding `thread_loop_lock`, then unlock & reclaim.
                unsafe {
                    (lib.stream_destroy)(stream);
                    (lib.thread_loop_unlock)(thread_loop);
                    (lib.thread_loop_destroy)(thread_loop);
                    drop(Box::from_raw(ctx));
                }
                return None;
            }
            // SAFETY: Unlocking `thread_loop` before starting it.
            unsafe { (lib.thread_loop_unlock)(thread_loop); }

            // SAFETY: Starting PipeWire background thread loop.
            if unsafe { (lib.thread_loop_start)(thread_loop) } < 0 {
                // SAFETY: Re-acquire `thread_loop_lock` around disconnect/destroy before reclaiming.
                unsafe {
                    (lib.thread_loop_lock)(thread_loop);
                    let _ = (lib.stream_disconnect)(stream);
                    (lib.stream_destroy)(stream);
                    (lib.thread_loop_unlock)(thread_loop);
                    (lib.thread_loop_destroy)(thread_loop);
                    drop(Box::from_raw(ctx));
                }
                return None;
            }
            Some(Self { thread_loop, stream, ctx, lib })
        }

        pub(super) fn set_active(&mut self, active: bool) {
            // SAFETY: Control calls on `self.stream` are serialized under `pw_thread_loop_lock`.
            unsafe {
                (self.lib.thread_loop_lock)(self.thread_loop);
                let _ = (self.lib.stream_set_active)(self.stream, active);
                (self.lib.thread_loop_unlock)(self.thread_loop);
            }
        }
    }

    impl Drop for LivePipeWireStream {
        fn drop(&mut self) {
            // SAFETY: Disconnect and destroy stream under loop lock, stop and destroy thread loop,
            // THEN reclaim `ctx`. The process-wide `OnceLock<Option<PwLib>>` remains live.
            unsafe {
                if !self.thread_loop.is_null() {
                    (self.lib.thread_loop_lock)(self.thread_loop);
                }
                if !self.stream.is_null() {
                    let _ = (self.lib.stream_disconnect)(self.stream);
                    (self.lib.stream_destroy)(self.stream);
                    self.stream = ptr::null_mut();
                }
                if !self.thread_loop.is_null() {
                    (self.lib.thread_loop_unlock)(self.thread_loop);
                    (self.lib.thread_loop_stop)(self.thread_loop);
                    (self.lib.thread_loop_destroy)(self.thread_loop);
                    self.thread_loop = ptr::null_mut();
                }
                if !self.ctx.is_null() {
                    drop(Box::from_raw(self.ctx));
                    self.ctx = ptr::null_mut();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lock_free_spsc_ring_wraps_cleanly_without_allocation() {
        let ring = AudioRingBuffer::new(1024);
        assert_eq!(ring.capacity_samples(), 1024);
        let input: Vec<f32> = (0..700).map(|i| (i as f32) * 0.001).collect();
        assert_eq!(ring.push_interleaved(&input), 700);
        assert_eq!(ring.available_samples(), 700);
        let mut out = vec![0.0f32; 500];
        assert_eq!(ring.pop_interleaved(&mut out), 500);
        assert_eq!(out[..500], input[..500]);
        let second = vec![0.5f32; 600];
        assert_eq!(ring.push_interleaved(&second), 600);
        assert_eq!(ring.available_samples(), 800);
        let mut out2 = vec![0.0f32; 800];
        assert_eq!(ring.pop_interleaved(&mut out2), 800);
        assert_eq!(&out2[..200], &input[500..700]);
        assert_eq!(&out2[200..800], &second[..]);
        assert_eq!(ring.available_samples(), 0);
    }
}

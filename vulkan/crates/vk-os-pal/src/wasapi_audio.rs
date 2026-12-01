//! Native Windows shared-mode event-driven WASAPI audio output sink (`WasapiAudioSink`)
//! implementing [`AudioSink`], backed by a lock-free SPSC PCM ring buffer with automatic
//! fallback to [`SilentAudioSink`] + ring drain when `--no-audio` is active or no audio
//! endpoint is reachable (e.g., headless CI or Wine without an audio daemon).

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};

use windows_sys::Win32::Foundation::{CloseHandle, FreeLibrary, HANDLE, S_FALSE, S_OK, WAIT_OBJECT_0};
use windows_sys::Win32::Media::Audio::{
    AUDCLNT_E_DEVICE_INVALIDATED, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
    AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
    MMDeviceEnumerator, WAVEFORMATEX, WAVEFORMATEXTENSIBLE, WAVEFORMATEXTENSIBLE_0, eConsole,
    eRender,
};
use windows_sys::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent, WaitForMultipleObjects};
use windows_sys::core::{GUID, HRESULT};

use crate::error::PalError;
use crate::host_io::{AudioFormat, AudioSink, ChannelLayout, SilentAudioSink};

/// Default SPSC ring buffer capacity in `f32` samples (8192 stereo frames @ 48 kHz ≈ 170 ms).
pub const DEFAULT_WASAPI_RING_SAMPLES: usize = 16_384;

/// `RPC_E_CHANGED_MODE` (`0x80010106`): COM already initialized with a different concurrency model.
const RPC_E_CHANGED_MODE: HRESULT = 0x8001_0106_u32 as i32;
/// `WAVE_FORMAT_EXTENSIBLE` tag (`0xFFFE`).
const WAVE_FORMAT_EXTENSIBLE_TAG: u16 = 0xFFFE;

/// `IID_IMMDeviceEnumerator` (`{A95664D2-9614-4F35-A746-DE8DB63617E6}`).
const IID_IMM_DEVICE_ENUMERATOR: GUID = GUID::from_u128(0xa95664d2_9614_4f35_a746_de8db63617e6);
/// `IID_IAudioClient` (`{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}`).
const IID_IAUDIO_CLIENT: GUID = GUID::from_u128(0x1cb9ad4c_dbfa_4c32_b178_c2f568a703b2);
/// `IID_IAudioRenderClient` (`{F294ACFC-3146-4483-A7BF-ADDCA7C260E2}`).
const IID_IAUDIO_RENDER_CLIENT: GUID = GUID::from_u128(0xf294acfc_3146_4483_a7bf_addca7c260e2);
/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` (`{00000003-0000-0010-8000-00AA00389B71}`).
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: GUID =
    GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);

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
/// zero heap allocations and zero blocking syscalls, with per-side atomic try-acquire guards.
pub struct WasapiRingBuffer {
    buf: Box<[UnsafeCell<f32>]>,
    mask: usize,
    write_pos: CachePaddedAtomicUsize,
    read_pos: CachePaddedAtomicUsize,
    producer_busy: CachePaddedAtomicBool,
    consumer_busy: CachePaddedAtomicBool,
}

// SAFETY: Slots between `read_pos` and `write_pos` are synchronized via `Acquire`/`Release`
// orderings, and `producer_busy` / `consumer_busy` guarantee at most one active writer and
// one active reader at any instant.
unsafe impl Send for WasapiRingBuffer {}
// SAFETY: See `Send` safety invariant above.
unsafe impl Sync for WasapiRingBuffer {}

impl WasapiRingBuffer {
    /// Creates a new power-of-two SPSC ring buffer with capacity `>= min_samples.max(1024)`.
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

    /// Non-blocking producer push of interleaved `f32` PCM samples.
    pub fn push_interleaved(&self, samples: &[f32]) -> usize {
        self.push_interleaved_frames(samples, 1)
    }

    /// Non-blocking producer push of complete multi-channel `f32` PCM frames.
    ///
    /// Always writes an exact multiple of `channels.max(1)` samples so channel alignment is
    /// preserved even when a power-of-two ring fills up for non-power-of-two channel counts
    /// (such as 6-channel 5.1 surround). Returns the number of `f32` samples written.
    pub fn push_interleaved_frames(&self, samples: &[f32], channels: usize) -> usize {
        let Some(_guard) = TrySideGuard::try_acquire(&self.producer_busy.0) else {
            return 0;
        };
        let ch = channels.max(1);
        let cap = self.buf.len();
        let w = self.write_pos.0.load(Ordering::Relaxed);
        let r = self.read_pos.0.load(Ordering::Acquire);
        let free = cap.saturating_sub(w.wrapping_sub(r));
        let to_write = (samples.len().min(free) / ch) * ch;
        if to_write == 0 {
            return 0;
        }
        for (i, &sample) in samples[..to_write].iter().enumerate() {
            let slot = (w.wrapping_add(i)) & self.mask;
            // SAFETY: `_guard` ensures exclusive producer access to `[w, w + to_write)`.
            unsafe {
                *self.buf[slot].get() = sample;
            }
        }
        self.write_pos
            .0
            .store(w.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Real-time-safe consumer pop of interleaved `f32` PCM samples into `out`.
    pub fn pop_interleaved(&self, out: &mut [f32]) -> usize {
        self.pop_interleaved_frames(out, 1)
    }

    /// Real-time-safe consumer pop of complete multi-channel `f32` PCM frames into `out`.
    ///
    /// Always pops an exact multiple of `channels.max(1)` samples so channel alignment never
    /// drifts across partial buffers or non-power-of-two channel layouts (such as 5.1 surround).
    pub fn pop_interleaved_frames(&self, out: &mut [f32], channels: usize) -> usize {
        let Some(_guard) = TrySideGuard::try_acquire(&self.consumer_busy.0) else {
            return 0;
        };
        let ch = channels.max(1);
        let r = self.read_pos.0.load(Ordering::Relaxed);
        let w = self.write_pos.0.load(Ordering::Acquire);
        let to_read = (out.len().min(w.wrapping_sub(r)) / ch) * ch;
        if to_read == 0 {
            return 0;
        }
        for (i, dst) in out[..to_read].iter_mut().enumerate() {
            let slot = (r.wrapping_add(i)) & self.mask;
            // SAFETY: `_guard` ensures exclusive consumer access to `[r, r + to_read)` after
            // observing the producer's `Release` store of `write_pos`.
            *dst = unsafe { *self.buf[slot].get() };
        }
        self.read_pos
            .0
            .store(r.wrapping_add(to_read), Ordering::Release);
        to_read
    }

    /// Fast consumer-side discard of all queued samples.
    pub fn discard_all(&self) {
        let Some(_guard) = TrySideGuard::try_acquire(&self.consumer_busy.0) else {
            return;
        };
        let w = self.write_pos.0.load(Ordering::Acquire);
        self.read_pos.0.store(w, Ordering::Release);
    }
}

/// Active backend mode of [`WasapiAudioSink`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WasapiSinkMode {
    /// Connected live shared-mode event-driven WASAPI playback stream.
    LiveWasapi,
    /// Silent fallback (`SilentAudioSink` + in-memory SPSC ring buffer drain).
    SilentRingFallback,
}

/// RAII COM apartment initializer for the WASAPI pump thread.
struct ComInitGuard {
    should_uninit: bool,
}

impl ComInitGuard {
    fn enter_mta() -> Result<Self, HRESULT> {
        // SAFETY: Initializes COM MTA on the dedicated audio worker thread.
        let hr = unsafe { CoInitializeEx(ptr::null(), COINIT_MULTITHREADED as u32) };
        if hr == S_OK || hr == S_FALSE {
            Ok(Self {
                should_uninit: true,
            })
        } else if hr == RPC_E_CHANGED_MODE {
            Ok(Self {
                should_uninit: false,
            })
        } else {
            Err(hr)
        }
    }
}

impl Drop for ComInitGuard {
    fn drop(&mut self) {
        if self.should_uninit {
            // SAFETY: Balanced with `CoInitializeEx` on the same thread after all COM pointers drop.
            unsafe {
                CoUninitialize();
            }
        }
    }
}

/// RAII COM interface pointer calling `IUnknown::Release` (vtable slot 2) on `Drop`.
struct ComPtr(*mut c_void);

impl ComPtr {
    #[inline]
    const fn as_ptr(&self) -> *mut c_void {
        self.0
    }

    /// Reads raw function pointer at vtable `slot`.
    ///
    /// # Safety
    /// `self.0` must be a live COM interface pointer whose vtable has at least `slot + 1` entries.
    #[inline]
    unsafe fn vtbl_slot(&self, slot: usize) -> *const c_void {
        // SAFETY: First word of every COM object is its vtable pointer.
        unsafe {
            let vtbl = *(self.0 as *const *const *const c_void);
            *vtbl.add(slot)
        }
    }
}

impl Drop for ComPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Every COM interface derives from `IUnknown` where vtable slot 2 is `Release`.
            unsafe {
                let release_fn: unsafe extern "system" fn(*mut c_void) -> u32 =
                    core::mem::transmute(self.vtbl_slot(2));
                let _ = release_fn(self.0);
            }
            self.0 = ptr::null_mut();
        }
    }
}

/// RAII Win32 `HANDLE` guard closing on `Drop`.
struct OwnedHandle(HANDLE);

impl OwnedHandle {
    #[inline]
    const fn raw(&self) -> HANDLE {
        self.0
    }
}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is a valid owned Win32 kernel handle.
            unsafe {
                let _ = CloseHandle(self.0);
            }
            self.0 = ptr::null_mut();
        }
    }
}

/// Best-effort MMCSS `"Pro Audio"` thread priority boost via dynamically loaded `avrt.dll`.
struct MmcssGuard {
    module: *mut c_void,
    task_handle: HANDLE,
    revert_fn: Option<unsafe extern "system" fn(HANDLE) -> i32>,
}

impl MmcssGuard {
    fn enter_pro_audio() -> Self {
        const AVRT_W: &[u16] = &[
            b'a' as u16,
            b'v' as u16,
            b'r' as u16,
            b't' as u16,
            b'.' as u16,
            b'd' as u16,
            b'l' as u16,
            b'l' as u16,
            0,
        ];
        const PRO_AUDIO_W: &[u16] = &[
            b'P' as u16,
            b'r' as u16,
            b'o' as u16,
            b' ' as u16,
            b'A' as u16,
            b'u' as u16,
            b'd' as u16,
            b'i' as u16,
            b'o' as u16,
            0,
        ];
        type AvSetFn = unsafe extern "system" fn(*const u16, *mut u32) -> HANDLE;
        type AvRevertFn = unsafe extern "system" fn(HANDLE) -> i32;

        // SAFETY: `AVRT_W` is a valid NUL-terminated UTF-16 DLL name.
        let module = unsafe { LoadLibraryW(AVRT_W.as_ptr()) };
        if module.is_null() {
            return Self {
                module: ptr::null_mut(),
                task_handle: ptr::null_mut(),
                revert_fn: None,
            };
        }
        // SAFETY: `module` is a live `HMODULE` for `avrt.dll` and exports match Windows SDK ABI.
        unsafe {
            type FarProc = unsafe extern "system" fn() -> isize;
            let set_fn = GetProcAddress(
                module,
                c"AvSetMmThreadCharacteristicsW".as_ptr().cast::<u8>(),
            )
            .map(|f| core::mem::transmute::<FarProc, AvSetFn>(f));
            let revert_fn = GetProcAddress(
                module,
                c"AvRevertMmThreadCharacteristics".as_ptr().cast::<u8>(),
            )
            .map(|f| core::mem::transmute::<FarProc, AvRevertFn>(f));
            if let Some(set_mm) = set_fn {
                let mut task_idx = 0u32;
                let task_handle = set_mm(PRO_AUDIO_W.as_ptr(), &mut task_idx);
                if !task_handle.is_null() {
                    return Self {
                        module,
                        task_handle,
                        revert_fn,
                    };
                }
            }
            let _ = FreeLibrary(module);
        }
        Self {
            module: ptr::null_mut(),
            task_handle: ptr::null_mut(),
            revert_fn: None,
        }
    }
}

impl Drop for MmcssGuard {
    fn drop(&mut self) {
        if !self.task_handle.is_null()
            && let Some(revert) = self.revert_fn
        {
            // SAFETY: `self.task_handle` was returned by `AvSetMmThreadCharacteristicsW` on this thread.
            unsafe {
                let _ = revert(self.task_handle);
            }
        }
        if !self.module.is_null() {
            // SAFETY: `self.module` was loaded by `LoadLibraryW("avrt.dll")`.
            unsafe {
                let _ = FreeLibrary(self.module);
            }
        }
    }
}

const fn channel_mask_for_layout(layout: ChannelLayout) -> u32 {
    match layout {
        ChannelLayout::Mono => 0x4,        // SPEAKER_FRONT_CENTER
        ChannelLayout::Stereo => 0x3,      // FL | FR
        ChannelLayout::Surround51 => 0x3F, // FL | FR | FC | LFE | BL | BR
        ChannelLayout::Surround71 => 0x63F, // FL | FR | FC | LFE | BL | BR | SL | SR
    }
}

fn build_waveformat_extensible_f32(format: AudioFormat) -> WAVEFORMATEXTENSIBLE {
    let channels = format.channels.max(1);
    let sample_rate = format.sample_rate_hz.max(8_000);
    let block_align = channels.saturating_mul(4);
    let avg_bytes_per_sec = sample_rate.saturating_mul(u32::from(block_align));
    WAVEFORMATEXTENSIBLE {
        Format: WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_EXTENSIBLE_TAG,
            nChannels: channels,
            nSamplesPerSec: sample_rate,
            nAvgBytesPerSec: avg_bytes_per_sec,
            nBlockAlign: block_align,
            wBitsPerSample: 32,
            cbSize: (size_of::<WAVEFORMATEXTENSIBLE>() - size_of::<WAVEFORMATEX>()) as u16,
        },
        Samples: WAVEFORMATEXTENSIBLE_0 {
            wValidBitsPerSample: 32,
        },
        dwChannelMask: channel_mask_for_layout(format.layout),
        SubFormat: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    }
}

fn hr_to_pal(op: &'static str, hr: HRESULT) -> PalError {
    PalError::from_os_code(op, hr)
}

unsafe fn pump_wasapi_render_frames(
    audio_client: &ComPtr,
    render_client: &ComPtr,
    ring: &WasapiRingBuffer,
    buffer_frames: u32,
    channels: usize,
) -> HRESULT {
    type GetCurrentPaddingFn = unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT;
    type GetBufferFn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut u8) -> HRESULT;
    type ReleaseBufferFn = unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT;

    let mut padding = 0u32;
    // SAFETY: `audio_client` is a live `IAudioClient` (slot 6 = `GetCurrentPadding`).
    let hr_pad = unsafe {
        let f: GetCurrentPaddingFn = core::mem::transmute(audio_client.vtbl_slot(6));
        f(audio_client.as_ptr(), &mut padding)
    };
    if hr_pad < 0 {
        return hr_pad;
    }
    let avail_frames = buffer_frames.saturating_sub(padding);
    if avail_frames == 0 {
        return S_OK;
    }

    let mut data_ptr: *mut u8 = ptr::null_mut();
    // SAFETY: `render_client` is a live `IAudioRenderClient` (slot 3 = `GetBuffer`).
    let hr_buf = unsafe {
        let f: GetBufferFn = core::mem::transmute(render_client.vtbl_slot(3));
        f(render_client.as_ptr(), avail_frames, &mut data_ptr)
    };
    if hr_buf < 0 {
        return hr_buf;
    }

    let frames_written = if !data_ptr.is_null() {
        let ch = channels.max(1);
        let total_samples = (avail_frames as usize).saturating_mul(ch);
        // Copy via an aligned intermediate stack buffer because `IAudioRenderClient::GetBuffer`
        // returns `*mut u8` without a guaranteed `align_of::<f32>()` contract on every driver.
        // Round chunk size down to a whole-frame multiple of `ch` so non-power-of-two layouts
        // (such as 6-channel 5.1) never split a frame across pops.
        let mut scratch = [0.0f32; 512];
        let max_chunk = (scratch.len() / ch).max(1) * ch;
        let max_chunk = max_chunk.min(scratch.len());
        let mut written = 0usize;
        while written < total_samples {
            let chunk = (total_samples - written).min(max_chunk);
            let popped = ring.pop_interleaved_frames(&mut scratch[..chunk], ch);
            if popped < chunk {
                scratch[popped..chunk].fill(0.0);
            }
            let byte_off = written * size_of::<f32>();
            let byte_len = chunk * size_of::<f32>();
            // SAFETY: `data_ptr` holds `avail_frames * ch * 4` writable bytes until `ReleaseBuffer`.
            unsafe {
                ptr::copy_nonoverlapping(
                    scratch.as_ptr().cast::<u8>(),
                    data_ptr.add(byte_off),
                    byte_len,
                );
            }
            written += chunk;
        }
        avail_frames
    } else {
        0
    };

    // SAFETY: `render_client` is a live `IAudioRenderClient` (slot 4 = `ReleaseBuffer`).
    unsafe {
        let f: ReleaseBufferFn = core::mem::transmute(render_client.vtbl_slot(4));
        f(render_client.as_ptr(), frames_written, 0)
    }
}

struct LiveWasapiStream {
    active: Arc<AtomicBool>,
    stop_event_raw: usize,
    state_event_raw: usize,
    thread: Option<JoinHandle<()>>,
}

// SAFETY: Event handle integers are only signaled via Win32 `SetEvent` while `thread` is alive
// and closed strictly after `thread.join()` completes in `Drop`.
unsafe impl Send for LiveWasapiStream {}

impl LiveWasapiStream {
    fn connect(format: AudioFormat, ring: Arc<WasapiRingBuffer>) -> Result<Self, PalError> {
        // SAFETY: Creating anonymous unnamed Win32 event objects for shutdown and state sync.
        let stop_ev = unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) };
        if stop_ev.is_null() {
            return Err(PalError::Unsupported {
                feature: "WasapiAudioSink",
                reason: "CreateEventW(stop_event) failed".to_string(),
            });
        }
        // SAFETY: Creating auto-reset Win32 event for start/stop transitions.
        let state_ev = unsafe { CreateEventW(ptr::null(), 0, 0, ptr::null()) };
        if state_ev.is_null() {
            // SAFETY: Clean up `stop_ev` before returning error.
            unsafe {
                let _ = CloseHandle(stop_ev);
            }
            return Err(PalError::Unsupported {
                feature: "WasapiAudioSink",
                reason: "CreateEventW(state_event) failed".to_string(),
            });
        }

        let stop_event_raw = stop_ev as usize;
        let state_event_raw = state_ev as usize;
        let active = Arc::new(AtomicBool::new(false));
        let active_for_thread = Arc::clone(&active);
        let (tx, rx) = mpsc::sync_channel::<Result<(), PalError>>(1);

        let spawned = thread::Builder::new()
            .name("leonida-wasapi".to_string())
            .spawn(move || {
                run_wasapi_thread(
                    format,
                    ring,
                    active_for_thread,
                    stop_event_raw as HANDLE,
                    state_event_raw as HANDLE,
                    tx,
                );
            });

        let handle = match spawned {
            Ok(h) => h,
            Err(e) => {
                // SAFETY: Thread was never started; close both handles immediately.
                unsafe {
                    let _ = CloseHandle(stop_ev);
                    let _ = CloseHandle(state_ev);
                }
                return Err(PalError::from_io("spawn(leonida-wasapi)", e));
            }
        };

        match rx.recv() {
            Ok(Ok(())) => Ok(Self {
                active,
                stop_event_raw,
                state_event_raw,
                thread: Some(handle),
            }),
            Ok(Err(err)) => {
                let _ = handle.join();
                // SAFETY: Thread exited with init error; join completed before closing event handles.
                unsafe {
                    let _ = CloseHandle(stop_ev);
                    let _ = CloseHandle(state_ev);
                }
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                // SAFETY: Thread exited before signaling init; close event handles.
                unsafe {
                    let _ = CloseHandle(stop_ev);
                    let _ = CloseHandle(state_ev);
                }
                Err(PalError::Unsupported {
                    feature: "WasapiAudioSink",
                    reason: "WASAPI worker terminated during initialization".to_string(),
                })
            }
        }
    }

    fn set_active(&self, running: bool) {
        self.active.store(running, Ordering::Release);
        // SAFETY: `state_event_raw` remains open until `Drop` joins the WASAPI thread.
        unsafe {
            let _ = SetEvent(self.state_event_raw as HANDLE);
        }
    }
}

impl Drop for LiveWasapiStream {
    fn drop(&mut self) {
        self.active.store(false, Ordering::Release);
        // SAFETY: Signal `stop_event` to wake `WaitForMultipleObjects` immediately.
        unsafe {
            let _ = SetEvent(self.stop_event_raw as HANDLE);
        }
        if let Some(handle) = self.thread.take()
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }
        // SAFETY: Worker thread has exited; safe to close both event handles once.
        unsafe {
            let _ = CloseHandle(self.stop_event_raw as HANDLE);
            let _ = CloseHandle(self.state_event_raw as HANDLE);
        }
    }
}

fn run_wasapi_thread(
    format: AudioFormat,
    ring: Arc<WasapiRingBuffer>,
    active: Arc<AtomicBool>,
    stop_event: HANDLE,
    state_event: HANDLE,
    init_tx: mpsc::SyncSender<Result<(), PalError>>,
) {
    let _com = match ComInitGuard::enter_mta() {
        Ok(g) => g,
        Err(hr) => {
            let _ = init_tx.send(Err(hr_to_pal("CoInitializeEx(WASAPI)", hr)));
            return;
        }
    };
    let _mmcss = MmcssGuard::enter_pro_audio();

    // Create the buffer-ready event BEFORE any COM object so reverse-order drop guarantees every
    // COM interface (`render_client`, `audio_client`, `device`, `enumerator`) releases before
    // `CloseHandle(audio_event)` on both normal exit and early-return error paths.
    // SAFETY: Creating an unnamed auto-reset event owned by this thread.
    let audio_ev_raw = unsafe { CreateEventW(ptr::null(), 0, 0, ptr::null()) };
    if audio_ev_raw.is_null() {
        let _ = init_tx.send(Err(PalError::Unsupported {
            feature: "WasapiAudioSink",
            reason: "CreateEventW(audio_ready) failed".to_string(),
        }));
        return;
    }
    let audio_event = OwnedHandle(audio_ev_raw);

    // 1. Create `IMMDeviceEnumerator`.
    let mut enum_raw: *mut c_void = ptr::null_mut();
    // SAFETY: COM MTA is initialized above and GUID pointers are static.
    let hr_enum = unsafe {
        CoCreateInstance(
            &MMDeviceEnumerator,
            ptr::null_mut(),
            CLSCTX_ALL,
            &IID_IMM_DEVICE_ENUMERATOR,
            &mut enum_raw,
        )
    };
    if hr_enum < 0 || enum_raw.is_null() {
        let _ = init_tx.send(Err(hr_to_pal("CoCreateInstance(MMDeviceEnumerator)", hr_enum)));
        return;
    }
    let enumerator = ComPtr(enum_raw);

    // 2. Acquire default console render endpoint (`GetDefaultAudioEndpoint`, slot 4).
    let mut dev_raw: *mut c_void = ptr::null_mut();
    // SAFETY: `enumerator` is a live `IMMDeviceEnumerator` (slot 4 = `GetDefaultAudioEndpoint`).
    let hr_dev = unsafe {
        type GetDefaultFn = unsafe extern "system" fn(*mut c_void, i32, i32, *mut *mut c_void) -> HRESULT;
        let f: GetDefaultFn = core::mem::transmute(enumerator.vtbl_slot(4));
        f(enumerator.as_ptr(), eRender, eConsole, &mut dev_raw)
    };
    if hr_dev < 0 || dev_raw.is_null() {
        let _ = init_tx.send(Err(hr_to_pal("IMMDeviceEnumerator::GetDefaultAudioEndpoint", hr_dev)));
        return;
    }
    let device = ComPtr(dev_raw);

    // 3. Activate `IAudioClient` (`IMMDevice::Activate`, slot 3).
    let mut client_raw: *mut c_void = ptr::null_mut();
    // SAFETY: `device` is a live `IMMDevice` (slot 3 = `Activate`).
    let hr_act = unsafe {
        type ActivateFn = unsafe extern "system" fn(
            *mut c_void,
            *const GUID,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> HRESULT;
        let f: ActivateFn = core::mem::transmute(device.vtbl_slot(3));
        f(
            device.as_ptr(),
            &IID_IAUDIO_CLIENT,
            CLSCTX_ALL,
            ptr::null_mut(),
            &mut client_raw,
        )
    };
    if hr_act < 0 || client_raw.is_null() {
        let _ = init_tx.send(Err(hr_to_pal("IMMDevice::Activate(IAudioClient)", hr_act)));
        return;
    }
    let audio_client = ComPtr(client_raw);

    // 4. Initialize shared-mode event-driven stream with automatic PCM/SRC conversion so 48 kHz
    //    `f32` works cleanly even when host hardware or Wine runs at 44.1 kHz.
    let wfext = build_waveformat_extensible_f32(format);
    let stream_flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
        | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
        | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
    // 40 ms shared buffer in 100-nanosecond units (`400_000` hns).
    let buffer_duration_hns: i64 = 400_000;
    // SAFETY: `audio_client` is a live `IAudioClient` (slot 3 = `Initialize`) and `wfext` is valid.
    let hr_init = unsafe {
        type InitializeFn = unsafe extern "system" fn(
            *mut c_void,
            i32,
            u32,
            i64,
            i64,
            *const WAVEFORMATEX,
            *const GUID,
        ) -> HRESULT;
        let f: InitializeFn = core::mem::transmute(audio_client.vtbl_slot(3));
        f(
            audio_client.as_ptr(),
            AUDCLNT_SHAREMODE_SHARED,
            stream_flags,
            buffer_duration_hns,
            0,
            (&raw const wfext.Format).cast::<WAVEFORMATEX>(),
            ptr::null(),
        )
    };
    if hr_init < 0 {
        let _ = init_tx.send(Err(hr_to_pal("IAudioClient::Initialize", hr_init)));
        return;
    }

    // 5. Attach buffer-ready auto-reset event (`IAudioClient::SetEventHandle`, slot 13).
    // SAFETY: `audio_client` is initialized with `AUDCLNT_STREAMFLAGS_EVENTCALLBACK` (slot 13),
    // and `audio_event` was declared before `audio_client` so it outlives `audio_client` on every path.
    let hr_ev = unsafe {
        type SetEventHandleFn = unsafe extern "system" fn(*mut c_void, HANDLE) -> HRESULT;
        let f: SetEventHandleFn = core::mem::transmute(audio_client.vtbl_slot(13));
        f(audio_client.as_ptr(), audio_event.raw())
    };
    if hr_ev < 0 {
        let _ = init_tx.send(Err(hr_to_pal("IAudioClient::SetEventHandle", hr_ev)));
        return;
    }

    // 6. Query buffer frame capacity (`IAudioClient::GetBufferSize`, slot 4).
    let mut buffer_frames = 0u32;
    // SAFETY: `audio_client` is initialized (slot 4 = `GetBufferSize`).
    let hr_size = unsafe {
        type GetBufferSizeFn = unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT;
        let f: GetBufferSizeFn = core::mem::transmute(audio_client.vtbl_slot(4));
        f(audio_client.as_ptr(), &mut buffer_frames)
    };
    if hr_size < 0 || buffer_frames == 0 {
        let _ = init_tx.send(Err(hr_to_pal("IAudioClient::GetBufferSize", hr_size)));
        return;
    }

    // 7. Obtain `IAudioRenderClient` (`IAudioClient::GetService`, slot 14).
    let mut render_raw: *mut c_void = ptr::null_mut();
    // SAFETY: `audio_client` is initialized (slot 14 = `GetService`).
    let hr_svc = unsafe {
        type GetServiceFn =
            unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT;
        let f: GetServiceFn = core::mem::transmute(audio_client.vtbl_slot(14));
        f(audio_client.as_ptr(), &IID_IAUDIO_RENDER_CLIENT, &mut render_raw)
    };
    if hr_svc < 0 || render_raw.is_null() {
        let _ = init_tx.send(Err(hr_to_pal("IAudioClient::GetService(IAudioRenderClient)", hr_svc)));
        return;
    }
    let render_client = ComPtr(render_raw);

    // Initialization complete — release caller synchronously!
    let _ = init_tx.send(Ok(()));

    let channels = usize::from(format.channels.max(1));
    let mut started = false;
    let mut device_lost = false;

    loop {
        let want_active = active.load(Ordering::Acquire) && !device_lost;
        if want_active && !started {
            // Pre-fill buffer before `Start` to prevent initial click/underrun.
            // SAFETY: Both COM clients are live on this thread.
            let hr_pre = unsafe {
                pump_wasapi_render_frames(&audio_client, &render_client, &ring, buffer_frames, channels)
            };
            if hr_pre == AUDCLNT_E_DEVICE_INVALIDATED {
                device_lost = true;
            } else {
                // SAFETY: `audio_client` is live on this thread (slot 10 = `Start`).
                let hr_start = unsafe {
                    type StartFn = unsafe extern "system" fn(*mut c_void) -> HRESULT;
                    let f: StartFn = core::mem::transmute(audio_client.vtbl_slot(10));
                    f(audio_client.as_ptr())
                };
                if hr_start >= 0 {
                    started = true;
                } else if hr_start == AUDCLNT_E_DEVICE_INVALIDATED {
                    device_lost = true;
                }
            }
        } else if !want_active && started {
            // SAFETY: `audio_client` is live on this thread (slot 11 = `Stop`, slot 12 = `Reset`).
            unsafe {
                type StopResetFn = unsafe extern "system" fn(*mut c_void) -> HRESULT;
                let stop_fn: StopResetFn = core::mem::transmute(audio_client.vtbl_slot(11));
                let reset_fn: StopResetFn = core::mem::transmute(audio_client.vtbl_slot(12));
                let _ = stop_fn(audio_client.as_ptr());
                let _ = reset_fn(audio_client.as_ptr());
            }
            started = false;
        }

        let handles_started = [stop_event, state_event, audio_event.raw()];
        let handles_stopped = [stop_event, state_event];
        let (wait_slice, timeout_ms) = if started {
            (&handles_started[..], 250u32)
        } else {
            (&handles_stopped[..], 250u32)
        };
        // SAFETY: All event handles in `wait_slice` are valid for the duration of this thread.
        let wait = unsafe {
            WaitForMultipleObjects(wait_slice.len() as u32, wait_slice.as_ptr(), 0, timeout_ms)
        };
        if wait == WAIT_OBJECT_0 {
            break;
        }
        if started && active.load(Ordering::Acquire) {
            // SAFETY: Both COM clients are live on this thread.
            let hr = unsafe {
                pump_wasapi_render_frames(&audio_client, &render_client, &ring, buffer_frames, channels)
            };
            if hr == AUDCLNT_E_DEVICE_INVALIDATED {
                device_lost = true;
                started = false;
            }
        }
    }

    if started {
        // SAFETY: Stop the WASAPI stream before releasing COM interfaces.
        unsafe {
            type StopFn = unsafe extern "system" fn(*mut c_void) -> HRESULT;
            let stop_fn: StopFn = core::mem::transmute(audio_client.vtbl_slot(11));
            let _ = stop_fn(audio_client.as_ptr());
        }
    }
    // Drop COM objects strictly before `audio_event` and `_com` (`CoUninitialize`).
    drop(render_client);
    drop(audio_client);
    drop(device);
    drop(enumerator);
    drop(audio_event);
}

/// Windows WASAPI audio output sink implementing [`AudioSink`] over a lock-free SPSC ring buffer,
/// with automatic fallback to [`SilentAudioSink`] + ring drain when `audio_enabled == false` or
/// no audio render endpoint is available.
pub struct WasapiAudioSink {
    format: AudioFormat,
    mode: WasapiSinkMode,
    ring: Arc<WasapiRingBuffer>,
    silent: SilentAudioSink,
    running: bool,
    live: Option<LiveWasapiStream>,
}

impl WasapiAudioSink {
    /// Opens a shared-mode event-driven WASAPI playback stream when `audio_enabled` is `true`
    /// and a default render endpoint is reachable; otherwise falls back cleanly to
    /// [`WasapiSinkMode::SilentRingFallback`].
    pub fn open(format: AudioFormat, audio_enabled: bool) -> Self {
        let ring = Arc::new(WasapiRingBuffer::new(DEFAULT_WASAPI_RING_SAMPLES));
        if audio_enabled {
            match LiveWasapiStream::connect(format, Arc::clone(&ring)) {
                Ok(live) => {
                    return Self {
                        format,
                        mode: WasapiSinkMode::LiveWasapi,
                        ring,
                        silent: SilentAudioSink::new(format),
                        running: false,
                        live: Some(live),
                    };
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "WasapiAudioSink falling back to SilentAudioSink"
                    );
                }
            }
        }
        Self {
            format,
            mode: WasapiSinkMode::SilentRingFallback,
            ring,
            silent: SilentAudioSink::new(format),
            running: false,
            live: None,
        }
    }

    /// Creates a sink forced into silent/ring fallback mode (zero COM / WASAPI calls).
    pub fn new_silent(format: AudioFormat) -> Self {
        Self::open(format, false)
    }

    /// Returns the active backend mode (`LiveWasapi` or `SilentRingFallback`).
    #[inline]
    pub const fn mode(&self) -> WasapiSinkMode {
        self.mode
    }

    /// Returns the shared lock-free SPSC [`WasapiRingBuffer`].
    #[inline]
    pub const fn ring(&self) -> &Arc<WasapiRingBuffer> {
        &self.ring
    }

    /// Drains interleaved `f32` PCM samples (whole multi-channel frames) from the SPSC ring in
    /// silent fallback mode (returns `0` when a live WASAPI consumer thread owns the ring consumer).
    pub fn drain_ring(&self, out: &mut [f32]) -> usize {
        if self.mode == WasapiSinkMode::LiveWasapi {
            return 0;
        }
        let ch = usize::from(self.format.channels.max(1));
        self.ring.pop_interleaved_frames(out, ch)
    }

    /// Returns total frames accepted by the silent fallback counter.
    #[inline]
    pub const fn silent_frames_accepted(&self) -> u64 {
        self.silent.frames_discarded()
    }
}

impl AudioSink for WasapiAudioSink {
    fn format(&self) -> AudioFormat {
        self.format
    }

    fn start(&mut self) -> Result<(), PalError> {
        self.running = true;
        if let Some(ref live) = self.live {
            live.set_active(true);
        }
        self.silent.start()
    }

    fn stop(&mut self) -> Result<(), PalError> {
        self.running = false;
        if let Some(ref live) = self.live {
            live.set_active(false);
        }
        self.silent.stop()
    }

    fn write_interleaved_f32(&mut self, samples: &[f32]) -> Result<usize, PalError> {
        let ch = usize::from(self.format.channels.max(1));
        let complete_samples = (samples.len() / ch) * ch;
        if complete_samples == 0 {
            return Ok(0);
        }
        let pushed_samples = self
            .ring
            .push_interleaved_frames(&samples[..complete_samples], ch);
        let pushed_frames = pushed_samples / ch;
        if self.mode == WasapiSinkMode::SilentRingFallback {
            let _ = self.silent.write_interleaved_f32(&samples[..complete_samples]);
            return Ok(complete_samples / ch);
        }
        Ok(pushed_frames)
    }

    fn buffered_frames(&self) -> u32 {
        if self.mode == WasapiSinkMode::SilentRingFallback {
            0
        } else {
            self.ring.available_frames(self.format.channels)
        }
    }

    fn is_silent(&self) -> bool {
        self.mode == WasapiSinkMode::SilentRingFallback
    }
}

impl Drop for WasapiAudioSink {
    fn drop(&mut self) {
        let _ = self.stop();
        // Drop live WASAPI stream (joining worker thread) before discarding ring buffer.
        self.live.take();
        self.ring.discard_all();
    }
}

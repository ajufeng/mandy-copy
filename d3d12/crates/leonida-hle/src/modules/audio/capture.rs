//! Debugging aid: `LEONIDA_AUDIO_CAPTURE=<file.wav>` records what the title
//! plays, 48 kHz stereo 16-bit, through process loopback: our own process
//! tree only, never the rest of the host's mix. Stretches where nothing was
//! played are written as silence, so the file keeps real time.
//!
//! The recorder runs in a child copy of this executable: an audio client
//! in the title's process raises that process's timer resolution, which
//! changes how the title's own waits behave.

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY, AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED,
    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_LOOPBACK,
    AUDIOCLIENT_ACTIVATION_PARAMS, AUDIOCLIENT_ACTIVATION_PARAMS_0,
    AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK, AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS,
    ActivateAudioInterfaceAsync, IActivateAudioInterfaceAsyncOperation,
    IActivateAudioInterfaceCompletionHandler, IActivateAudioInterfaceCompletionHandler_Impl,
    IAudioCaptureClient, IAudioClient, PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
    VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, WAVE_FORMAT_PCM, WAVEFORMATEX,
};
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoUninitialize};
use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{
    OpenProcess, PROCESS_SYNCHRONIZE, Sleep, WaitForSingleObject,
};
use windows::core::{HRESULT, IUnknown, Interface, Ref, implement};

const RATE: u32 = 48_000;
const FRAME_BYTES: usize = 4;

/// Activation completes asynchronously; the recording thread polls for it.
#[implement(IActivateAudioInterfaceCompletionHandler)]
struct Activated;

impl IActivateAudioInterfaceCompletionHandler_Impl for Activated_Impl {
    fn ActivateCompleted(
        &self,
        _: Ref<IActivateAudioInterfaceAsyncOperation>,
    ) -> windows::core::Result<()> {
        Ok(())
    }
}

/// Names the process to record, in the recorder's environment.
const TARGET: &str = "LEONIDA_AUDIO_CAPTURE_OF";

/// Starts the recorder if `LEONIDA_AUDIO_CAPTURE` names a file. With this
/// module's debug log, also logs once a second what a `Sleep(1)` takes in
/// this process (the title's millisecond waits get the same).
pub fn start() {
    if tracing::enabled!(tracing::Level::DEBUG) {
        let _ = std::thread::Builder::new()
            .name("leonida timing probe".into())
            .spawn(|| {
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    let at = Instant::now();
                    // SAFETY: plain wait.
                    unsafe { Sleep(1) };
                    let ms = at.elapsed().as_secs_f32() * 1000.0;
                    tracing::debug!(ms, "Sleep(1) took");
                }
            });
    }
    if std::env::var_os("LEONIDA_AUDIO_CAPTURE").is_some()
        && let Err(e) = std::env::current_exe().and_then(|exe| {
            std::process::Command::new(exe)
                .env(TARGET, std::process::id().to_string())
                .spawn()
        })
    {
        tracing::warn!("audio capture not started: {e}");
    }
}

/// In the recorder (a child started by [`start`]): records until the
/// target exits and returns true; false in any other process.
pub fn child() -> bool {
    let (Some(pid), Some(path)) = (
        std::env::var(TARGET).ok().and_then(|p| p.parse().ok()),
        std::env::var_os("LEONIDA_AUDIO_CAPTURE"),
    ) else {
        return false;
    };
    if let Err(e) = record(pid, Path::new(&path)) {
        tracing::warn!("audio capture stopped: {e}");
    }
    true
}

/// Maximum payload bytes representable in a 32-bit RIFF WAVE header,
/// aligned down to whole `FRAME_BYTES`-byte PCM frames (`36 + MAX_RIFF_DATA <= u32::MAX`).
const MAX_RIFF_DATA: u32 = ((u32::MAX - 36) / FRAME_BYTES as u32) * FRAME_BYTES as u32;

fn header(frames: u64) -> [u8; 44] {
    let data = u32::try_from(frames.saturating_mul(FRAME_BYTES as u64))
        .unwrap_or(MAX_RIFF_DATA)
        .min(MAX_RIFF_DATA);
    let mut h = [0u8; 44];
    let fields: [(&[u8], usize); 11] = [
        (b"RIFF", 0),
        (&(36 + data).to_le_bytes(), 4),
        (b"WAVEfmt ", 8),
        (&16u32.to_le_bytes(), 16),
        (&1u16.to_le_bytes(), 20),
        (&2u16.to_le_bytes(), 22),
        (&RATE.to_le_bytes(), 24),
        (&(RATE * FRAME_BYTES as u32).to_le_bytes(), 28),
        (&(FRAME_BYTES as u16).to_le_bytes(), 32),
        (&16u16.to_le_bytes(), 34),
        (b"data", 36),
    ];
    for (bytes, at) in fields {
        h[at..at + bytes.len()].copy_from_slice(bytes);
    }
    h[40..].copy_from_slice(&data.to_le_bytes());
    h
}

/// Frame index corresponding to `qpc` (100 ns ticks), anchored at the first packet's timestamp.
fn packet_frame(first: &mut Option<u64>, qpc: u64) -> u64 {
    let origin = *first.get_or_insert(qpc);
    let delta = qpc.saturating_sub(origin);
    (u128::from(delta).saturating_mul(u128::from(RATE)) / 10_000_000) as u64
}

struct ProcessHandle(HANDLE);

impl Drop for ProcessHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: handle returned by `OpenProcess`; closed once on drop.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0.0) };
            self.0 = HANDLE::default();
        }
    }
}

struct ComGuard;

impl Drop for ComGuard {
    fn drop(&mut self) {
        // SAFETY: balances the preceding `CoInitializeEx` that returned S_OK or S_FALSE.
        unsafe { CoUninitialize() };
    }
}

fn record(pid: u32, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    // SAFETY: COM calls with parameters built here; buffers are used only
    // between `GetBuffer` and `ReleaseBuffer`.
    unsafe {
        CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
        let _com = ComGuard;
        let target = ProcessHandle(OpenProcess(PROCESS_SYNCHRONIZE, false, pid)?);
        let params = AUDIOCLIENT_ACTIVATION_PARAMS {
            ActivationType: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
            Anonymous: AUDIOCLIENT_ACTIVATION_PARAMS_0 {
                ProcessLoopbackParams: AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
                    TargetProcessId: pid,
                    ProcessLoopbackMode: PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
                },
            },
        };
        /// A `PROPVARIANT` holding a blob (`VT_BLOB`).
        #[repr(C)]
        struct Blob {
            vt: u16,
            reserved: [u16; 3],
            size: u32,
            data: *const AUDIOCLIENT_ACTIVATION_PARAMS,
        }
        let blob = Blob {
            vt: 0x41,
            reserved: [0; 3],
            size: size_of_val(&params) as u32,
            data: &params,
        };
        let handler: IActivateAudioInterfaceCompletionHandler = Activated.into();
        let operation = ActivateAudioInterfaceAsync(
            VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
            &IAudioClient::IID,
            Some((&raw const blob).cast()),
            &handler,
        )?;
        let client = loop {
            let (mut hr, mut client) = (HRESULT(0), None::<IUnknown>);
            // Fails (`E_ILLEGAL_METHOD_CALL`) until activation completes.
            if operation.GetActivateResult(&mut hr, &mut client).is_ok() {
                hr.ok()?;
                break client.ok_or("no audio client")?.cast::<IAudioClient>()?;
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        let format = WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_PCM as u16,
            nChannels: 2,
            nSamplesPerSec: RATE,
            nAvgBytesPerSec: RATE * FRAME_BYTES as u32,
            nBlockAlign: FRAME_BYTES as u16,
            wBitsPerSample: 16,
            cbSize: 0,
        };
        client.Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
            10_000_000,
            0,
            &format,
            None,
        )?;
        let capture: IAudioCaptureClient = client.GetService()?;
        let mut file = File::create(path)?;
        file.write_all(&header(0))?;
        client.Start()?;
        tracing::info!(path = %path.display(), "recording the title's audio");

        let (mut written, mut first) = (0u64, None);
        let mut patched = Instant::now();
        loop {
            std::thread::sleep(Duration::from_millis(10));
            let ended = WaitForSingleObject(target.0, 0) == WAIT_OBJECT_0;
            while capture.GetNextPacketSize()? > 0 {
                let (mut data, mut frames, mut flags, mut qpc) = (std::ptr::null_mut(), 0, 0, 0);
                capture.GetBuffer(&mut data, &mut frames, &mut flags, None, Some(&mut qpc))?;
                // Where this packet belongs, from its time stamp (100 ns).
                let at = packet_frame(&mut first, qpc);
                if at > written + u64::from(RATE / 500) {
                    tracing::debug!(
                        ms = (at - written) * 1000 / u64::from(RATE),
                        "audio capture: nothing played"
                    );
                    let silence = vec![0u8; (at - written) as usize * FRAME_BYTES];
                    file.write_all(&silence)?;
                    written = at;
                }
                let bytes = frames as usize * FRAME_BYTES;
                if flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 {
                    file.write_all(&vec![0u8; bytes])?;
                } else {
                    file.write_all(std::slice::from_raw_parts(data, bytes))?;
                }
                if flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY.0 as u32 != 0 && written > 0 {
                    tracing::debug!("audio capture: discontinuity");
                }
                written += u64::from(frames);
                capture.ReleaseBuffer(frames)?;
            }
            if ended || patched.elapsed() >= Duration::from_secs(1) {
                // Valid sizes at any time: runs end by being killed.
                file.seek(SeekFrom::Start(0))?;
                file.write_all(&header(written))?;
                file.seek(SeekFrom::End(0))?;
                patched = Instant::now();
            }
            if ended {
                return Ok(());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_caps_riff_size_without_overflow() {
        let zero = header(0);
        assert_eq!(u32::from_le_bytes(zero[4..8].try_into().unwrap()), 36);
        assert_eq!(u32::from_le_bytes(zero[40..44].try_into().unwrap()), 0);

        let one_sec = header(u64::from(RATE));
        assert_eq!(u32::from_le_bytes(one_sec[4..8].try_into().unwrap()), 36 + RATE * 4);
        assert_eq!(u32::from_le_bytes(one_sec[40..44].try_into().unwrap()), RATE * 4);

        // Last whole-frame boundary (`1_073_741_814 * 4 = 4_294_967_256`) and beyond must stay
        // frame-aligned (`data_size % FRAME_BYTES == 0`) without overflowing `36 + data_size`.
        for frames in [1_073_741_814u64, 1_073_741_815, 1_073_741_823, u64::MAX / 4 + 1, u64::MAX] {
            let h = header(frames);
            let riff_size = u32::from_le_bytes(h[4..8].try_into().unwrap());
            let data_size = u32::from_le_bytes(h[40..44].try_into().unwrap());
            assert_eq!(data_size, MAX_RIFF_DATA);
            assert_eq!(data_size % FRAME_BYTES as u32, 0);
            assert_eq!(riff_size, 36 + MAX_RIFF_DATA);
        }
    }

    #[test]
    fn packet_frame_handles_non_monotonic_and_large_qpc() {
        let mut first = None;
        assert_eq!(packet_frame(&mut first, 10_000_000), 0);
        assert_eq!(packet_frame(&mut first, 20_000_000), u64::from(RATE));
        // Non-monotonic QPC must saturate to 0 rather than underflow-panicking.
        assert_eq!(packet_frame(&mut first, 9_000_000), 0);
        // Very large delta must not overflow intermediate `u64` multiplication.
        assert!(packet_frame(&mut first, u64::MAX) > u64::from(RATE));
    }

    #[test]
    fn process_handle_drop_closes_opened_process_handle() {
        const CHILD_ENV: &str = "AUDIO_CAPTURE_PROCESS_HANDLE_CHILD";
        if std::env::var_os(CHILD_ENV).is_some() {
            // SAFETY: opening the current process with PROCESS_SYNCHRONIZE succeeds without special privileges.
            let raw = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, false, std::process::id()) }.unwrap();
            let guard = ProcessHandle(raw);
            let mut flags = 0u32;
            // SAFETY: valid open handle in this isolated child process.
            let open_before = unsafe { windows_sys::Win32::Foundation::GetHandleInformation(raw.0, &mut flags) };
            assert_ne!(open_before, 0, "handle should be valid before Drop");
            drop(guard);
            // SAFETY: isolated `--exact` child process; check that `raw` was closed by Drop.
            let open_after = unsafe { windows_sys::Win32::Foundation::GetHandleInformation(raw.0, &mut flags) };
            assert_eq!(open_after, 0, "ProcessHandle::drop should close the HANDLE");
            return;
        }
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .env(CHILD_ENV, "1")
            .args([
                "--exact",
                "modules::audio::capture::tests::process_handle_drop_closes_opened_process_handle",
                "--nocapture",
            ])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "child handle check failed (status={:?}, stdout={stdout})",
            out.status
        );
    }
}

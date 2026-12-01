//! Clean-room regression tests for Step 2D real RFC 6716 Opus decoding across `xapu.dll`
//! (`XApuConnect` / `XApuEnqueueCommand` / `XApuDequeueResult`) and `XAudio2` (`WAVE_FORMAT_OPUS`).
//!
//! Encodes a clean synthetic 440 Hz stereo sine wave with `opus_pure::OpusEncoder`, decodes it
//! through both `xapu.dll` (interleaved & planar `XAPU_OPT_DEINTERLEAVED_OUTPUT`) and `XAudio2`,
//! and verifies mathematically that decoded PCM reconstructs the clean sine wave (high waveform
//! correlation, low high-frequency noise ratio, zero NaN/Inf/clipping) rather than raw-byte noise.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::ffi::c_void;
use std::mem::{transmute, transmute_copy};
use std::ptr;

use opus_pure::{Application, OpusEncoder};
use vk_d3d12x::{HResult, S_OK};
use vk_linux_hle::xaudio2::XAudio2Create;
use vk_linux_hle::xaudio2_abi::{WaveFormatEx, XAudio2Buffer};
use vk_linux_hle::xaudio2_codecs::WAVE_FORMAT_OPUS;
use vk_linux_hle::{HleHostState, LinuxHleResolver};

const SAMPLE_RATE: usize = 48_000;
const FRAME_SAMPLES: usize = 480; // 10 ms @ 48 kHz
const CHANNELS: usize = 2;
const SINE_HZ: f32 = 440.0;
const PACKET_COUNT: usize = 12;

const XAPU_PROCESSING_DECODE_OPUS: u32 = 1;
const XAPU_CMD_ACTIVATE: u32 = 1;
const XAPU_CMD_DEACTIVATE: u32 = 2;
const XAPU_CMD_PROCESS: u32 = 3;
const XAPU_CMD_RESET: u32 = 5;
const XAPU_OPT_DEINTERLEAVED_OUTPUT: u32 = 0x4;
const XAPU_E_BAD_PACKET: HResult = 0x8AC8_1008u32 as i32;

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
struct XApuConnectInput {
    processing: u32,
    streams: u32,
    commands_per_stream: u32,
    memory_bytes: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct XApuConnectOutput {
    memory: *mut c_void,
    result_event: usize,
}

#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
struct XApuCommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct XApuActivateCommand {
    id: XApuCommandId,
    channels: u32,
    init_bytes: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_bytes: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct XApuProcessCommand {
    id: XApuCommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_bytes: u32,
    input: *const u8,
    output_bytes: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct XApuResult {
    id: XApuCommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HResult,
    frames: u32,
    output_bytes: u32,
    output: *mut u8,
    pitch: f32,
    input_bytes: u32,
    input: *const u8,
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

/// Encodes `PACKET_COUNT` consecutive 10 ms stereo Opus packets of a clean 440 Hz sine wave.
fn encode_stereo_sine_opus() -> (Vec<Vec<u8>>, Vec<f32>, usize) {
    let mut enc = OpusEncoder::new(SAMPLE_RATE as i32, CHANNELS, Application::Audio)
        .expect("create OpusEncoder");
    let lookahead = enc.lookahead();
    let mut packets = Vec::with_capacity(PACKET_COUNT);
    let mut ref_left = Vec::with_capacity(PACKET_COUNT * FRAME_SAMPLES);
    let mut buf = vec![0u8; 4000];

    for pkt_idx in 0..PACKET_COUNT {
        let mut pcm = Vec::with_capacity(FRAME_SAMPLES * CHANNELS);
        for i in 0..FRAME_SAMPLES {
            let t = (pkt_idx * FRAME_SAMPLES + i) as f32 / SAMPLE_RATE as f32;
            let sample = 0.5 * (2.0 * std::f32::consts::PI * SINE_HZ * t).sin();
            ref_left.push(sample);
            pcm.push(sample);
            pcm.push(sample);
        }
        let n = enc
            .encode(&pcm, FRAME_SAMPLES, &mut buf)
            .expect("encode Opus packet");
        packets.push(buf[..n].to_vec());
    }
    (packets, ref_left, lookahead)
}

/// Computes normalized first-difference energy ratio `RMS(diff) / RMS(signal)` (`hf_ratio`).
/// For a clean 440 Hz tone at 48 kHz, `2 * sin(pi * 440 / 48000) ≈ 0.0576`; for white noise it
/// is `sqrt(2) ≈ 1.414`.
fn hf_ratio(samples: &[f32]) -> f32 {
    let mut sig_sq = 0.0f64;
    let mut diff_sq = 0.0f64;
    for (i, &s) in samples.iter().enumerate() {
        sig_sq += f64::from(s) * f64::from(s);
        if i > 0 {
            let d = f64::from(s - samples[i - 1]);
            diff_sq += d * d;
        }
    }
    let rms_sig = (sig_sq / samples.len().max(1) as f64).sqrt();
    let rms_diff = (diff_sq / samples.len().saturating_sub(1).max(1) as f64).sqrt();
    if rms_sig < 1e-9 {
        return 0.0;
    }
    (rms_diff / rms_sig) as f32
}

/// Computes normalized cross-correlation between `decoded[lookahead..]` and `reference`.
fn cosine_similarity(decoded: &[f32], reference: &[f32], lookahead: usize) -> f32 {
    let len = decoded.len().saturating_sub(lookahead).min(reference.len());
    assert!(len >= FRAME_SAMPLES * 4, "decoded signal too short");
    let skip = FRAME_SAMPLES * 2;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for i in skip..len {
        let a = f64::from(decoded[i + lookahead]);
        let b = f64::from(reference[i]);
        dot += a * b;
        norm_a += a * a;
        norm_b += b * b;
    }
    (dot / (norm_a.sqrt() * norm_b.sqrt()).max(1e-12)) as f32
}

/// Reads slot `index` from a COM object's vtable pointer.
///
/// # Safety
/// `obj` must point to a valid COM object whose vtable has at least `index + 1` entries.
unsafe fn vtable_slot<F: Copy>(obj: *mut c_void, index: usize) -> F {
    // SAFETY: Caller guarantees valid COM vtable header and in-bounds slot index.
    let vtbl = unsafe { *(obj as *const *const *const ()) };
    // SAFETY: Caller guarantees `index` is within the vtable.
    let slot = unsafe { *vtbl.add(index) };
    // SAFETY: Caller guarantees `F` matches vtable slot signature.
    unsafe { transmute_copy(&slot) }
}

#[test]
fn xapu_decodes_real_opus_sine_cleanly_interleaved_and_planar() {
    let host = HleHostState::new();
    let _guard = host.activate();
    let resolver = LinuxHleResolver::new();
    let (packets, ref_left, lookahead) = encode_stereo_sine_opus();

    type FnConnect = unsafe extern "win64" fn(
        *const XApuConnectInput,
        *mut XApuConnectOutput,
        *mut *mut c_void,
    ) -> HResult;
    type FnDisconnect = unsafe extern "win64" fn(*mut c_void, u32) -> HResult;
    type FnEnqueue = unsafe extern "win64" fn(*mut c_void, *const c_void, *mut u32) -> HResult;
    type FnDequeue = unsafe extern "win64" fn(*mut c_void, *mut XApuResult) -> HResult;

    // SAFETY: Resolving exact `extern "win64"` export pointers from `xapu.dll` HLE table.
    let (connect, disconnect, enqueue, dequeue): (FnConnect, FnDisconnect, FnEnqueue, FnDequeue) = unsafe {
        (
            transmute::<usize, FnConnect>(
                resolver
                    .resolve_export_by_name("xapu.dll", "XApuConnect")
                    .unwrap(),
            ),
            transmute::<usize, FnDisconnect>(
                resolver
                    .resolve_export_by_name("xapu.dll", "XApuDisconnect")
                    .unwrap(),
            ),
            transmute::<usize, FnEnqueue>(
                resolver
                    .resolve_export_by_name("xapu.dll", "XApuEnqueueCommand")
                    .unwrap(),
            ),
            transmute::<usize, FnDequeue>(
                resolver
                    .resolve_export_by_name("xapu.dll", "XApuDequeueResult")
                    .unwrap(),
            ),
        )
    };

    let decode_stream = |options: u32| -> (Vec<f32>, Vec<f32>) {
        let mut conn: *mut c_void = ptr::null_mut();
        let input = XApuConnectInput {
            processing: XAPU_PROCESSING_DECODE_OPUS,
            streams: 2,
            commands_per_stream: 4,
            memory_bytes: 64 * 1024,
            frames_per_output: 0,
            options,
        };
        let mut output = XApuConnectOutput {
            memory: ptr::null_mut(),
            result_event: 0,
        };
        // SAFETY: Valid stack input/output structs for `XApuConnect`.
        assert_eq!(unsafe { connect(&input, &mut output, &mut conn) }, S_OK);
        assert!(!conn.is_null());

        let activate = XApuActivateCommand {
            id: XApuCommandId {
                kind: XAPU_CMD_ACTIVATE,
                stream: 0,
                sequence: 1,
                options: 0,
                context: 0xAA,
            },
            channels: CHANNELS as u32,
            init_bytes: 0,
            init: ptr::null(),
            start_pitch: 1.0,
            processing_bytes: 0,
            processing: ptr::null_mut(),
        };
        let mut res = XApuResult::default();
        // SAFETY: Valid `XApuActivateCommand` and `XApuResult` pointers.
        unsafe {
            assert_eq!(
                enqueue(conn, (&activate as *const XApuActivateCommand).cast(), ptr::null_mut()),
                S_OK
            );
            assert_eq!(dequeue(conn, &mut res), S_OK);
        }
        assert_eq!({ res.error }, S_OK);

        let mut left = Vec::with_capacity(PACKET_COUNT * FRAME_SAMPLES);
        let mut right = Vec::with_capacity(PACKET_COUNT * FRAME_SAMPLES);
        let mut pcm_buf = vec![0.0f32; FRAME_SAMPLES * CHANNELS];

        for (i, pkt) in packets.iter().enumerate() {
            let proc_cmd = XApuProcessCommand {
                id: XApuCommandId {
                    kind: XAPU_CMD_PROCESS,
                    stream: 0,
                    sequence: 2 + i as u32,
                    options: 0,
                    context: 0x100 + i as u64,
                },
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: FRAME_SAMPLES as u32,
                input_bytes: pkt.len() as u32,
                input: pkt.as_ptr(),
                output_bytes: (pcm_buf.len() * 4) as u32,
                output: pcm_buf.as_mut_ptr().cast::<u8>(),
            };
            // SAFETY: Packet bytes and output float buffer stay live across synchronous decode.
            unsafe {
                assert_eq!(
                    enqueue(conn, (&proc_cmd as *const XApuProcessCommand).cast(), ptr::null_mut()),
                    S_OK
                );
                assert_eq!(dequeue(conn, &mut res), S_OK);
            }
            assert_eq!({ res.error }, S_OK);
            assert_eq!({ res.frames }, FRAME_SAMPLES as u32);
            assert_eq!({ res.output_bytes }, (FRAME_SAMPLES * CHANNELS * 4) as u32);

            if (options & XAPU_OPT_DEINTERLEAVED_OUTPUT) != 0 {
                left.extend_from_slice(&pcm_buf[..FRAME_SAMPLES]);
                right.extend_from_slice(&pcm_buf[FRAME_SAMPLES..FRAME_SAMPLES * 2]);
            } else {
                for f in 0..FRAME_SAMPLES {
                    left.push(pcm_buf[f * 2]);
                    right.push(pcm_buf[f * 2 + 1]);
                }
            }
        }

        // Verify `RESET` + `first_frame`/`frame_count` sub-window slicing.
        let reset_id = XApuCommandId {
            kind: XAPU_CMD_RESET,
            stream: 0,
            sequence: 100,
            options: 0,
            context: 0xBB,
        };
        // SAFETY: Valid `XApuCommandId` pointer.
        unsafe {
            assert_eq!(
                enqueue(conn, (&reset_id as *const XApuCommandId).cast(), ptr::null_mut()),
                S_OK
            );
            assert_eq!(dequeue(conn, &mut res), S_OK);
        }
        assert_eq!({ res.error }, S_OK);

        let mut slice_buf = vec![0.0f32; 120 * CHANNELS];
        let slice_cmd = XApuProcessCommand {
            id: XApuCommandId {
                kind: XAPU_CMD_PROCESS,
                stream: 0,
                sequence: 101,
                options: 0,
                context: 0xBC,
            },
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 100,
            frame_count: 120,
            input_bytes: packets[0].len() as u32,
            input: packets[0].as_ptr(),
            output_bytes: (slice_buf.len() * 4) as u32,
            output: slice_buf.as_mut_ptr().cast::<u8>(),
        };
        // SAFETY: Valid `XApuProcessCommand` pointer.
        unsafe {
            assert_eq!(
                enqueue(conn, (&slice_cmd as *const XApuProcessCommand).cast(), ptr::null_mut()),
                S_OK
            );
            assert_eq!(dequeue(conn, &mut res), S_OK);
        }
        assert_eq!({ res.error }, S_OK);
        assert_eq!({ res.frames }, 120);

        // Verify malformed RFC 6716 packet (code 3 with frame count = 0) returns
        // `XAPU_E_BAD_PACKET`, never white noise.
        let malformed = [0x03u8, 0x00u8];
        let bad_cmd = XApuProcessCommand {
            id: XApuCommandId {
                kind: XAPU_CMD_PROCESS,
                stream: 0,
                sequence: 102,
                options: 0,
                context: 0xBD,
            },
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: FRAME_SAMPLES as u32,
            input_bytes: malformed.len() as u32,
            input: malformed.as_ptr(),
            output_bytes: (pcm_buf.len() * 4) as u32,
            output: pcm_buf.as_mut_ptr().cast::<u8>(),
        };
        // SAFETY: Valid `XApuProcessCommand` pointer with intentional malformed Opus bytes.
        unsafe {
            assert_eq!(
                enqueue(conn, (&bad_cmd as *const XApuProcessCommand).cast(), ptr::null_mut()),
                S_OK
            );
            assert_eq!(dequeue(conn, &mut res), S_OK);
        }
        assert_eq!({ res.error }, XAPU_E_BAD_PACKET);
        assert_eq!({ res.frames }, 0);

        let deact = XApuCommandId {
            kind: XAPU_CMD_DEACTIVATE,
            stream: 0,
            sequence: 103,
            options: 0,
            context: 0xBE,
        };
        // SAFETY: Valid deactivate command and connection teardown.
        unsafe {
            assert_eq!(
                enqueue(conn, (&deact as *const XApuCommandId).cast(), ptr::null_mut()),
                S_OK
            );
            assert_eq!(dequeue(conn, &mut res), S_OK);
            assert_eq!(disconnect(conn, 0), S_OK);
        }
        (left, right)
    };

    let (int_l, int_r) = decode_stream(0);
    let (pln_l, pln_r) = decode_stream(XAPU_OPT_DEINTERLEAVED_OUTPUT);

    // Interleaved and deinterleaved modes must produce bit-identical PCM.
    assert_eq!(int_l, pln_l, "planar L must match interleaved L bit-for-bit");
    assert_eq!(int_r, pln_r, "planar R must match interleaved R bit-for-bit");

    // Verify finite, non-clipping, clean 440 Hz sine reconstruction (no white noise!).
    for &s in int_l.iter().chain(int_r.iter()) {
        assert!(s.is_finite(), "decoded Opus sample must be finite");
        assert!(s.abs() <= 1.0, "decoded Opus sample must not clip: {s}");
    }
    let corr_l = cosine_similarity(&int_l, &ref_left, lookahead);
    let corr_r = cosine_similarity(&int_r, &ref_left, lookahead);
    let hf_l = hf_ratio(&int_l[FRAME_SAMPLES * 2..]);
    assert!(
        corr_l > 0.95 && corr_r > 0.95,
        "decoded Opus 440 Hz sine must correlate > 0.95 with source (got L={corr_l:.4}, R={corr_r:.4})"
    );
    assert!(
        hf_l < 0.20,
        "decoded Opus 440 Hz sine must have clean low hf_ratio (< 0.20, got {hf_l:.4})"
    );
}

#[test]
fn xaudio2_opus_source_voice_decodes_clean_sine_without_noise() {
    let host = HleHostState::new();
    let _guard = host.activate();
    let (packets, ref_left, lookahead) = encode_stereo_sine_opus();

    // SAFETY: Clean-room `IXAudio2` COM lifecycle verifying stateful multi-packet
    // `WAVE_FORMAT_OPUS` voice decoding, `FlushSourceBuffers`, and `Discontinuity`.
    unsafe {
        let mut xa2: *mut c_void = ptr::null_mut();
        assert_eq!(XAudio2Create(&mut xa2, 0, 1), S_OK);
        assert!(!xa2.is_null());

        let release: unsafe extern "win64" fn(*mut c_void) -> u32 = vtable_slot(xa2, 2);
        let create_master: unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut c_void,
            u32,
            u32,
            u32,
            *const u16,
            *const c_void,
            u32,
        ) -> HResult = vtable_slot(xa2, 7);
        let create_source: unsafe extern "win64" fn(
            *mut c_void,
            *mut *mut c_void,
            *const WaveFormatEx,
            u32,
            f32,
            *mut c_void,
            *const c_void,
            *const c_void,
        ) -> HResult = vtable_slot(xa2, 5);

        let mut master: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_master(
                xa2,
                &mut master,
                CHANNELS as u32,
                SAMPLE_RATE as u32,
                0,
                ptr::null(),
                ptr::null(),
                0,
            ),
            S_OK
        );

        let wfx = WaveFormatEx {
            w_format_tag: WAVE_FORMAT_OPUS,
            n_channels: CHANNELS as u16,
            n_samples_per_sec: SAMPLE_RATE as u32,
            n_avg_bytes_per_sec: 16_000,
            n_block_align: 1,
            w_bits_per_sample: 0,
            cb_size: 0,
        };
        let mut src: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_source(
                xa2,
                &mut src,
                &wfx,
                0,
                2.0,
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
            ),
            S_OK
        );
        let src_start: unsafe extern "win64" fn(*mut c_void, u32, u32) -> HResult =
            vtable_slot(src, 19);
        let src_submit: unsafe extern "win64" fn(
            *mut c_void,
            *const XAudio2Buffer,
            *const c_void,
        ) -> HResult = vtable_slot(src, 21);
        let src_flush: unsafe extern "win64" fn(*mut c_void) -> HResult = vtable_slot(src, 22);
        let src_discontinuity: unsafe extern "win64" fn(*mut c_void) -> HResult =
            vtable_slot(src, 23);
        let src_destroy: unsafe extern "win64" fn(*mut c_void) = vtable_slot(src, 18);
        let master_destroy: unsafe extern "win64" fn(*mut c_void) = vtable_slot(master, 18);

        // Stream all 12 consecutive 10 ms stereo Opus packets through the voice so persistent
        // MDCT overlap-add and SILK predictor state are preserved end-to-end.
        for pkt in &packets {
            let xbuf = XAudio2Buffer {
                flags: 0,
                audio_bytes: pkt.len() as u32,
                p_audio_data: pkt.as_ptr(),
                play_begin: 0,
                play_length: 0,
                loop_begin: 0,
                loop_length: 0,
                loop_count: 0,
                p_context: ptr::null_mut(),
            };
            assert_eq!(src_submit(src, &xbuf, ptr::null()), S_OK);
        }
        assert_eq!(src_start(src, 0, 0), S_OK);

        let mut left = Vec::with_capacity(PACKET_COUNT * FRAME_SAMPLES);
        let mut right = Vec::with_capacity(PACKET_COUNT * FRAME_SAMPLES);
        let mut drained = vec![0.0f32; FRAME_SAMPLES * CHANNELS];
        for _ in 0..PACKET_COUNT {
            let mixed = host.mix_xaudio2_frames(FRAME_SAMPLES);
            assert_eq!(mixed, FRAME_SAMPLES);
            let popped = host.audio_sink().lock().drain_ring(&mut drained);
            assert_eq!(popped, FRAME_SAMPLES * CHANNELS);
            for lr in drained.as_chunks::<2>().0 {
                assert!(lr[0].is_finite() && lr[1].is_finite());
                assert!(lr[0].abs() <= 1.0 && lr[1].abs() <= 1.0);
                left.push(lr[0]);
                right.push(lr[1]);
            }
        }

        let corr_l = cosine_similarity(&left, &ref_left, lookahead);
        let corr_r = cosine_similarity(&right, &ref_left, lookahead);
        let hf = hf_ratio(&left[FRAME_SAMPLES * 2..]);
        assert!(
            corr_l > 0.95 && corr_r > 0.95,
            "streamed XAudio2 Opus 440 Hz sine must correlate > 0.95 (got L={corr_l:.4}, R={corr_r:.4})"
        );
        assert!(
            hf < 0.20,
            "streamed XAudio2 Opus voice must have clean low hf_ratio (< 0.20, got {hf:.4})"
        );

        // Verify `Discontinuity` and `FlushSourceBuffers` reset the persistent decoder cleanly.
        assert_eq!(src_discontinuity(src), S_OK);
        assert_eq!(src_flush(src), S_OK);

        src_destroy(src);
        master_destroy(master);
        release(xa2);
    }
}

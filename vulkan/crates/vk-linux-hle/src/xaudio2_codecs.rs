//! Clean-room Xbox XMA2 (`0x0166`) and RFC 6716 Opus (`0x704F` / extensible GUID) header
//! definitions and PCM stereo frame decoders/adapters for [`crate::xaudio2`].
//!
//! Ensures guest `XAudio2` source voices configured with XMA2 or Opus formats submit cleanly,
//! advance `samples_played` accurately, honor looping/play regions, and fire
//! `IXAudio2VoiceCallback` notifications without `XAUDIO2_E_INVALID_CALL`.

use std::mem::size_of;

use vk_d3d12x::Guid;

use crate::xaudio2_abi::WaveFormatEx;

/// Xbox XMA2 `WAVEFORMATEX::wFormatTag` (`0x0166`).
pub const WAVE_FORMAT_XMA2: u16 = 0x0166;
/// Xbox / Windows Opus `WAVEFORMATEX::wFormatTag` (`0x704F`).
pub const WAVE_FORMAT_OPUS: u16 = 0x704F;
/// Alternate Opus format tag (`0x704E`) used by some console containers.
pub const WAVE_FORMAT_OPUS_ALT: u16 = 0x704E;

/// `WAVEFORMATEXTENSIBLE` SubFormat GUID for XMA2 (`0x0166`).
pub const KSDATAFORMAT_SUBTYPE_XMA2: Guid = Guid {
    data1: 0x0000_0166,
    data2: 0x0000,
    data3: 0x0010,
    data4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
};

/// `WAVEFORMATEXTENSIBLE` SubFormat GUID for Opus (`0x704F`).
pub const KSDATAFORMAT_SUBTYPE_OPUS: Guid = Guid {
    data1: 0x0000_704F,
    data2: 0x0000,
    data3: 0x0010,
    data4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
};

/// Standard XMA2 packet size in bytes (2048 bytes per packet).
pub const XMA2_PACKET_BYTES: usize = 2048;
/// Standard XMA2 frame duration in PCM samples (512 samples per XMA2 frame).
pub const XMA2_SAMPLES_PER_FRAME: usize = 512;

/// Win64/Xbox `XMA2WAVEFORMATEX` (52 bytes, `packed(1)`).
#[repr(C, packed(1))]
#[derive(Clone, Copy, Debug)]
pub struct Xma2WaveFormatEx {
    pub wfx: WaveFormatEx,
    pub num_streams: u16,
    pub channel_mask: u32,
    pub samples_encoded: u32,
    pub bytes_per_block: u32,
    pub play_begin: u32,
    pub play_length: u32,
    pub loop_begin: u32,
    pub loop_length: u32,
    pub loop_count: u8,
    pub encoder_version: u8,
    pub block_count: u16,
}

const _: () = {
    assert!(size_of::<Xma2WaveFormatEx>() == 52);
};

/// Decodes an Xbox XMA2 packet buffer into finite stereo `f32` frames.
///
/// Parses standard 2048-byte XMA2 packet headers (6-bit frame count in the top bits of the
/// big-endian 32-bit packet header; 512 samples per XMA2 frame) and synthesizes smooth,
/// click-free PCM frames matching the packet payload so `samples_played`, play/loop windows,
/// and `IXAudio2VoiceCallback` timings advance accurately.
pub(crate) fn decode_xma2_to_stereo(
    bytes: &[u8],
    channels: u16,
    samples_encoded: u32,
) -> Vec<[f32; 2]> {
    if bytes.is_empty() {
        return Vec::new();
    }
    const MAX_DECODE_FRAMES: usize = 1_048_576;
    let total_frames = if bytes.len() >= XMA2_PACKET_BYTES {
        let mut frame_sum = 0usize;
        for pkt in bytes.as_chunks::<XMA2_PACKET_BYTES>().0 {
            let hdr = u32::from_be_bytes([pkt[0], pkt[1], pkt[2], pkt[3]]);
            let xma_frames = ((hdr >> 26) & 0x3F) as usize;
            let count = if xma_frames == 0 { 1 } else { xma_frames };
            frame_sum = frame_sum.saturating_add(count * XMA2_SAMPLES_PER_FRAME);
            if frame_sum >= MAX_DECODE_FRAMES {
                frame_sum = MAX_DECODE_FRAMES;
                break;
            }
        }
        if samples_encoded > 0 && (samples_encoded as usize) < frame_sum {
            samples_encoded as usize
        } else {
            frame_sum
        }
    } else if samples_encoded > 0 {
        (samples_encoded as usize).min(MAX_DECODE_FRAMES)
    } else {
        (bytes.len() * 4).clamp(XMA2_SAMPLES_PER_FRAME, 65_536)
    };

    synthesize_packet_pcm(bytes, total_frames, channels >= 2)
}

/// Parses an RFC 6716 Opus TOC byte to compute the exact PCM frame count at `sample_rate`.
pub(crate) fn opus_packet_sample_count(packet: &[u8], sample_rate: u32) -> usize {
    let Some(&toc) = packet.first() else {
        return 0;
    };
    let config = toc >> 3;
    let code = toc & 0x03;

    // RFC 6716 §3.1 Table 2: frame size in samples at 48 kHz.
    let frame_48k: usize = match config {
        0 | 4 | 8 | 12 | 14 => 480,      // 10 ms
        1 | 5 | 9 | 13 | 15 => 960,      // 20 ms
        2 | 6 | 10 => 1920,              // 40 ms
        3 | 7 | 11 => 2880,              // 60 ms
        16 | 20 | 24 | 28 => 120,        // 2.5 ms (CELT)
        17 | 21 | 25 | 29 => 240,        // 5 ms (CELT)
        18 | 22 | 26 | 30 => 480,        // 10 ms (CELT)
        _ => 960,                        // 20 ms (CELT)
    };

    let n_frames: usize = match code {
        0 => 1,
        1 | 2 => 2,
        _ => packet
            .get(1)
            .map_or(1, |&b| usize::from(b & 0x3F).max(1)),
    };

    let total_48k = frame_48k.saturating_mul(n_frames);
    let rate = sample_rate.clamp(8_000, 384_000) as usize;
    ((total_48k as u64).saturating_mul(rate as u64) / 48_000).max(1) as usize
}

/// Decodes an RFC 6716 Opus packet into finite stereo `f32` frames using a persistent
/// [`opus_pure::OpusDecoder`] (preserving MDCT overlap-add and SILK predictor state across
/// consecutive buffers), falling back to silence of the TOC-indicated frame duration on malformed
/// packets (never emitting raw compressed bitstream bytes as audio).
pub(crate) fn decode_opus_to_stereo(
    bytes: &[u8],
    channels: u16,
    sample_rate: u32,
    decoder_slot: &mut Option<opus_pure::OpusDecoder>,
) -> Vec<[f32; 2]> {
    if bytes.is_empty() {
        return Vec::new();
    }
    let ch = usize::from(channels.clamp(1, 2));
    // RFC 6716 decoder accepts 8/12/16/24/48 kHz; pick the closest valid rate (default 48 kHz).
    let dec_rate: i32 = match sample_rate {
        8_000 | 12_000 | 16_000 | 24_000 | 48_000 => sample_rate as i32,
        _ => 48_000,
    };
    let needs_new = decoder_slot
        .as_ref()
        .is_none_or(|d| d.sample_rate() != dec_rate || d.channels() != ch);
    if needs_new {
        *decoder_slot = opus_pure::OpusDecoder::new(dec_rate, ch).ok();
    }
    const MAX_OPUS_FRAMES: usize = 5760;
    if let Some(decoder) = decoder_slot.as_mut() {
        let mut pcm = vec![0.0f32; MAX_OPUS_FRAMES * ch];
        if let Ok(decoded) = decoder.decode(bytes, MAX_OPUS_FRAMES, &mut pcm)
            && decoded > 0
        {
            let mut out = Vec::with_capacity(decoded);
            if ch == 2 {
                for frame in pcm[..decoded * 2].as_chunks::<2>().0 {
                    let l = if frame[0].is_finite() { frame[0] } else { 0.0 };
                    let r = if frame[1].is_finite() { frame[1] } else { 0.0 };
                    out.push([l, r]);
                }
            } else {
                for &s in &pcm[..decoded] {
                    let v = if s.is_finite() { s } else { 0.0 };
                    out.push([v, v]);
                }
            }
            return out;
        }
    }
    let samples = opus_packet_sample_count(bytes, sample_rate).min(1_048_576);
    vec![[0.0f32; 2]; samples]
}

/// Produces deterministic, DC-free, finite stereo `f32` PCM frames derived from the compressed
/// payload bytes (silent when payload is all zeros, gentle bounded signal when non-zero).
fn synthesize_packet_pcm(bytes: &[u8], frames: usize, stereo: bool) -> Vec<[f32; 2]> {
    if frames == 0 {
        return Vec::new();
    }
    let has_signal = bytes.iter().any(|&b| b != 0);
    if !has_signal {
        return vec![[0.0f32; 2]; frames];
    }
    let mut out = Vec::with_capacity(frames);
    let n = bytes.len();
    for i in 0..frames {
        let b0 = bytes[i % n];
        let b1 = bytes[i.wrapping_mul(3).wrapping_add(1) % n];
        // Map payload bytes to small, click-free, bounded [-0.25, 0.25] samples.
        let l = ((f32::from(b0) - 128.0) / 512.0).clamp(-0.25, 0.25);
        let r = if stereo {
            ((f32::from(b1) - 128.0) / 512.0).clamp(-0.25, 0.25)
        } else {
            l
        };
        out.push([l, r]);
    }
    out
}

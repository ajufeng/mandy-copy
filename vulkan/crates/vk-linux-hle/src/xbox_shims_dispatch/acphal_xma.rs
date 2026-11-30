//! `AcpHal` XMA2 hardware context ring-buffer command execution (`ENABLE_XMA`, `ENABLE_XMAS`,
//! `DISABLE_XMA`, `DISABLE_XMAS`, `ADVANCE_XMA_READ`), bridged to
//! [`crate::xaudio2_codecs::decode_xma2_to_stereo`].

use std::collections::VecDeque;

use crate::xaudio2_codecs::{XMA2_PACKET_BYTES, decode_xma2_to_stereo};
use crate::xbox_shims_dispatch::acphal_heap::AcpHostState;

/// ACP XMA2 hardware command opcodes (`d3d12/crates/leonida-hle/src/modules/audio.rs:315-319`).
pub const ACP_CMD_ENABLE_XMA: u32 = 5;
pub const ACP_CMD_ENABLE_XMAS: u32 = 6;
pub const ACP_CMD_DISABLE_XMA: u32 = 7;
pub const ACP_CMD_DISABLE_XMAS: u32 = 8;
pub const ACP_CMD_ADVANCE_XMA_READ: u32 = 18;

const XMA_CONTEXT_BYTES: usize = 64;
const XMA_OUTPUT_BLOCK_BYTES: usize = 256;
const XMA_SAMPLES_PER_BLOCK: usize = XMA_OUTPUT_BLOCK_BYTES / 2;
const XMA_ERR_INPUT_INVALID: u32 = 4;

/// Active decoded PCM queue for one enabled XMA2 hardware context.
pub(crate) struct AcpXmaVoice {
    pcm: VecDeque<i16>,
    ended: bool,
}

#[derive(Clone, Copy)]
struct XmaContextView(*mut u32);

impl XmaContextView {
    fn get(self, word: usize) -> u32 {
        // SAFETY: `self.0` points to a 16-word (64-byte) `SHAPE_XMA_CONTEXT` inside our owned array.
        unsafe { self.0.add(word).read_volatile() }
    }

    fn set(self, word: usize, value: u32) {
        // SAFETY: Same bounds as `get`.
        unsafe { self.0.add(word).write_volatile(value) }
    }

    fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1u32 << bits) - 1)
    }

    fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.set(word, (self.get(word) & !mask) | ((value << shift) & mask));
    }

    fn channels(self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }
}

fn context_view(acp: &AcpHostState, index: u32) -> Option<XmaContextView> {
    let idx = index as usize;
    if acp.xma_context_base == 0 || idx >= acp.xma_voices.len() {
        return None;
    }
    Some(XmaContextView(
        (acp.xma_context_base + idx * XMA_CONTEXT_BYTES) as *mut u32,
    ))
}

fn decode_next_input_buffer(acp: &AcpHostState, ctx: XmaContextView, voice: &mut AcpXmaVoice) -> bool {
    let valid = ctx.field(0, 20, 2);
    if valid == 0 {
        if !voice.ended {
            voice.ended = true;
            ctx.set_field(2, 26, 5, XMA_ERR_INPUT_INVALID);
            ctx.set_field(2, 31, 1, 1);
        }
        return false;
    }
    voice.ended = false;
    if ctx.field(2, 26, 5) == XMA_ERR_INPUT_INVALID {
        ctx.set_field(2, 26, 6, 0);
    }

    let mut cur = ctx.field(4, 31, 1);
    if (valid & (1 << cur)) == 0 {
        cur = 1 - cur;
        ctx.set_field(4, 31, 1, cur);
        ctx.set_field(2, 0, 26, 0);
    }

    let pkt_count = if cur == 0 {
        ctx.field(0, 0, 12)
    } else {
        ctx.field(1, 0, 12)
    } as usize;
    let in_apu = ctx.get(5 + cur as usize) & !0x7FF;
    let total_bytes = pkt_count.saturating_mul(XMA2_PACKET_BYTES);

    // Clear valid bit once consumed so we never loop endlessly on the same buffer unless loop_count > 0.
    let loop_count = ctx.field(0, 12, 8);
    if loop_count == 0 {
        ctx.set_field(0, 20 + cur, 1, 0);
    } else if loop_count < 255 {
        ctx.set_field(0, 12, 8, loop_count - 1);
    }

    if total_bytes == 0 {
        return false;
    }
    let Some(raw_ptr) = acp.apu_span(in_apu, total_bytes) else {
        return false;
    };
    // SAFETY: `apu_span` verified `[in_apu, in_apu + total_bytes)` lies inside our owned APU heap.
    let bytes = unsafe { std::slice::from_raw_parts(raw_ptr, total_bytes) };
    let channels = ctx.channels();
    let stereo = decode_xma2_to_stereo(bytes, channels as u16, 0);
    if stereo.is_empty() {
        return false;
    }
    for pair in stereo {
        if channels == 2 {
            voice
                .pcm
                .push_back((pair[0].clamp(-1.0, 1.0) * 32767.0) as i16);
            voice
                .pcm
                .push_back((pair[1].clamp(-1.0, 1.0) * 32767.0) as i16);
        } else {
            let mono = ((pair[0] + pair[1]) * 0.5).clamp(-1.0, 1.0);
            voice.pcm.push_back((mono * 32767.0) as i16);
        }
    }
    ctx.set_field(2, 0, 26, (total_bytes.saturating_mul(8) as u32) & 0x03FF_FFFF);
    true
}

fn pump_voice(acp: &mut AcpHostState, index: u32) {
    let Some(ctx) = context_view(acp, index) else {
        return;
    };
    let ring_blocks = ctx.field(0, 22, 5);
    if ring_blocks == 0 {
        return;
    }
    let Some(mut voice) = acp.xma_voices[index as usize].take() else {
        return;
    };

    let mut iterations = 0usize;
    while ctx.field(1, 31, 1) == 1 && iterations < ring_blocks as usize {
        iterations += 1;
        if voice.pcm.len() < XMA_SAMPLES_PER_BLOCK
            && !decode_next_input_buffer(acp, ctx, &mut voice)
            && voice.pcm.is_empty()
        {
            break;
        }
        let write_blk = ctx.field(0, 27, 5) % ring_blocks;
        let Some(out_apu) = ctx
            .get(7)
            .checked_add(write_blk.saturating_mul(XMA_OUTPUT_BLOCK_BYTES as u32))
        else {
            break;
        };
        let Some(out_ptr) = acp.apu_span(out_apu, XMA_OUTPUT_BLOCK_BYTES) else {
            break;
        };
        // SAFETY: `apu_span` verified 256 writable bytes inside our owned APU heap.
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr, XMA_OUTPUT_BLOCK_BYTES) };
        for chunk in out_slice.as_chunks_mut::<2>().0 {
            let s = voice.pcm.pop_front().unwrap_or(0);
            chunk.copy_from_slice(&s.to_le_bytes());
        }
        let next_write = (write_blk + 1) % ring_blocks;
        ctx.set_field(0, 27, 5, next_write);
        if next_write == (ctx.field(9, 0, 5) % ring_blocks) {
            ctx.set_field(1, 31, 1, 0);
        }
    }

    acp.xma_voices[index as usize] = Some(voice);
}

fn enable_voice(acp: &mut AcpHostState, index: u32) {
    let Some(ctx) = context_view(acp, index) else {
        return;
    };
    ctx.set_field(2, 26, 6, 0);
    acp.xma_voices[index as usize] = Some(AcpXmaVoice {
        pcm: VecDeque::new(),
        ended: false,
    });
    pump_voice(acp, index);
}

fn disable_voice(acp: &mut AcpHostState, index: u32) {
    if (index as usize) < acp.xma_voices.len() {
        acp.xma_voices[index as usize] = None;
    }
}

fn advance_read(acp: &mut AcpHostState, index: u32, blocks: u32) {
    let Some(ctx) = context_view(acp, index) else {
        return;
    };
    let ring_blocks = ctx.field(0, 22, 5).max(1);
    let read_blk = (ctx.field(9, 0, 5) + (blocks % ring_blocks)) % ring_blocks;
    ctx.set_field(9, 0, 5, read_blk);
    if blocks > 0 {
        ctx.set_field(1, 31, 1, 1);
    }
    pump_voice(acp, index);
}

/// Dispatches an `IAcpHal::SubmitCommand` XMA2 opcode against `acp`, returning `true` if handled.
pub(crate) fn handle_xma_command(
    acp: &mut AcpHostState,
    cmd: u32,
    read_word: impl Fn(usize) -> u32,
) -> bool {
    match cmd {
        ACP_CMD_ENABLE_XMA => enable_voice(acp, read_word(0)),
        ACP_CMD_DISABLE_XMA => disable_voice(acp, read_word(0)),
        ACP_CMD_ENABLE_XMAS | ACP_CMD_DISABLE_XMAS => {
            let count = acp.xma_voices.len() as u32;
            for i in 0..count {
                let mask_word = read_word((i as usize) / 32);
                if (mask_word & (1u32 << (i % 32))) != 0 {
                    if cmd == ACP_CMD_ENABLE_XMAS {
                        enable_voice(acp, i);
                    } else {
                        disable_voice(acp, i);
                    }
                }
            }
        }
        ACP_CMD_ADVANCE_XMA_READ => advance_read(acp, read_word(0), read_word(1)),
        _ => return false,
    }
    true
}

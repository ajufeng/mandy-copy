//! Opt-in environment-gated headless frame PNG writer (`LEONIDA_VK_DUMP_FRAMES_DIR`).
//!
//! Disabled by default with zero per-frame allocation when `LEONIDA_VK_DUMP_FRAMES_DIR` is unset.
//! Uses a pure-Rust, dependency-free uncompressed-DEFLATE RGBA8 PNG encoder so diagnostic captures
//! work offline across all platforms.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;

use crate::surface::CapturedFrame;

/// Environment variable enabling headless captured-frame PNG dumping into a target directory.
pub const ENV_DUMP_FRAMES_DIR: &str = "LEONIDA_VK_DUMP_FRAMES_DIR";
/// Optional cap on total PNG files written per process (default `16`).
pub const ENV_DUMP_FRAMES_MAX: &str = "LEONIDA_VK_DUMP_FRAMES_MAX";
/// Optional stride between dumped eligible frames (default `1`).
pub const ENV_DUMP_FRAMES_STRIDE: &str = "LEONIDA_VK_DUMP_FRAMES_STRIDE";
/// When set to `1`/`true`, skips completely black (`max_rgb == 0`) frames.
pub const ENV_DUMP_FRAMES_NONZERO: &str = "LEONIDA_VK_DUMP_FRAMES_NONZERO";

#[derive(Debug)]
struct FrameDumpConfig {
    dir: PathBuf,
    max_frames: u64,
    stride: u64,
    only_nonzero: bool,
    eligible_seen: AtomicU64,
    written_count: AtomicU64,
}

fn dump_config() -> Option<&'static FrameDumpConfig> {
    static CFG: OnceLock<Option<FrameDumpConfig>> = OnceLock::new();
    CFG.get_or_init(|| {
        let dir = std::env::var(ENV_DUMP_FRAMES_DIR).ok()?;
        let trimmed = dir.trim();
        if trimmed.is_empty() {
            return None;
        }
        let max_frames = std::env::var(ENV_DUMP_FRAMES_MAX)
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(16);
        let stride = std::env::var(ENV_DUMP_FRAMES_STRIDE)
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(1);
        let only_nonzero = std::env::var(ENV_DUMP_FRAMES_NONZERO)
            .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"))
            .unwrap_or(false);
        Some(FrameDumpConfig {
            dir: PathBuf::from(trimmed),
            max_frames,
            stride,
            only_nonzero,
            eligible_seen: AtomicU64::new(0),
            written_count: AtomicU64::new(0),
        })
    })
    .as_ref()
}

/// Dumps `frame` as an RGBA8 PNG into `LEONIDA_VK_DUMP_FRAMES_DIR` when opt-in dumping is enabled.
pub(crate) fn maybe_dump_captured_frame(frame: &CapturedFrame) {
    let Some(cfg) = dump_config() else {
        return;
    };
    if cfg.written_count.load(Ordering::Relaxed) >= cfg.max_frames {
        return;
    }
    if cfg.only_nonzero && !has_nonzero_rgb(&frame.pixels) {
        return;
    }
    let idx = cfg.eligible_seen.fetch_add(1, Ordering::AcqRel);
    if !idx.is_multiple_of(cfg.stride) {
        return;
    }
    let slot = cfg.written_count.fetch_add(1, Ordering::AcqRel);
    if slot >= cfg.max_frames {
        return;
    }
    let path = cfg
        .dir
        .join(format!("frame_{:06}.png", frame.frame_index));
    match write_captured_frame_png(frame, &path) {
        Ok(()) => {
            tracing::info!(
                frame_index = frame.frame_index,
                width = frame.extent.width,
                height = frame.extent.height,
                path = %path.display(),
                "dumped headless present frame PNG"
            );
        }
        Err(err) => {
            tracing::warn!(
                frame_index = frame.frame_index,
                path = %path.display(),
                error = %err,
                "failed to dump headless present frame PNG"
            );
        }
    }
}

fn has_nonzero_rgb(pixels: &[u8]) -> bool {
    pixels
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| (px[0] | px[1] | px[2]) != 0)
}

/// Converts a [`CapturedFrame`] into RGBA8 PNG bytes and writes them to `path`.
pub fn write_captured_frame_png(frame: &CapturedFrame, path: &Path) -> Result<(), String> {
    let width = frame.extent.width;
    let height = frame.extent.height;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "frame dimensions overflow RGBA8 byte length".to_owned())?;
    if frame.pixels.len() < expected {
        return Err(format!(
            "captured frame pixel buffer too small: got {}, need {expected}",
            frame.pixels.len()
        ));
    }
    let png = match frame.format {
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
            let mut rgba = Vec::with_capacity(expected);
            for px in frame.pixels[..expected].as_chunks::<4>().0 {
                rgba.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
            encode_rgba8_png(width, height, &rgba)?
        }
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
            encode_rgba8_png(width, height, &frame.pixels[..expected])?
        }
        other => {
            return Err(format!(
                "unsupported captured frame format for RGBA8 PNG dump: {other:?}"
            ));
        }
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }
    fs::write(path, png).map_err(|e| format!("write PNG failed: {e}"))
}

/// Encodes `rgba` (`width * height * 4` bytes, top-to-bottom RGBA8) as a valid PNG byte stream
/// using stored (uncompressed) DEFLATE blocks.
pub fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("PNG width and height must be non-zero".to_owned());
    }
    let row_bytes = (width as usize)
        .checked_mul(4)
        .ok_or_else(|| "PNG row stride overflow".to_owned())?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .ok_or_else(|| "PNG image size overflow".to_owned())?;
    if rgba.len() != expected {
        return Err(format!(
            "RGBA buffer length mismatch: got {}, expected {expected}",
            rgba.len()
        ));
    }

    // Build filtered scanlines (filter byte 0 = None per row).
    let raw_len = (row_bytes + 1)
        .checked_mul(height as usize)
        .ok_or_else(|| "PNG scanline buffer overflow".to_owned())?;
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..height as usize {
        raw.push(0u8);
        let start = y * row_bytes;
        raw.extend_from_slice(&rgba[start..start + row_bytes]);
    }

    // Wrap `raw` in a zlib stream (CMF=0x78, FLG=0x01) containing stored DEFLATE blocks.
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78);
    zlib.push(0x01);
    let mut offset = 0usize;
    while offset < raw.len() {
        let remaining = raw.len() - offset;
        let block_len = remaining.min(65_535);
        let is_final = offset + block_len == raw.len();
        zlib.push(u8::from(is_final));
        let len_u16 = block_len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + block_len]);
        offset += block_len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth = 8
    ihdr[9] = 6; // color type = RGBA
    ihdr[10] = 0; // compression = deflate
    ihdr[11] = 0; // filter = adaptive
    ihdr[12] = 0; // interlace = none
    write_png_chunk(&mut out, *b"IHDR", &ihdr);
    write_png_chunk(&mut out, *b"IDAT", &zlib);
    write_png_chunk(&mut out, *b"IEND", &[]);
    Ok(out)
}

fn write_png_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(data);
    let mut crc = crc32_update(0xFFFF_FFFF, &kind);
    crc = crc32_update(crc, data);
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

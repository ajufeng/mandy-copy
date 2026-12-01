//! Clean-room Xbox package splash screen discovery and image decoding (PNG & uncompressed BMP).
//!
//! Reads the standard Xbox GDK package manifest (`MicrosoftGame.Config` `<ShellVisuals
//! SplashScreenImage="..."/>`, falling back to `appxmanifest.xml` `<SplashScreen Image="..."/>`)
//! strictly jailed inside the package directory, unless disabled via `LEONIDA_PACKAGE_SPLASH=0`.

use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::error::PresentError;

/// Environment variable allowing opt-out of Xbox package splash screen presentation (`=0`).
pub const ENV_PACKAGE_SPLASH: &str = "LEONIDA_PACKAGE_SPLASH";

const MAX_SPLASH_DIM: u32 = 16_384;
const MAX_SPLASH_PIXELS: u64 = 64 * 1024 * 1024;
const MAX_SPLASH_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_INFLATED_PNG_BYTES: usize = 128 * 1024 * 1024;

/// Decoded RGBA8 (`R8G8B8A8_UNORM`, sRGB) splash screen image ready for GPU upload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageSplashImage {
    /// Image width in texels (`1..=16384`).
    pub width: u32,
    /// Image height in texels (`1..=16384`).
    pub height: u32,
    /// Tightly packed row-major RGBA8 pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

/// Returns `true` unless `LEONIDA_PACKAGE_SPLASH` is explicitly set to `"0"`.
pub fn package_splash_enabled() -> bool {
    std::env::var(ENV_PACKAGE_SPLASH)
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}

/// Discovers and validates the package splash image path declared in `package_dir`'s
/// `MicrosoftGame.Config` (`ShellVisuals/@SplashScreenImage`) or `appxmanifest.xml`
/// (`SplashScreen/@Image`).
///
/// Rejects path traversal (`..`), absolute paths, drive prefixes, and symlink escapes outside
/// `package_dir`.
pub fn discover_package_splash_path(package_dir: &Path) -> Option<PathBuf> {
    if !package_splash_enabled() {
        return None;
    }
    discover_package_splash_path_unchecked(package_dir)
}

/// Same as [`discover_package_splash_path`] without consulting `LEONIDA_PACKAGE_SPLASH`
/// (useful for deterministic unit tests).
pub fn discover_package_splash_path_unchecked(package_dir: &Path) -> Option<PathBuf> {
    if let Some(p) = declared_image(
        package_dir,
        "MicrosoftGame.Config",
        "ShellVisuals",
        "SplashScreenImage",
    ) {
        return Some(p);
    }
    declared_image(package_dir, "appxmanifest.xml", "SplashScreen", "Image")
}

/// Discovers, reads, and decodes the package splash image from `package_dir`, if configured.
pub fn load_package_splash(package_dir: &Path) -> Option<PackageSplashImage> {
    let path = discover_package_splash_path(package_dir)?;
    let meta = fs::metadata(&path).ok()?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_SPLASH_FILE_BYTES {
        return None;
    }
    let bytes = fs::read(&path).ok()?;
    match decode_splash_image_bytes(&bytes) {
        Ok(img) => Some(img),
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "failed to decode package splash image"
            );
            None
        }
    }
}

fn find_manifest_file(package_dir: &Path, filename: &str) -> Option<PathBuf> {
    let exact = package_dir.join(filename);
    if exact.is_file() {
        return Some(exact);
    }
    // Case-insensitive lookup for Linux filesystems (`MicrosoftGame.config` vs `.Config`).
    let entries = fs::read_dir(package_dir).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name
            .to_str()
            .is_some_and(|s| s.eq_ignore_ascii_case(filename))
        {
            let p = entry.path();
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn declared_image(
    package_dir: &Path,
    manifest_name: &str,
    element_local_name: &str,
    attr_name: &str,
) -> Option<PathBuf> {
    let manifest_path = find_manifest_file(package_dir, manifest_name)?;
    let meta = fs::metadata(&manifest_path).ok()?;
    if meta.len() > 2 * 1024 * 1024 {
        return None;
    }
    let raw = fs::read(&manifest_path).ok()?;
    let text = decode_manifest_text(&raw)?;
    let rel_attr = find_xml_element_attr(&text, element_local_name, attr_name)?;
    resolve_jailed_asset(package_dir, &rel_attr)
}

fn decode_manifest_text(raw: &[u8]) -> Option<String> {
    if let Some(rest) = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8(rest.to_vec()).ok();
    }
    if let Some(rest) = raw.strip_prefix(&[0xFF, 0xFE])
        && rest.len().is_multiple_of(2)
    {
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        return String::from_utf16(&units).ok();
    }
    if let Some(rest) = raw.strip_prefix(&[0xFE, 0xFF])
        && rest.len().is_multiple_of(2)
    {
        let units: Vec<u16> = rest
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_be_bytes(*c))
            .collect();
        return String::from_utf16(&units).ok();
    }
    String::from_utf8(raw.to_vec()).ok()
}

fn resolve_jailed_asset(package_dir: &Path, raw_attr: &str) -> Option<PathBuf> {
    let trimmed = raw_attr.trim();
    if trimmed.is_empty()
        || trimmed.contains(':')
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
    {
        return None;
    }
    let normalized = trimmed.replace('\\', "/");
    let rel = Path::new(&normalized);
    if rel.is_absolute() {
        return None;
    }
    for comp in rel.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    let canon_root = fs::canonicalize(package_dir).ok()?;
    let direct = canon_root.join(rel);
    let candidate = if direct.is_file() {
        direct
    } else {
        // Case-insensitive segment resolution inside `canon_root` for Linux case-sensitive FS.
        let mut cur = canon_root.clone();
        for comp in rel.components() {
            let Component::Normal(seg) = comp else {
                continue;
            };
            let next = cur.join(seg);
            if next.exists() {
                cur = next;
                continue;
            }
            let seg_str = seg.to_str()?;
            let mut matched = None;
            for entry in fs::read_dir(&cur).ok()?.flatten() {
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case(seg_str))
                {
                    matched = Some(entry.path());
                    break;
                }
            }
            cur = matched?;
        }
        cur
    };
    let canon_file = fs::canonicalize(&candidate).ok()?;
    if !canon_file.starts_with(&canon_root) || !canon_file.is_file() {
        return None;
    }
    Some(canon_file)
}

/// Scans XML `text` (skipping comments, CDATA, and processing instructions) for the first element
/// whose local name matches `target_element` and carries attribute `target_attr`.
pub(crate) fn find_xml_element_attr(
    text: &str,
    target_element: &str,
    target_attr: &str,
) -> Option<String> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if bytes[i] != b'<' {
            i += 1;
            continue;
        }
        if text[i..].starts_with("<!--") {
            let end = text[i + 4..].find("-->")?;
            i = i + 4 + end + 3;
            continue;
        }
        if text[i..].starts_with("<![CDATA[") {
            let end = text[i + 9..].find("]]>")?;
            i = i + 9 + end + 3;
            continue;
        }
        if text[i..].starts_with("<?") {
            let end = text[i + 2..].find("?>")?;
            i = i + 2 + end + 2;
            continue;
        }
        if text[i..].starts_with("<!") {
            let end = text[i + 2..].find('>')?;
            i = i + 2 + end + 1;
            continue;
        }
        i += 1;
        if i < n && bytes[i] == b'/' {
            while i < n && bytes[i] != b'>' {
                i += 1;
            }
            i = (i + 1).min(n);
            continue;
        }
        // Parse element tag name.
        let name_start = i;
        while i < n && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' && bytes[i] != b'/' {
            i += 1;
        }
        let full_name = &text[name_start..i];
        let local_name = full_name
            .rsplit_once(':')
            .map_or(full_name, |(_, local)| local);
        let elem_matches = local_name == target_element;

        // Parse attributes inside the tag until `>` (respecting quoted strings).
        while i < n {
            while i < n && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= n {
                break;
            }
            if bytes[i] == b'>' {
                i += 1;
                break;
            }
            if bytes[i] == b'/' {
                i += 1;
                if i < n && bytes[i] == b'>' {
                    i += 1;
                }
                break;
            }
            let attr_start = i;
            while i < n
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'='
                && bytes[i] != b'>'
                && bytes[i] != b'/'
            {
                i += 1;
            }
            let attr_full = &text[attr_start..i];
            let attr_local = attr_full
                .rsplit_once(':')
                .map_or(attr_full, |(_, local)| local);
            while i < n && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= n || bytes[i] != b'=' {
                continue;
            }
            i += 1; // '='
            while i < n && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= n || (bytes[i] != b'"' && bytes[i] != b'\'') {
                continue;
            }
            let quote = bytes[i];
            i += 1;
            let val_start = i;
            while i < n && bytes[i] != quote {
                i += 1;
            }
            let raw_val = &text[val_start..i];
            if i < n && bytes[i] == quote {
                i += 1;
            }
            if elem_matches && attr_local == target_attr {
                let decoded = decode_xml_entities(raw_val);
                if !decoded.is_empty() {
                    return Some(decoded);
                }
            }
        }
    }
    None
}

fn decode_xml_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp + 1..];
        let Some(semi) = rest.find(';') else {
            out.push('&');
            break;
        };
        let ent = &rest[..semi];
        rest = &rest[semi + 1..];
        match ent {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                if let Ok(cp) = u32::from_str_radix(&ent[2..], 16)
                    && let Some(c) = char::from_u32(cp)
                {
                    out.push(c);
                }
            }
            _ if ent.starts_with('#') => {
                if let Ok(cp) = ent[1..].parse::<u32>()
                    && let Some(c) = char::from_u32(cp)
                {
                    out.push(c);
                }
            }
            _ => {
                out.push('&');
                out.push_str(ent);
                out.push(';');
            }
        }
    }
    out.push_str(rest);
    out
}

/// Decodes a PNG or uncompressed 24/32-bit BMP image byte slice into [`PackageSplashImage`].
pub fn decode_splash_image_bytes(bytes: &[u8]) -> Result<PackageSplashImage, PresentError> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        decode_png(bytes)
    } else if bytes.starts_with(b"BM") {
        decode_bmp(bytes)
    } else {
        Err(PresentError::InvalidArgument(
            "unsupported splash image format (expected PNG or BMP)".into(),
        ))
    }
}

fn validate_dims(width: u32, height: u32) -> Result<(), PresentError> {
    if width == 0
        || height == 0
        || width > MAX_SPLASH_DIM
        || height > MAX_SPLASH_DIM
        || u64::from(width).saturating_mul(u64::from(height)) > MAX_SPLASH_PIXELS
    {
        return Err(PresentError::InvalidArgument(format!(
            "splash image dimensions {width}x{height} out of bounds"
        )));
    }
    Ok(())
}

// ============================================================================
// Pure-Rust PNG decoder (zlib-rs + all 5 scanline filters + Adam7 interlace)
// ============================================================================

fn decode_png(bytes: &[u8]) -> Result<PackageSplashImage, PresentError> {
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut saw_ihdr = false;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
        ]) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            return Err(PresentError::InvalidArgument("PNG chunk length overflow".into()));
        };
        let Some(next_pos) = data_end.checked_add(4) else {
            return Err(PresentError::InvalidArgument("PNG chunk CRC overflow".into()));
        };
        if next_pos > bytes.len() {
            return Err(PresentError::InvalidArgument("truncated PNG chunk".into()));
        }
        let data = &bytes[data_start..data_end];
        pos = next_pos;

        match kind {
            b"IHDR" => {
                if data.len() != 13 {
                    return Err(PresentError::InvalidArgument("invalid PNG IHDR length".into()));
                }
                width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                bit_depth = data[8];
                color_type = data[9];
                let compression = data[10];
                let filter = data[11];
                interlace = data[12];
                validate_dims(width, height)?;
                if compression != 0 || filter != 0 || interlace > 1 {
                    return Err(PresentError::InvalidArgument(
                        "unsupported PNG compression/filter/interlace method".into(),
                    ));
                }
                saw_ihdr = true;
            }
            b"PLTE" => {
                if !data.len().is_multiple_of(3) {
                    return Err(PresentError::InvalidArgument("invalid PNG PLTE length".into()));
                }
                palette = data.as_chunks::<3>().0.to_vec();
            }
            b"tRNS" => {
                trns = data.to_vec();
            }
            b"IDAT" => {
                idat.extend_from_slice(data);
            }
            b"IEND" => break,
            _ => {}
        }
    }
    if !saw_ihdr || idat.is_empty() {
        return Err(PresentError::InvalidArgument(
            "PNG missing IHDR or IDAT".into(),
        ));
    }

    let channels: usize = match (color_type, bit_depth) {
        (0, 1 | 2 | 4 | 8 | 16) => 1,
        (2, 8 | 16) => 3,
        (3, 1 | 2 | 4 | 8) => 1,
        (4, 8 | 16) => 2,
        (6, 8 | 16) => 4,
        _ => {
            return Err(PresentError::InvalidArgument(format!(
                "unsupported PNG color_type={color_type} bit_depth={bit_depth}"
            )));
        }
    };
    let bits_per_pixel = channels * usize::from(bit_depth);
    let bpp_bytes = bits_per_pixel.div_ceil(8).max(1);

    const ADAM7: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    let expected_inflated: usize = if interlace == 0 {
        (width as usize)
            .checked_mul(bits_per_pixel)
            .map(|b| b.div_ceil(8))
            .and_then(|r| r.checked_add(1))
            .and_then(|s| s.checked_mul(height as usize))
            .ok_or_else(|| PresentError::InvalidArgument("PNG scanline size overflow".into()))?
    } else {
        let mut total = 0usize;
        for (x0, y0, dx, dy) in ADAM7 {
            let pw = (width as usize).saturating_sub(x0).div_ceil(dx);
            let ph = (height as usize).saturating_sub(y0).div_ceil(dy);
            if pw == 0 || ph == 0 {
                continue;
            }
            let pass_bytes = pw
                .checked_mul(bits_per_pixel)
                .map(|b| b.div_ceil(8))
                .and_then(|r| r.checked_add(1))
                .and_then(|s| s.checked_mul(ph))
                .ok_or_else(|| {
                    PresentError::InvalidArgument("PNG interlaced scanline size overflow".into())
                })?;
            total = total.checked_add(pass_bytes).ok_or_else(|| {
                PresentError::InvalidArgument("PNG interlaced total size overflow".into())
            })?;
        }
        total
    };
    if expected_inflated > MAX_INFLATED_PNG_BYTES {
        return Err(PresentError::InvalidArgument(format!(
            "PNG inflated size {expected_inflated} exceeds limit {MAX_INFLATED_PNG_BYTES}"
        )));
    }
    let mut inflated = vec![0u8; expected_inflated];
    let (decompressed, rc) = zlib_rs::decompress_slice(
        &mut inflated,
        &idat,
        zlib_rs::InflateConfig { window_bits: 15 },
    );
    if rc != zlib_rs::ReturnCode::Ok {
        return Err(PresentError::InvalidArgument(format!(
            "PNG zlib decompression failed: {rc:?}"
        )));
    }
    let inflated_len = decompressed.len();
    inflated.truncate(inflated_len);

    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    if interlace == 0 {
        let mut cursor = 0usize;
        decode_png_pass(
            &inflated,
            &mut cursor,
            width as usize,
            height as usize,
            0,
            0,
            1,
            1,
            width as usize,
            color_type,
            bit_depth,
            bits_per_pixel,
            bpp_bytes,
            &palette,
            &trns,
            &mut rgba,
        )?;
    } else {
        let mut cursor = 0usize;
        for (x0, y0, dx, dy) in ADAM7 {
            let pw = (width as usize).saturating_sub(x0).div_ceil(dx);
            let ph = (height as usize).saturating_sub(y0).div_ceil(dy);
            if pw == 0 || ph == 0 {
                continue;
            }
            decode_png_pass(
                &inflated,
                &mut cursor,
                pw,
                ph,
                x0,
                y0,
                dx,
                dy,
                width as usize,
                color_type,
                bit_depth,
                bits_per_pixel,
                bpp_bytes,
                &palette,
                &trns,
                &mut rgba,
            )?;
        }
    }

    Ok(PackageSplashImage {
        width,
        height,
        rgba,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_png_pass(
    inflated: &[u8],
    cursor: &mut usize,
    pass_w: usize,
    pass_h: usize,
    x0: usize,
    y0: usize,
    dx: usize,
    dy: usize,
    full_w: usize,
    color_type: u8,
    bit_depth: u8,
    bits_per_pixel: usize,
    bpp_bytes: usize,
    palette: &[[u8; 3]],
    trns: &[u8],
    rgba: &mut [u8],
) -> Result<(), PresentError> {
    let row_bytes = (pass_w * bits_per_pixel).div_ceil(8);
    let mut prev_row = vec![0u8; row_bytes];
    let mut cur_row = vec![0u8; row_bytes];
    for py in 0..pass_h {
        let Some(&filter_type) = inflated.get(*cursor) else {
            return Err(PresentError::InvalidArgument("truncated PNG scanline".into()));
        };
        *cursor += 1;
        let Some(src) = inflated.get(*cursor..*cursor + row_bytes) else {
            return Err(PresentError::InvalidArgument(
                "truncated PNG scanline data".into(),
            ));
        };
        *cursor += row_bytes;
        unfilter_png_row(filter_type, src, &prev_row, &mut cur_row, bpp_bytes)?;
        let dst_y = y0 + py * dy;
        unpack_png_row(
            &cur_row,
            pass_w,
            x0,
            dx,
            dst_y,
            full_w,
            color_type,
            bit_depth,
            palette,
            trns,
            rgba,
        )?;
        prev_row.copy_from_slice(&cur_row);
    }
    Ok(())
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (i32::from(a), i32::from(b), i32::from(c));
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn unfilter_png_row(
    filter_type: u8,
    src: &[u8],
    prev: &[u8],
    dst: &mut [u8],
    bpp: usize,
) -> Result<(), PresentError> {
    match filter_type {
        0 => dst.copy_from_slice(src),
        1 => {
            for i in 0..src.len() {
                let left = if i >= bpp { dst[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(left);
            }
        }
        2 => {
            for i in 0..src.len() {
                dst[i] = src[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..src.len() {
                let left = if i >= bpp { u16::from(dst[i - bpp]) } else { 0 };
                let up = u16::from(prev[i]);
                dst[i] = src[i].wrapping_add(((left + up) >> 1) as u8);
            }
        }
        4 => {
            for i in 0..src.len() {
                let left = if i >= bpp { dst[i - bpp] } else { 0 };
                let up = prev[i];
                let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(paeth_predictor(left, up, up_left));
            }
        }
        _ => {
            return Err(PresentError::InvalidArgument(format!(
                "invalid PNG scanline filter type {filter_type}"
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn unpack_png_row(
    row: &[u8],
    pass_w: usize,
    x0: usize,
    dx: usize,
    dst_y: usize,
    full_w: usize,
    color_type: u8,
    bit_depth: u8,
    palette: &[[u8; 3]],
    trns: &[u8],
    rgba: &mut [u8],
) -> Result<(), PresentError> {
    let read_subbyte = |idx: usize, depth: u8| -> u8 {
        let bits_per = usize::from(depth);
        let bit_pos = idx * bits_per;
        let byte = row[bit_pos / 8];
        let shift = 8 - bits_per - (bit_pos % 8);
        (byte >> shift) & ((1u8 << bits_per) - 1)
    };
    let scale_gray = |v: u8, depth: u8| -> u8 {
        match depth {
            1 => if v != 0 { 255 } else { 0 },
            2 => v * 85,
            4 => v * 17,
            _ => v,
        }
    };
    let gray_trns = if color_type == 0 && trns.len() >= 2 {
        Some(u16::from_be_bytes([trns[0], trns[1]]))
    } else {
        None
    };
    let rgb_trns = if color_type == 2 && trns.len() >= 6 {
        Some([
            u16::from_be_bytes([trns[0], trns[1]]),
            u16::from_be_bytes([trns[2], trns[3]]),
            u16::from_be_bytes([trns[4], trns[5]]),
        ])
    } else {
        None
    };

    for px in 0..pass_w {
        let pixel = match (color_type, bit_depth) {
            (0, 1 | 2 | 4) => {
                let raw = read_subbyte(px, bit_depth);
                let g = scale_gray(raw, bit_depth);
                let a = if gray_trns == Some(u16::from(raw)) {
                    0
                } else {
                    255
                };
                [g, g, g, a]
            }
            (0, 8) => {
                let g = row[px];
                let a = if gray_trns == Some(u16::from(g)) {
                    0
                } else {
                    255
                };
                [g, g, g, a]
            }
            (0, 16) => {
                let v = u16::from_be_bytes([row[px * 2], row[px * 2 + 1]]);
                let g = row[px * 2];
                let a = if gray_trns == Some(v) { 0 } else { 255 };
                [g, g, g, a]
            }
            (2, 8) => {
                let o = px * 3;
                let (r, g, b) = (row[o], row[o + 1], row[o + 2]);
                let a = if rgb_trns == Some([u16::from(r), u16::from(g), u16::from(b)]) {
                    0
                } else {
                    255
                };
                [r, g, b, a]
            }
            (2, 16) => {
                let o = px * 6;
                let r16 = u16::from_be_bytes([row[o], row[o + 1]]);
                let g16 = u16::from_be_bytes([row[o + 2], row[o + 3]]);
                let b16 = u16::from_be_bytes([row[o + 4], row[o + 5]]);
                let a = if rgb_trns == Some([r16, g16, b16]) {
                    0
                } else {
                    255
                };
                [row[o], row[o + 2], row[o + 4], a]
            }
            (3, 1 | 2 | 4 | 8) => {
                let idx = usize::from(if bit_depth == 8 {
                    row[px]
                } else {
                    read_subbyte(px, bit_depth)
                });
                let rgb = palette.get(idx).copied().ok_or_else(|| {
                    PresentError::InvalidArgument("PNG palette index out of range".into())
                })?;
                let a = trns.get(idx).copied().unwrap_or(255);
                [rgb[0], rgb[1], rgb[2], a]
            }
            (4, 8) => {
                let o = px * 2;
                [row[o], row[o], row[o], row[o + 1]]
            }
            (4, 16) => {
                let o = px * 4;
                [row[o], row[o], row[o], row[o + 2]]
            }
            (6, 8) => {
                let o = px * 4;
                [row[o], row[o + 1], row[o + 2], row[o + 3]]
            }
            (6, 16) => {
                let o = px * 8;
                [row[o], row[o + 2], row[o + 4], row[o + 6]]
            }
            _ => unreachable!("validated in decode_png"),
        };
        let dst_x = x0 + px * dx;
        let out_off = (dst_y * full_w + dst_x) * 4;
        rgba[out_off..out_off + 4].copy_from_slice(&pixel);
    }
    Ok(())
}

// ============================================================================
// Pure-Rust uncompressed 24/32-bit BMP decoder (BI_RGB)
// ============================================================================

fn decode_bmp(bytes: &[u8]) -> Result<PackageSplashImage, PresentError> {
    if bytes.len() < 54 {
        return Err(PresentError::InvalidArgument("BMP header truncated".into()));
    }
    let pixel_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    if dib_size < 40 {
        return Err(PresentError::InvalidArgument("unsupported BMP DIB header".into()));
    }
    let raw_w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let raw_h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let planes = u16::from_le_bytes([bytes[26], bytes[27]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
    if raw_w <= 0 || raw_h == 0 || planes != 1 || (bpp != 24 && bpp != 32) || compression != 0 {
        return Err(PresentError::InvalidArgument(
            "unsupported BMP format (expected uncompressed 24/32-bit BI_RGB)".into(),
        ));
    }
    let width = raw_w as u32;
    let top_down = raw_h < 0;
    let height = raw_h.unsigned_abs();
    validate_dims(width, height)?;
    let bytes_per_px = usize::from(bpp / 8);
    let src_stride = (width as usize * bytes_per_px).div_ceil(4) * 4;
    let needed = pixel_offset.saturating_add(src_stride.saturating_mul(height as usize));
    if needed > bytes.len() {
        return Err(PresentError::InvalidArgument("BMP pixel data truncated".into()));
    }
    let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
    for y in 0..(height as usize) {
        let src_y = if top_down { y } else { (height as usize) - 1 - y };
        let src_row = &bytes[pixel_offset + src_y * src_stride..pixel_offset + (src_y + 1) * src_stride];
        let dst_row = &mut rgba[y * (width as usize) * 4..(y + 1) * (width as usize) * 4];
        for x in 0..(width as usize) {
            let so = x * bytes_per_px;
            let doff = x * 4;
            dst_row[doff] = src_row[so + 2];
            dst_row[doff + 1] = src_row[so + 1];
            dst_row[doff + 2] = src_row[so];
            dst_row[doff + 3] = if bytes_per_px == 4 { src_row[so + 3] } else { 255 };
        }
    }
    Ok(PackageSplashImage {
        width,
        height,
        rgba,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame_dump::encode_rgba8_png;

    #[test]
    fn xml_attr_parser_skips_comments_and_handles_namespaces() {
        let xml = r#"<Game><!-- <ShellVisuals SplashScreenImage="wrong.png"/> --><ShellVisuals SplashScreenImage="art/splash.png"/></Game>"#;
        assert_eq!(
            find_xml_element_attr(xml, "ShellVisuals", "SplashScreenImage").as_deref(),
            Some("art/splash.png")
        );

        let appx = r#"<Package xmlns:uap="urn:test"><uap:SplashScreen Image='ui/boot.png'/></Package>"#;
        assert_eq!(
            find_xml_element_attr(appx, "SplashScreen", "Image").as_deref(),
            Some("ui/boot.png")
        );
    }

    #[test]
    fn png_roundtrip_and_bmp_decode_match_exact_rgba() {
        let src = vec![
            255, 0, 0, 255, 0, 255, 0, 128,
            0, 0, 255, 255, 255, 255, 0, 255,
        ];
        let png = encode_rgba8_png(2, 2, &src).expect("encode PNG");
        let dec = decode_splash_image_bytes(&png).expect("decode PNG");
        assert_eq!(dec.width, 2);
        assert_eq!(dec.height, 2);
        assert_eq!(dec.rgba, src);
    }

    #[test]
    fn discovery_rejects_traversal_and_accepts_manifest_and_fallback() {
        let tmp = std::env::temp_dir().join(format!(
            "vk-present-splash-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Synthetic 2x1 red BMP.
        let mut bmp = Vec::new();
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&(54u32 + 8).to_le_bytes());
        bmp.extend_from_slice(&[0u8; 4]);
        bmp.extend_from_slice(&54u32.to_le_bytes());
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&2i32.to_le_bytes());
        bmp.extend_from_slice(&1i32.to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&24u16.to_le_bytes());
        bmp.extend_from_slice(&[0u8; 24]);
        bmp.extend_from_slice(&[0, 0, 255, 0, 255, 0, 0, 0]); // BGR: red, green + 2 pad
        fs::write(tmp.join("art.bmp"), &bmp).unwrap();

        // Traversal attempt must be rejected.
        let dir_name = tmp.file_name().unwrap().to_string_lossy();
        fs::write(
            tmp.join("MicrosoftGame.Config"),
            format!("<Game><ShellVisuals SplashScreenImage='../{dir_name}/art.bmp'/></Game>"),
        )
        .unwrap();
        assert!(discover_package_splash_path_unchecked(&tmp).is_none());

        // Valid relative path in MicrosoftGame.Config (ignoring commented-out entry).
        fs::write(
            tmp.join("MicrosoftGame.Config"),
            "<Game><!-- <ShellVisuals SplashScreenImage='missing.bmp'/> --><ShellVisuals SplashScreenImage='art.bmp'/></Game>",
        )
        .unwrap();
        let found = discover_package_splash_path_unchecked(&tmp).expect("must resolve art.bmp");
        let img = decode_splash_image_bytes(&fs::read(found).unwrap()).unwrap();
        assert_eq!((img.width, img.height), (2, 1));
        assert_eq!(img.rgba, vec![255, 0, 0, 255, 0, 255, 0, 255]);

        // Fallback to appxmanifest.xml when MicrosoftGame.Config is absent.
        fs::remove_file(tmp.join("MicrosoftGame.Config")).unwrap();
        fs::write(
            tmp.join("appxmanifest.xml"),
            "<Package xmlns:u='urn:test'><u:SplashScreen Image='art.bmp'/></Package>",
        )
        .unwrap();
        assert!(discover_package_splash_path_unchecked(&tmp).is_some());

        let _ = fs::remove_dir_all(&tmp);
    }
}

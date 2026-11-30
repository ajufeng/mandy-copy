//! Places in the title's code that write what is nearly always there already, changed at load to
//! look first (`LEONIDA_WRITE_SITES=<file>`; off without it): flags that are set, registers and
//! constants moved to memory, 16 and 32 bytes of the vector registers.
//!
//! The title's threads raise flags in their objects at every use ("drawn this frame"): `or byte
//! [object+n], bit`. The objects lie in memory that copies for the card are kept of, and each such
//! write was a fault on a guarded page, a copy of its block and a guard again, for a byte that
//! stayed as it was (a fifth of a frame's write faults at one place, run faults-3). Here the
//! instruction becomes a jump to code of ours that reads the byte, leaves the flags the instruction
//! leaves, and runs the instruction only if the byte would change.
//!
//! The places are not ours to know: `leonida-gpu` (`titlewrite`) finds them while the title runs,
//! by their faults, and writes them into that file behind a header naming the executable's PE
//! identity (`TimeDateStamp`, `SizeOfImage` and a BLAKE3 digest of its executable sections),
//! followed by a line per place: the image file's name and the place's hexadecimal offset in it.
//! Nothing of the title's code is kept. Notes without a matching executable header, or notes that
//! do not point at a supported store instruction, are left alone.

use std::path::Path;
use std::sync::Mutex;

/// An `or byte [m], constant` at the start of `code`: its length, the bytes that name its address
/// (prefix or 0, ModRM without its register field, what follows up to the constant), the constant.
fn or_byte(code: &[u8]) -> Option<(usize, u8, u8, &[u8], u8)> {
    let mut at = 0;
    let mut rex = 0;
    if code.first()? & 0xf0 == 0x40 {
        rex = code[0];
        at = 1;
    }
    let (&op, &modrm) = (code.get(at)?, code.get(at + 1)?);
    if op != 0x80 || modrm >> 3 & 7 != 1 {
        return None;
    }
    let (mode, rm) = (modrm >> 6, modrm & 7);
    // Not a register, nor the instruction pointer's neighbourhood.
    if mode == 3 || mode == 0 && rm == 5 {
        return None;
    }
    let rest = at + 2;
    let mut end = rest;
    if rm == 4 {
        let sib = *code.get(end)?;
        // Not the stack, whose pointer is another in our code; a plain address is left too.
        if sib & 7 == 4 && rex & 1 == 0 || sib & 7 == 5 && mode == 0 {
            return None;
        }
        end += 1;
    }
    end += match mode {
        1 => 1,
        2 => 4,
        _ => 0,
    };
    let constant = *code.get(end)?;
    Some((end + 1, rex, modrm, &code[rest..end], constant))
}

/// How many bytes behind a ModRM byte name an address, `None` for a register, for the instruction
/// pointer's neighbourhood, the stack (whose pointer is another in our code) and a plain address.
/// `b`: the prefix's bit for the base.
fn address(code: &[u8], modrm: u8, b: bool) -> Option<usize> {
    let (mode, rm) = (modrm >> 6, modrm & 7);
    if mode == 3 || mode == 0 && rm == 5 {
        return None;
    }
    let mut len = 0;
    if rm == 4 {
        let sib = *code.first()?;
        if sib & 7 == 4 && !b || sib & 7 == 5 && mode == 0 {
            return None;
        }
        len = 1;
    }
    len += match mode {
        1 => 1,
        2 => 4,
        _ => 0,
    };
    Some(len)
}

/// The end of a stub that has nothing in rcx if the write is left out, and the title's rcx on the
/// stack: the write (`code[..len]`, at `at`) or not, and back. `wide`: all of rcx counts.
fn write_or_not(out: &mut Vec<u8>, stub: usize, code: &[u8], at: usize, len: usize, wide: bool) -> Option<()> {
    if !wide {
        out.push(0x67);
    }
    out.extend([0xe3, u8::try_from(1 + len + 5).ok()?]); // jrcxz (jecxz) past the write
    out.push(0x59); // pop rcx
    out.extend(&code[..len]);
    out.extend(crate::console_insn::jump(stub + out.len(), at + len)?);
    out.push(0x59);
    out.extend(crate::console_insn::jump(stub + out.len(), at + len)?);
    Some(())
}

/// [`stub`] for a vector register's store. No flag is touched.
fn vector_stub(code: &[u8], at: usize, stub: usize) -> Option<(usize, Vec<u8>)> {
    let (reg_high, xb, third, op_at) = match *code.first()? {
        0xc5 => {
            let b = *code.get(1)?;
            (b & 0x80 == 0, 0x60, b, 2)
        }
        0xc4 => {
            let b = *code.get(1)?;
            if b & 0x1f != 1 {
                return None;
            }
            (b & 0x80 == 0, b & 0x60, *code.get(2)?, 3)
        }
        _ => return None,
    };
    let (op, modrm) = (*code.get(op_at)?, *code.get(op_at + 1)?);
    if !matches!((op, third & 3), (0x11 | 0x29, 0 | 1) | (0x7f, 1 | 2)) || third >> 3 & 15 != 15 {
        return None;
    }
    let long = third & 4;
    if !std::is_x86_feature_detected!("avx2") {
        return None;
    }
    let rest = address(code.get(op_at + 2..)?, modrm, xb & 0x20 == 0)?;
    let len = op_at + 2 + rest;
    if len < 5 {
        return None;
    }
    let reg = modrm >> 3 & 7 | if reg_high { 8 } else { 0 };
    let spare = if reg == 1 { 2u8 } else { 1 };
    let mut out = vec![0x51]; // push rcx
    out.extend([0x48, 0x8d, 0x64, 0x24, 0xe0]); // lea rsp, [rsp-32]
    out.extend([0xc5, 0xfe, 0x7f, spare << 3 | 4, 0x24]); // vmovdqu [rsp], spare (32 bytes)
    // vpcmpeqb spare, reg, [m]
    out.extend([0xc4, 0x80 | xb | 1, (!reg & 15) << 3 | long | 1, 0x74, modrm & 0xc7 | spare << 3]);
    out.extend(&code[op_at + 2..len]);
    out.extend([0xc5, 0xf9 | long, 0xd7, 0xc8 | spare]); // vpmovmskb ecx, spare
    out.extend([0xc5, 0xfe, 0x6f, spare << 3 | 4, 0x24]); // vmovdqu spare, [rsp]
    out.extend([0x48, 0x8d, 0x64, 0x24, 0x20]); // lea rsp, [rsp+32]
    out.extend([0xf7, 0xd1]); // not ecx
    if long == 0 {
        out.extend([0x0f, 0xb7, 0xc9]); // movzx ecx, cx
    }
    write_or_not(&mut out, stub, code, at, len, false)?;
    Some((len, out))
}

/// [`stub`] for a `mov` of a register or a constant, 4 or 8 bytes. No flag is touched.
fn move_stub(code: &[u8], at: usize, stub: usize) -> Option<(usize, Vec<u8>)> {
    let mut at_op = 0;
    let mut rex = 0x40;
    if code.first()? & 0xf0 == 0x40 {
        rex = code[0];
        at_op = 1;
    }
    let (op, modrm) = (*code.get(at_op)?, *code.get(at_op + 1)?);
    let wide = rex & 8 != 0;
    let reg = modrm >> 3 & 7 | (rex & 4) << 1;
    let rest = address(code.get(at_op + 2..)?, modrm, rex & 1 != 0)?;
    let end = at_op + 2 + rest;
    let (len, constant) = match op {
        0x89 if reg != 1 && reg != 4 => (end, None),
        0xc7 if reg & 7 == 0 => {
            let bytes = code.get(end..end + 4)?.try_into().ok()?;
            (end + 4, Some(i32::from_le_bytes(bytes).checked_add(1)?))
        }
        _ => return None,
    };
    if len < 5 {
        return None;
    }
    let mut out = vec![0x51]; // push rcx
    out.extend([rex & 0x4b, 0x8b, modrm & 0xc7 | 1 << 3]); // mov rcx, [m]
    out.extend(&code[at_op + 2..end]);
    let w = 0x40 | rex & 8;
    out.extend([w, 0xf7, 0xd1]); // not rcx
    match constant {
        Some(next) => {
            out.extend([w, 0x8d, 0x89]); // lea rcx, [rcx+constant+1]
            out.extend(next.to_le_bytes());
        }
        // lea rcx, [rcx+reg+1]
        None => out.extend([w | (reg & 8) >> 2, 0x8d, 0x4c, (reg & 7) << 3 | 1, 1]),
    }
    write_or_not(&mut out, stub, code, at, len, wide)?;
    Some((len, out))
}

/// The code at `stub` for the instruction at `at` (`code` from there).
fn stub(code: &[u8], at: usize, stub: usize) -> Option<(usize, Vec<u8>)> {
    vector_stub(code, at, stub).or_else(|| move_stub(code, at, stub)).or_else(|| or_stub(code, at, stub))
}

/// [`stub`] for the `or` of a byte with a constant.
fn or_stub(code: &[u8], at: usize, stub: usize) -> Option<(usize, Vec<u8>)> {
    let (len, rex, modrm, rest, constant) = or_byte(code)?;
    if len < 5 {
        return None;
    }
    let mut out = vec![0x50, 0x51]; // push rax, push rcx
    // movzx eax, byte [m] (the prefix's register field is none of it)
    if rex & 0x43 != 0 {
        out.push(rex & 0x43);
    }
    out.extend([0x0f, 0xb6, modrm & 0xc7]);
    out.extend(rest);
    out.extend([0x89, 0xc1]); // mov ecx, eax
    out.extend([0xf7, 0xd1]); // not ecx
    out.extend([0x81, 0xe1, constant, 0, 0, 0]); // and ecx, constant: the bits to be set
    out.extend([0x0c, constant]); // or al, constant: the flags
    let back = |out: &mut Vec<u8>| {
        let from = stub + out.len();
        out.extend(crate::console_insn::jump(from, at + len)?);
        Some(())
    };
    let mut write = vec![0x59, 0x58]; // pop rcx, pop rax
    write.extend(&code[..len]);
    out.extend([0x67, 0xe3, u8::try_from(write.len() + 5).ok()?]); // jecxz past it
    out.extend(write);
    back(&mut out)?;
    out.extend([0x59, 0x58]);
    back(&mut out)?;
    Some((len, out))
}

/// Executable identity stamped onto `LEONIDA_WRITE_SITES` notes so instruction
/// sites recorded from one PE32+ build are never patched onto another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeIdentity {
    pub timestamp: u32,
    pub size_of_image: u32,
    pub text_blake3: [u8; 32],
}

impl PeIdentity {
    /// Extracts the identity of an unmapped PE32+ x86-64 image file.
    pub fn from_pe_bytes(bytes: &[u8]) -> Option<Self> {
        parse_pe_identity(bytes, false)
    }

    /// Extracts the identity of a mapped PE32+ x86-64 image in memory.
    pub fn from_mapped_bytes(bytes: &[u8]) -> Option<Self> {
        parse_pe_identity(bytes, true)
    }

    /// Formats the `# leonida-write-sites v1 ...` header line for `image`.
    pub fn header_line(&self, image: &str) -> String {
        let mut hex = String::with_capacity(64);
        for b in self.text_blake3 {
            use std::fmt::Write;
            let _ = write!(hex, "{b:02x}");
        }
        format!(
            "# leonida-write-sites v1 {image} timestamp={:08x} size={:08x} text_blake3={hex}",
            self.timestamp, self.size_of_image
        )
    }

    /// Parses a `# leonida-write-sites v1 ...` header line into `(image, identity)`.
    pub fn parse_header_line(line: &str) -> Option<(String, Self)> {
        let mut words = line.split_whitespace();
        if words.next()? != "#" || words.next()? != "leonida-write-sites" || words.next()? != "v1" {
            return None;
        }
        let image = words.next()?;
        if image.is_empty() {
            return None;
        }
        let timestamp = parse_hex_u32(words.next()?.strip_prefix("timestamp=")?)?;
        let size_of_image = parse_hex_u32(words.next()?.strip_prefix("size=")?)?;
        if size_of_image == 0 {
            return None;
        }
        let text_blake3 = parse_hex_32(words.next()?.strip_prefix("text_blake3=")?)?;
        if words.next().is_some() {
            return None;
        }
        Some((
            image.to_owned(),
            Self {
                timestamp,
                size_of_image,
                text_blake3,
            },
        ))
    }
}

fn read_u16_le(bytes: &[u8], at: usize) -> Option<u16> {
    let end = at.checked_add(2)?;
    Some(u16::from_le_bytes(bytes.get(at..end)?.try_into().ok()?))
}

fn read_u32_le(bytes: &[u8], at: usize) -> Option<u32> {
    let end = at.checked_add(4)?;
    Some(u32::from_le_bytes(bytes.get(at..end)?.try_into().ok()?))
}

fn parse_hex_u32(text: &str) -> Option<u32> {
    let hex = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")).unwrap_or(text);
    if hex.is_empty() || hex.len() > 8 {
        return None;
    }
    u32::from_str_radix(hex, 16).ok()
}

fn parse_hex_32(text: &str) -> Option<[u8; 32]> {
    if text.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(text.get(i * 2..i * 2 + 2)?, 16).ok()?;
    }
    Some(out)
}

fn parse_pe_identity(bytes: &[u8], mapped: bool) -> Option<PeIdentity> {
    const DOS_E_LFANEW: usize = 0x3c;
    const MACHINE_AMD64: u16 = 0x8664;
    const PE32_PLUS_MAGIC: u16 = 0x020b;
    const OPT_SIZE_OF_IMAGE: usize = 56;
    const SECTION_HEADER_SIZE: usize = 40;
    const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
    const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;

    if bytes.get(0..2) != Some(b"MZ") {
        return None;
    }
    let lfanew = read_u32_le(bytes, DOS_E_LFANEW)? as usize;
    if bytes.get(lfanew..lfanew.checked_add(4)?) != Some(b"PE\0\0") {
        return None;
    }
    let fh = lfanew.checked_add(4)?;
    if read_u16_le(bytes, fh)? != MACHINE_AMD64 {
        return None;
    }
    let num_sections = read_u16_le(bytes, fh.checked_add(2)?)? as usize;
    if num_sections == 0 || num_sections > 96 {
        return None;
    }
    let timestamp = read_u32_le(bytes, fh.checked_add(4)?)?;
    let opt_size = read_u16_le(bytes, fh.checked_add(16)?)? as usize;
    if opt_size < 112 {
        return None;
    }
    let opt = fh.checked_add(20)?;
    if read_u16_le(bytes, opt)? != PE32_PLUS_MAGIC {
        return None;
    }
    let size_of_image = read_u32_le(bytes, opt.checked_add(OPT_SIZE_OF_IMAGE)?)?;
    if size_of_image == 0 {
        return None;
    }
    if mapped && bytes.len() != size_of_image as usize {
        return None;
    }
    let sec_table = opt.checked_add(opt_size)?;
    let mut hasher = blake3::Hasher::new();
    let mut code_sections = 0usize;
    for i in 0..num_sections {
        let sec_off = sec_table.checked_add(i.checked_mul(SECTION_HEADER_SIZE)?)?;
        let sec = bytes.get(sec_off..sec_off.checked_add(SECTION_HEADER_SIZE)?)?;
        let name = &sec[0..8];
        let virtual_size = read_u32_le(sec, 8)?;
        let virtual_address = read_u32_le(sec, 12)?;
        let size_of_raw_data = read_u32_le(sec, 16)?;
        let pointer_to_raw_data = read_u32_le(sec, 20)?;
        let characteristics = read_u32_le(sec, 36)?;
        if characteristics & (IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE) == 0 {
            continue;
        }
        let code_len = match (virtual_size, size_of_raw_data) {
            (0, 0) | (_, 0) => continue,
            (0, raw) => raw as usize,
            (virt, raw) => virt.min(raw) as usize,
        };
        if (virtual_address as usize).checked_add(code_len)? > size_of_image as usize {
            return None;
        }
        let start = if mapped {
            virtual_address as usize
        } else {
            pointer_to_raw_data as usize
        };
        let body = bytes.get(start..start.checked_add(code_len)?)?;
        hasher.update(name);
        hasher.update(&virtual_address.to_le_bytes());
        hasher.update(&virtual_size.to_le_bytes());
        hasher.update(&(code_len as u32).to_le_bytes());
        hasher.update(&characteristics.to_le_bytes());
        hasher.update(body);
        code_sections += 1;
    }
    if code_sections == 0 {
        return None;
    }
    Some(PeIdentity {
        timestamp,
        size_of_image,
        text_blake3: *hasher.finalize().as_bytes(),
    })
}

fn is_write_sites_header_comment(trimmed: &str) -> bool {
    let mut words = trimmed.split_whitespace();
    words.next() == Some("#") && words.next() == Some("leonida-write-sites")
}

#[derive(Debug, PartialEq, Eq)]
enum VerifyError {
    MissingHeader,
    MalformedHeader,
    NoHeaderForImage,
    Mismatch {
        recorded: PeIdentity,
        actual: PeIdentity,
    },
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingHeader => {
                f.write_str("missing executable identity header before site entries")
            }
            Self::MalformedHeader => f.write_str("malformed leonida-write-sites identity header"),
            Self::NoHeaderForImage => {
                f.write_str("notes file carries no executable identity header for this image")
            }
            Self::Mismatch { recorded, actual } => write!(
                f,
                "executable identity mismatch (recorded timestamp={:#x} size={:#x}, loaded timestamp={:#x} size={:#x}, code_digest_equal={})",
                recorded.timestamp,
                recorded.size_of_image,
                actual.timestamp,
                actual.size_of_image,
                recorded.text_blake3 == actual.text_blake3
            ),
        }
    }
}

fn verify_list(name: &str, actual: &PeIdentity, list: &str) -> Result<Vec<usize>, VerifyError> {
    let mut matched_header = false;
    let mut saw_other_entries = false;
    let mut offsets = Vec::new();
    for line in list.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('#') {
            if is_write_sites_header_comment(trimmed) {
                let (hdr_image, hdr_id) =
                    PeIdentity::parse_header_line(trimmed).ok_or(VerifyError::MalformedHeader)?;
                if hdr_image.eq_ignore_ascii_case(name) {
                    if hdr_id != *actual {
                        return Err(VerifyError::Mismatch {
                            recorded: hdr_id,
                            actual: *actual,
                        });
                    }
                    matched_header = true;
                } else {
                    saw_other_entries = true;
                }
            }
            continue;
        }
        let mut words = trimmed.split_whitespace();
        let Some(image) = words.next() else {
            continue;
        };
        if image.eq_ignore_ascii_case(name) {
            if !matched_header {
                return Err(VerifyError::MissingHeader);
            }
            let Some(offset_tok) = words.next() else {
                continue;
            };
            if words.next().is_some() {
                continue;
            }
            let hex = offset_tok
                .strip_prefix("0x")
                .or_else(|| offset_tok.strip_prefix("0X"))
                .unwrap_or(offset_tok);
            if let Ok(offset) = usize::from_str_radix(hex, 16) {
                offsets.push(offset);
            }
        } else {
            saw_other_entries = true;
        }
    }
    if !matched_header && saw_other_entries {
        return Err(VerifyError::NoHeaderForImage);
    }
    Ok(offsets)
}

/// Records `(image, offset)` into `path` stamped with `identity`.
///
/// Any legacy unheadered entries or stale entries whose recorded header for
/// `image` differs from `identity` are replaced cleanly so an updated
/// executable can record fresh notes instead of staying stuck on old ones.
pub fn record_site(
    path: &Path,
    image: &str,
    identity: &PeIdentity,
    offset: usize,
) -> std::io::Result<bool> {
    static FILE_LOCK: Mutex<()> = Mutex::new(());
    struct ImageSection {
        image: String,
        identity: PeIdentity,
        offsets: Vec<usize>,
        valid: bool,
    }

    let _guard = FILE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let existing = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e),
    };
    let mut sections: Vec<ImageSection> = Vec::new();
    let mut corrupt_header_seen = false;
    for line in existing.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('#') {
            if is_write_sites_header_comment(trimmed) {
                match PeIdentity::parse_header_line(trimmed) {
                    Some((hdr_image, hdr_id)) => {
                        corrupt_header_seen = false;
                        if let Some(sec) = sections
                            .iter_mut()
                            .find(|s| s.image.eq_ignore_ascii_case(&hdr_image))
                        {
                            if !sec.valid || sec.identity != hdr_id {
                                sec.valid = false;
                            }
                        } else {
                            sections.push(ImageSection {
                                image: hdr_image,
                                identity: hdr_id,
                                offsets: Vec::new(),
                                valid: true,
                            });
                        }
                    }
                    None => {
                        corrupt_header_seen = true;
                    }
                }
            }
            continue;
        }
        let mut words = trimmed.split_whitespace();
        let (Some(line_img), Some(off_tok)) = (words.next(), words.next()) else {
            continue;
        };
        if words.next().is_some() {
            continue;
        }
        if corrupt_header_seen {
            if let Some(sec) = sections
                .iter_mut()
                .find(|s| s.image.eq_ignore_ascii_case(line_img))
            {
                sec.valid = false;
            }
            continue;
        }
        if let Some(sec) = sections
            .iter_mut()
            .find(|s| s.image.eq_ignore_ascii_case(line_img))
        {
            if sec.valid {
                let hex = off_tok
                    .strip_prefix("0x")
                    .or_else(|| off_tok.strip_prefix("0X"))
                    .unwrap_or(off_tok);
                if let Ok(off) = usize::from_str_radix(hex, 16)
                    && !sec.offsets.contains(&off)
                {
                    sec.offsets.push(off);
                }
            }
        } else {
            sections.push(ImageSection {
                image: line_img.to_owned(),
                identity: *identity,
                offsets: Vec::new(),
                valid: false,
            });
        }
    }

    if let Some(sec) = sections
        .iter_mut()
        .find(|s| s.image.eq_ignore_ascii_case(image))
    {
        if sec.valid && sec.identity == *identity {
            if sec.offsets.contains(&offset) {
                return Ok(false);
            }
            sec.offsets.push(offset);
        } else {
            tracing::warn!(
                image,
                "replacing stale or unheadered LEONIDA_WRITE_SITES entries with current executable identity"
            );
            *sec = ImageSection {
                image: image.to_owned(),
                identity: *identity,
                offsets: vec![offset],
                valid: true,
            };
        }
    } else {
        sections.push(ImageSection {
            image: image.to_owned(),
            identity: *identity,
            offsets: vec![offset],
            valid: true,
        });
    }
    sections.retain(|s| s.valid);

    let mut rendered = String::new();
    for sec in &sections {
        rendered.push_str(&sec.identity.header_line(&sec.image));
        rendered.push('\n');
        for &off in &sec.offsets {
            use std::fmt::Write;
            let _ = writeln!(rendered, "{} {off:x}", sec.image);
        }
    }
    std::fs::write(path, rendered.as_bytes())?;
    Ok(true)
}

#[cfg(windows)]
fn module_file_identity(base: usize, size: usize) -> Option<PeIdentity> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    const FLAGS: u32 =
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    let mut module = std::ptr::null_mut();
    // SAFETY: queries whether `base` lies inside a loaded OS module without altering its refcount.
    let ok = unsafe { GetModuleHandleExW(FLAGS, base as *const u16, &mut module) };
    if ok == 0 || module as usize != base {
        return None;
    }
    let mut buf = vec![0u16; 1024];
    loop {
        // SAFETY: `module` is a live module handle and `buf` has `buf.len()` writable `u16`s.
        let n = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if n == 0 {
            return None;
        }
        if n < buf.len() {
            let path = std::path::PathBuf::from(OsString::from_wide(&buf[..n]));
            let bytes = std::fs::read(path).ok()?;
            let id = PeIdentity::from_pe_bytes(&bytes)?;
            return (id.size_of_image as usize == size).then_some(id);
        }
        buf.resize(buf.len().checked_mul(2)?, 0);
    }
}

/// # Safety
/// `base..base + size` must be readable mapped memory when `size > 0`.
unsafe fn loaded_identity(base: usize, size: usize) -> Option<PeIdentity> {
    if base == 0 || size < 0x100 {
        return None;
    }
    #[cfg(windows)]
    if let Some(id) = module_file_identity(base, size) {
        return Some(id);
    }
    // SAFETY: guaranteed by the caller for non-zero `base` and `size`.
    let bytes = unsafe { std::slice::from_raw_parts(base as *const u8, size) };
    PeIdentity::from_mapped_bytes(bytes)
}

/// Changes the places of `list` that are in the image called `name`, mapped at `base` with `size`
/// bytes: how many.
///
/// # Safety
/// The image stays mapped, and no thread runs its code yet.
pub unsafe fn apply(name: &str, base: usize, size: usize, list: &str) -> usize {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if list.lines().all(|l| l.trim().is_empty()) {
        return 0;
    }
    // SAFETY: `base..base + size` is the mapped image by caller contract.
    let Some(actual) = (unsafe { loaded_identity(base, size) }) else {
        tracing::warn!(
            image = name,
            "refusing LEONIDA_WRITE_SITES for memory that is not a valid PE32+ image"
        );
        return 0;
    };
    let offsets = match verify_list(name, &actual, list) {
        Ok(offsets) => offsets,
        Err(reason) => {
            tracing::warn!(
                image = name,
                %reason,
                "refusing LEONIDA_WRITE_SITES entries"
            );
            return 0;
        }
    };
    let mut room: Option<(usize, usize)> = None;
    let mut done = 0;
    let mut seen = std::collections::BTreeSet::new();
    for offset in offsets {
        if offset.checked_add(16).is_none_or(|end| end > size) || !seen.insert(offset) {
            continue;
        }
        let at = base + offset;
        if room.is_none() {
            room = crate::console_insn::near(at).map(|place| (place, 0));
        }
        let Some((place, used)) = room.as_mut() else {
            return done;
        };
        // SAFETY: sixteen bytes inside the image; what is not mapped in it is not named.
        let code: [u8; 16] = unsafe { std::ptr::read_unaligned(at as *const _) };
        let to = *place + *used;
        let Some((len, body)) = stub(&code, at, to) else {
            tracing::warn!(image = name, offset = format_args!("{offset:#x}"), "not a write of the kind that can be looked at first");
            continue;
        };
        let Some(jump) = crate::console_insn::jump(at, to) else {
            continue;
        };
        if *used + body.len() > crate::console_insn::STUBS_LEN {
            return done;
        }
        let mut old = 0;
        // SAFETY: our own code memory, which nothing runs yet; then the instruction, whose page is
        // made writable for it and put back, and which nothing runs either.
        unsafe {
            std::ptr::copy_nonoverlapping(body.as_ptr(), to as *mut u8, body.len());
            if VirtualProtect(at as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                continue;
            }
            std::ptr::write_bytes(at as *mut u8, 0x90, len);
            std::ptr::copy_nonoverlapping(jump.as_ptr(), at as *mut u8, jump.len());
            VirtualProtect(at as *const _, len, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, len);
        }
        *used += body.len().next_multiple_of(16);
        done += 1;
    }
    done
}

/// [`apply`] with the file `LEONIDA_WRITE_SITES` names.
///
/// # Safety
/// As [`apply`].
pub unsafe fn apply_asked(name: &str, base: usize, size: usize) {
    let Some(file) = std::env::var_os("LEONIDA_WRITE_SITES") else {
        return;
    };
    let Ok(list) = std::fs::read_to_string(Path::new(&file)) else {
        return;
    };
    // SAFETY: by the caller.
    let places = unsafe { apply(name, base, size, &list) };
    tracing::info!(image = name, places, "writes of the title's that look first (LEONIDA_WRITE_SITES)");
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT_RVA: usize = 0x1000;

    /// Builds both an unmapped PE32+ file image and its mapped in-memory image
    /// (`size_of_image` bytes, `.text` at `TEXT_RVA`).
    fn synthetic_pe_pair(timestamp: u32, size_of_image: u32, code: &[u8]) -> (Vec<u8>, Vec<u8>) {
        const LFANEW: usize = 0x40;
        const OPT_SIZE: usize = 0xf0;
        const RAW_OFFSET: usize = 0x200;
        let raw_size = code.len().max(1).next_multiple_of(0x200);
        let mut file = vec![0u8; RAW_OFFSET + raw_size];
        file[0..2].copy_from_slice(b"MZ");
        file[0x3c..0x40].copy_from_slice(&(LFANEW as u32).to_le_bytes());
        file[LFANEW..LFANEW + 4].copy_from_slice(b"PE\0\0");
        let fh = LFANEW + 4;
        file[fh..fh + 2].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
        file[fh + 2..fh + 4].copy_from_slice(&1u16.to_le_bytes()); // 1 section
        file[fh + 4..fh + 8].copy_from_slice(&timestamp.to_le_bytes());
        file[fh + 16..fh + 18].copy_from_slice(&(OPT_SIZE as u16).to_le_bytes());
        file[fh + 18..fh + 20].copy_from_slice(&0x0022u16.to_le_bytes());
        let opt = fh + 20;
        file[opt..opt + 2].copy_from_slice(&0x020bu16.to_le_bytes()); // PE32+
        file[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
        file[opt + 60..opt + 64].copy_from_slice(&(RAW_OFFSET as u32).to_le_bytes());
        let sec = opt + OPT_SIZE;
        file[sec..sec + 5].copy_from_slice(b".text");
        file[sec + 8..sec + 12].copy_from_slice(&(code.len() as u32).to_le_bytes());
        file[sec + 12..sec + 16].copy_from_slice(&(TEXT_RVA as u32).to_le_bytes());
        file[sec + 16..sec + 20].copy_from_slice(&(raw_size as u32).to_le_bytes());
        file[sec + 20..sec + 24].copy_from_slice(&(RAW_OFFSET as u32).to_le_bytes());
        file[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
        file[RAW_OFFSET..RAW_OFFSET + code.len()].copy_from_slice(code);

        let mut mapped = vec![0u8; size_of_image as usize];
        mapped[..RAW_OFFSET].copy_from_slice(&file[..RAW_OFFSET]);
        mapped[TEXT_RVA..TEXT_RVA + code.len()].copy_from_slice(code);
        (file, mapped)
    }

    fn stamped_list(image: &str, mapped: &[u8], body: &str) -> String {
        let id = PeIdentity::from_mapped_bytes(mapped).expect("valid synthetic PE32+");
        format!("{}\n{body}", id.header_line(image))
    }

    #[test]
    fn what_can_be_looked_at_first() {
        // or byte [r9+9eh], 1
        let (len, rex, modrm, rest, constant) = or_byte(&[0x41, 0x80, 0x89, 0x9e, 0, 0, 0, 1, 0, 0]).unwrap();
        assert_eq!((len, rex, modrm, rest, constant), (8, 0x41, 0x89, &[0x9e, 0, 0, 0][..], 1));
        // or byte [r9+31h], 80h; [rax+rcx*8+5]; [r12+5] (a base of its own)
        assert_eq!(or_byte(&[0x41, 0x80, 0x49, 0x31, 0x80]).unwrap().0, 5);
        assert_eq!(or_byte(&[0x80, 0x4c, 0xc8, 5, 1]).unwrap().0, 5);
        assert_eq!(or_byte(&[0x41, 0x80, 0x4c, 0x24, 5, 1]).unwrap().0, 6);
        // Of the stack, beside the instruction, a register's, another operation.
        assert!(or_byte(&[0x80, 0x4c, 0x24, 5, 1]).is_none());
        assert!(or_byte(&[0x80, 0x0d, 1, 0, 0, 0, 1]).is_none());
        assert!(or_byte(&[0x80, 0xc9, 1]).is_none());
        assert!(or_byte(&[0x80, 0x61, 5, 1, 0]).is_none());
    }

    /// The instruction in code of a test's, changed, run: the byte, the registers and the flags
    /// are what it makes of them unchanged.
    #[test]
    fn a_changed_write_does_what_it_did() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualProtect};
        type F = unsafe extern "system" fn(*mut u8, *mut [u64; 3]);
        for (constant, with) in [(0x80u8, 0x49u8), (1, 0x49), (0x7f, 0x49), (0xff, 0x48), (0x10, 0x49)] {
            // mov rax, rcx ; mov r9, rcx ; mov rcx, 1234h ; xor r10, r10 ; or byte [r9+31h | rax+31h], constant ;
            // pushfq ; pop r10 ; mov [rdx], r10 ; mov [rdx+8], rax ; mov [rdx+16], rcx ; ret
            let mut code = vec![0x48, 0x89, 0xc8, 0x49, 0x89, 0xc9, 0x48, 0xc7, 0xc1, 0x34, 0x12, 0, 0, 0x4d, 0x31, 0xd2];
            let at = TEXT_RVA + code.len();
            if with == 0x49 {
                code.extend([0x41, 0x80, 0x49, 0x31, constant]);
            } else {
                // (With a long address, for the five bytes.)
                code.extend([0x80, 0x88, 0x31, 0, 0, 0, constant]);
            }
            code.extend([0x9c, 0x41, 0x5a, 0x4c, 0x89, 0x12, 0x48, 0x89, 0x42, 0x08, 0x48, 0x89, 0x4a, 0x10, 0xc3]);
            let (_, mapped) = synthetic_pe_pair(0x6500_0001, 0x2000, &code);
            let list = stamped_list(
                "t.dll",
                &mapped,
                &format!("other.dll {at:x}\nT.dll 0x{at:x}\nt.dll {at:x}\nt.dll 1005\nt.dll\n"),
            );
            // SAFETY: fresh memory for code, twice, one of them changed before it runs.
            unsafe {
                let place = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
                assert_ne!(place, 0);
                std::ptr::copy_nonoverlapping(code.as_ptr(), place as *mut u8, code.len());
                let second = place + 0x2000;
                std::ptr::copy_nonoverlapping(mapped.as_ptr(), second as *mut u8, mapped.len());
                let mut old = 0;
                VirtualProtect((second + TEXT_RVA) as *const _, 0x1000, PAGE_EXECUTE_READ, &mut old);
                assert_eq!(apply("t.dll", second, mapped.len(), &list), 1);
                assert_eq!(std::ptr::read((second + at) as *const u8), 0xe9);
                let (plain, changed) = (
                    std::mem::transmute::<usize, F>(place),
                    std::mem::transmute::<usize, F>(second + TEXT_RVA),
                );
                for was in 0..=255u8 {
                    let mut bytes = [[0u8; 0x40]; 2];
                    bytes[0][0x31] = was;
                    bytes[1][0x31] = was;
                    let mut out = [[0u64; 3]; 2];
                    plain(bytes[0].as_mut_ptr(), &mut out[0]);
                    changed(bytes[1].as_mut_ptr(), &mut out[1]);
                    assert_eq!(bytes[0], bytes[1], "{was:x} | {constant:x}");
                    out[0][1] = out[0][1].wrapping_sub(bytes[0].as_ptr() as u64);
                    out[1][1] = out[1][1].wrapping_sub(bytes[1].as_ptr() as u64);
                    // (AF is left as it likes.)
                    out[0][0] &= 0x8c5;
                    out[1][0] &= 0x8c5;
                    assert_eq!(out[0], out[1], "{was:x} | {constant:x}");
                }
            }
        }
    }

    /// Memory a vector store may ask to lie on its boundary.
    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct Memory([u8; 0x80]);

    /// Moves of registers and constants, and vector stores, in code of a test's: changed, they
    /// store what they did, leave registers and flags, and write nothing that is there already.
    #[test]
    fn changed_moves_and_vector_stores_do_what_they_did() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
        };
        // Each stores at r9+40h (r10 is 0): rdx, r13 or a vector register 0, 1, 9.
        let stores: &[(&[u8], usize)] = &[
            (&[0x49, 0x89, 0x51, 0x40], 0),                         // (four bytes: left alone)
            (&[0x4b, 0x89, 0x54, 0xd1, 0x40], 8),                   // mov [r9+r10*8+40h], rdx
            (&[0x43, 0x89, 0x54, 0xd1, 0x40], 4),                   // mov [r9+r10*8+40h], edx
            (&[0x4d, 0x89, 0xa9, 0x40, 0, 0, 0], 8),                // mov [r9+40h], r13
            (&[0x45, 0x89, 0xa9, 0x40, 0, 0, 0], 4),                // mov [r9+40h], r13d
            (&[0x41, 0xc7, 0x41, 0x40, 0x78, 0x56, 0x34, 0x92], 4), // mov dword [r9+40h], 92345678h
            (&[0x49, 0xc7, 0x41, 0x40, 0x78, 0x56, 0x34, 0x92], 8), // mov qword [r9+40h], the same
            (&[0xc4, 0xc1, 0x7a, 0x7f, 0x41, 0x40], 16),            // vmovdqu [r9+40h], xmm0
            (&[0xc4, 0xc1, 0x7a, 0x7f, 0x49, 0x40], 16),            // vmovdqu [r9+40h], xmm1
            (&[0xc4, 0x41, 0x78, 0x29, 0x49, 0x40], 16),            // vmovaps [r9+40h], xmm9
            (&[0xc4, 0x81, 0x78, 0x11, 0x44, 0xd1, 0x40], 16),      // vmovups [r9+r10*8+40h], xmm0
            (&[0xc4, 0xc1, 0x7c, 0x11, 0x41, 0x40], 32),            // vmovups [r9+40h], ymm0
            (&[0xc4, 0xc1, 0x7e, 0x7f, 0x49, 0x40], 32),            // vmovdqu [r9+40h], ymm1
        ];
        type F = unsafe extern "system" fn(*mut u8, u64, *mut u8);
        for &(store, size) in stores {
            let mut code = vec![0x41, 0x55, 0x49, 0x89, 0xc9, 0x4d, 0x31, 0xd2, 0x49, 0x89, 0xd5]; // push r13 ; r9 = rcx ; r10 = 0 ; r13 = rdx
            code.extend([0x48, 0xc7, 0xc1, 0x34, 0x12, 0, 0]); // mov rcx, 1234h
            code.extend([0x48, 0x83, 0xec, 0x40, 0xc5, 0x7a, 0x7f, 0x0c, 0x24]); // sub rsp, 40h ; xmm9 kept
            code.extend([0xc4, 0xc1, 0x7e, 0x6f, 0x00]); // vmovdqu ymm0, [r8]
            code.extend([0xc4, 0xc1, 0x7e, 0x6f, 0x48, 0x20]); // vmovdqu ymm1, [r8+32]
            code.extend([0xc4, 0x41, 0x7a, 0x6f, 0x48, 0x10]); // vmovdqu xmm9, [r8+16]
            code.extend([0x48, 0x39, 0xc0]); // cmp rax, rax
            let at = TEXT_RVA + code.len();
            code.extend(store);
            code.extend([0x9c, 0x41, 0x5b]); // pushfq ; pop r11
            code.extend([0xc5, 0xfe, 0x7f, 0x4c, 0x24, 0x10]); // vmovdqu [rsp+10h], ymm1
            code.extend([0x48, 0x8b, 0x44, 0x24, 0x18, 0x48, 0x03, 0x44, 0x24, 0x28]); // rax = two of its parts
            code.extend([0xc5, 0x7a, 0x6f, 0x0c, 0x24, 0x48, 0x83, 0xc4, 0x40, 0x41, 0x5d]); // xmm9 back ; rsp ; pop r13
            // Flags, rcx and rax behind the source ; vzeroupper ; ret
            code.extend([0x4d, 0x89, 0x58, 0x40, 0x49, 0x89, 0x48, 0x48, 0x49, 0x89, 0x40, 0x50, 0xc5, 0xf8, 0x77, 0xc3]);
            let (_, mapped) = synthetic_pe_pair(0x6500_0002, 0x2000, &code);
            let list = stamped_list("t.dll", &mapped, &format!("t.dll {at:x}"));
            // SAFETY: fresh memory for code, twice, one of them changed before it runs; data of ours.
            unsafe {
                let place = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
                assert_ne!(place, 0);
                let second = place + 0x2000;
                std::ptr::copy_nonoverlapping(code.as_ptr(), place as *mut u8, code.len());
                std::ptr::copy_nonoverlapping(mapped.as_ptr(), second as *mut u8, mapped.len());
                assert_eq!(apply("t.dll", second, mapped.len(), &list), usize::from(size != 0), "{store:x?}");
                if size == 0 {
                    continue;
                }
                let (plain, changed) = (
                    std::mem::transmute::<usize, F>(place),
                    std::mem::transmute::<usize, F>(second + TEXT_RVA),
                );
                let data = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
                for seed in 0..200u64 {
                    let value = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let mut source = [[0u8; 0x60]; 2];
                    for (k, byte) in source[0][..0x40].iter_mut().enumerate() {
                        *byte = (value >> (k % 8 * 8)) as u8 ^ k as u8;
                    }
                    source[1] = source[0];
                    let was = Memory(std::array::from_fn(|k| (seed as usize * 7 + k) as u8));
                    let mut memory = [was; 2];
                    plain(memory[0].0.as_mut_ptr(), value, source[0].as_mut_ptr());
                    changed(memory[1].0.as_mut_ptr(), value, source[1].as_mut_ptr());
                    assert!(memory[0].0 == memory[1].0, "{store:x?}");
                    assert!(memory[0].0[..0x40] == was.0[..0x40] && memory[0].0[0x40 + size..] == was.0[0x40 + size..]);
                    assert_eq!(source[0], source[1], "{store:x?}: registers and flags");
                    // One bit different; and nothing different, in read-only memory.
                    let mut off = memory[0];
                    off.0[0x40 + seed as usize % size] ^= 1 << (seed % 8);
                    changed(off.0.as_mut_ptr(), value, source[1].as_mut_ptr());
                    assert!(off.0 == memory[0].0, "{store:x?}");
                    std::ptr::copy_nonoverlapping(memory[0].0.as_ptr(), data, 0x80);
                    let mut old = 0;
                    VirtualProtect(data.cast(), 4096, PAGE_READONLY, &mut old);
                    changed(data, value, source[1].as_mut_ptr());
                    assert_eq!(source[0], source[1], "{store:x?}: registers and flags, nothing written");
                    VirtualProtect(data.cast(), 4096, PAGE_READWRITE, &mut old);
                }
            }
        }
    }

    /// A byte that would not change is not written.
    #[test]
    fn a_byte_that_stays_is_not_written() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READONLY, VirtualAlloc, VirtualProtect};
        // mov r9, rcx ; or byte [r9+31h], 80h ; ret
        let code = [0x49, 0x89, 0xc9, 0x41, 0x80, 0x49, 0x31, 0x80, 0xc3];
        let at = TEXT_RVA + 3;
        let (_, mapped) = synthetic_pe_pair(0x6500_0003, 0x2000, &code);
        let list = stamped_list("t.dll", &mapped, &format!("t.dll {at:x}"));
        // SAFETY: fresh memory for code and for a byte, which is read-only when the code runs.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            std::ptr::copy_nonoverlapping(mapped.as_ptr(), place as *mut u8, mapped.len());
            assert_eq!(apply("t.dll", place, mapped.len(), &list), 1);
            let data = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            data.add(0x31).write(0x83);
            let mut old = 0;
            VirtualProtect(data.cast(), 4096, PAGE_READONLY, &mut old);
            let f = std::mem::transmute::<usize, unsafe extern "system" fn(*mut u8)>(place + TEXT_RVA);
            f(data);
            assert_eq!(data.add(0x31).read(), 0x83);
        }
    }

    #[test]
    fn file_and_mapped_pe_produce_identical_identity() {
        let code = [0x49, 0x89, 0xc9, 0x41, 0x80, 0x49, 0x31, 0x80, 0xc3];
        let (file, mapped) = synthetic_pe_pair(0x65ab_cdef, 0x2000, &code);
        let from_file = PeIdentity::from_pe_bytes(&file).expect("PE file identity");
        let from_mapped = PeIdentity::from_mapped_bytes(&mapped).expect("mapped PE identity");
        assert_eq!(from_file, from_mapped);
        let line = from_file.header_line("sample.dll");
        assert_eq!(
            PeIdentity::parse_header_line(&line),
            Some(("sample.dll".to_owned(), from_file))
        );
    }

    #[test]
    fn refuses_notes_without_matching_executable_identity() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        let code = [
            0x49, 0x89, 0xc9, 0x41, 0x80, 0x49, 0x31, 0x80, 0xc3, 0x90, 0x90, 0x90, 0x90, 0x90,
            0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        ];
        let at = TEXT_RVA + 3;
        let (_, base_pe) = synthetic_pe_pair(0x6600_1111, 0x2000, &code);
        let (_, wrong_ts_pe) = synthetic_pe_pair(0x6600_1112, 0x2000, &code);
        let (_, wrong_size_pe) = synthetic_pe_pair(0x6600_1111, 0x3000, &code);
        let mut altered_code = code;
        altered_code[7] ^= 0x01;
        let (_, wrong_text_pe) = synthetic_pe_pair(0x6600_1111, 0x2000, &altered_code);

        let valid_header = PeIdentity::from_mapped_bytes(&base_pe)
            .unwrap()
            .header_line("t.dll");
        let wrong_ts_header = PeIdentity::from_mapped_bytes(&wrong_ts_pe)
            .unwrap()
            .header_line("t.dll");

        let rejected_cases = [
            // Legacy notes without a PE identity header.
            format!("t.dll {at:x}\n"),
            // Site precedes its header.
            format!("t.dll {at:x}\n{valid_header}\n"),
            // Malformed header line.
            format!("# leonida-write-sites v1 t.dll timestamp=bad\nt.dll {at:x}\n"),
            // Mismatched TimeDateStamp.
            stamped_list("t.dll", &wrong_ts_pe, &format!("t.dll {at:x}\n")),
            // Mismatched SizeOfImage.
            stamped_list("t.dll", &wrong_size_pe, &format!("t.dll {at:x}\n")),
            // Mismatched .text section digest.
            stamped_list("t.dll", &wrong_text_pe, &format!("t.dll {at:x}\n")),
            // Conflicting concatenated headers for the same image.
            format!("{valid_header}\nt.dll {at:x}\n{wrong_ts_header}\nt.dll {at:x}\n"),
            // Notes recorded for a different image only.
            stamped_list("other.dll", &base_pe, &format!("other.dll {at:x}\n")),
        ];

        // SAFETY: allocates private test memory holding a synthetic mapped PE32+ image.
        unsafe {
            let buf = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            assert_ne!(buf, 0);
            for (idx, bad_list) in rejected_cases.iter().enumerate() {
                std::ptr::copy_nonoverlapping(base_pe.as_ptr(), buf as *mut u8, base_pe.len());
                assert_eq!(
                    apply("t.dll", buf, base_pe.len(), bad_list),
                    0,
                    "case {idx} must be refused"
                );
                assert_eq!(
                    std::ptr::read((buf + at) as *const u8),
                    0x41,
                    "case {idx} must leave instruction bytes untouched"
                );
            }

            // Non-PE raw memory is also refused even with a valid-looking header.
            let raw = buf + 0x4000;
            std::ptr::copy_nonoverlapping(code.as_ptr(), raw as *mut u8, code.len());
            assert_eq!(
                apply("t.dll", raw, 0x1000, &format!("{valid_header}\nt.dll 3\n")),
                0
            );
            assert_eq!(std::ptr::read((raw + 3) as *const u8), 0x41);

            // Exact matching PE identity skips overflowing offsets cleanly and rewrites valid ones.
            std::ptr::copy_nonoverlapping(base_pe.as_ptr(), buf as *mut u8, base_pe.len());
            let good_list = format!("{valid_header}\nt.dll fffffffffffffff8\nt.dll {at:x}\n");
            assert_eq!(apply("t.dll", buf, base_pe.len(), &good_list), 1);
            assert_eq!(std::ptr::read((buf + at) as *const u8), 0xe9);
        }
    }

    #[test]
    fn record_site_stamps_header_deduplicates_and_replaces_stale_notes() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("write-sites.txt");

        let code_v1 = [
            0x49, 0x89, 0xc9, 0x41, 0x80, 0x49, 0x31, 0x80, 0x41, 0x80, 0x49, 0x32, 0x01, 0xc3,
            0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        ];
        let mut code_v2 = code_v1;
        code_v2[7] = 0x40;
        let (_, pe_v1) = synthetic_pe_pair(0x6700_0001, 0x2000, &code_v1);
        let (_, pe_v2) = synthetic_pe_pair(0x6700_0002, 0x2000, &code_v2);
        let (_, pe_other) = synthetic_pe_pair(0x6700_0099, 0x2000, &code_v1);
        let id_v1 = PeIdentity::from_mapped_bytes(&pe_v1).unwrap();
        let id_v2 = PeIdentity::from_mapped_bytes(&pe_v2).unwrap();
        let id_other = PeIdentity::from_mapped_bytes(&pe_other).unwrap();

        let at_a = TEXT_RVA + 3;
        let at_b = TEXT_RVA + 8;

        // Start with legacy unheadered notes: refused on load, then replaced cleanly on record.
        std::fs::write(&path, format!("t.dll {at_b:x}\n")).unwrap();
        assert!(record_site(&path, "t.dll", &id_v1, at_a).unwrap());
        assert!(!record_site(&path, "t.dll", &id_v1, at_a).unwrap());
        assert!(record_site(&path, "helper.dll", &id_other, at_a).unwrap());

        let saved_v1 = std::fs::read_to_string(&path).unwrap();
        assert!(!saved_v1.contains(&format!("t.dll {at_b:x}")));

        // SAFETY: allocates private test memory for synthetic PE images.
        unsafe {
            let buf = VirtualAlloc(
                std::ptr::null(),
                0x10000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            ) as usize;
            assert_ne!(buf, 0);

            std::ptr::copy_nonoverlapping(pe_v1.as_ptr(), buf as *mut u8, pe_v1.len());
            assert_eq!(apply("t.dll", buf, pe_v1.len(), &saved_v1), 1);
            assert_eq!(std::ptr::read((buf + at_a) as *const u8), 0xe9);

            // Upgraded executable (pe_v2) refuses the v1 notes.
            std::ptr::copy_nonoverlapping(pe_v2.as_ptr(), buf as *mut u8, pe_v2.len());
            assert_eq!(apply("t.dll", buf, pe_v2.len(), &saved_v1), 0);
            assert_eq!(std::ptr::read((buf + at_a) as *const u8), 0x41);

            // Recording on the fresh run replaces stale t.dll notes while keeping helper.dll.
            assert!(record_site(&path, "t.dll", &id_v2, at_b).unwrap());
            let saved_v2 = std::fs::read_to_string(&path).unwrap();
            assert!(!saved_v2.contains(&format!("t.dll {at_a:x}")));

            std::ptr::copy_nonoverlapping(pe_v2.as_ptr(), buf as *mut u8, pe_v2.len());
            assert_eq!(apply("t.dll", buf, pe_v2.len(), &saved_v2), 1);
            assert_eq!(std::ptr::read((buf + at_a) as *const u8), 0x41);
            assert_eq!(std::ptr::read((buf + at_b) as *const u8), 0xe9);

            std::ptr::copy_nonoverlapping(pe_other.as_ptr(), buf as *mut u8, pe_other.len());
            assert_eq!(apply("helper.dll", buf, pe_other.len(), &saved_v2), 1);
        }
    }

    #[test]
    fn loaded_os_module_uses_backing_pe_identity_across_in_memory_hooks() {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Foundation::FreeLibrary;
        use windows_sys::Win32::System::LibraryLoader::LoadLibraryExW;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};

        let code = [
            0x90, 0x90, 0x90, 0x41, 0x80, 0x49, 0x31, 0x80, 0xc3, 0x90, 0x90, 0x90, 0x90, 0x90,
            0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        ];
        let (mut dll_bytes, _) = synthetic_pe_pair(0x6800_1234, 0x2000, &code);
        let fh = 0x44;
        dll_bytes[fh + 18..fh + 20].copy_from_slice(&0x2022u16.to_le_bytes()); // EXECUTABLE | DLL
        let opt = fh + 20;
        dll_bytes[opt + 24..opt + 32].copy_from_slice(&0x0000_0001_8000_0000u64.to_le_bytes());
        dll_bytes[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
        dll_bytes[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes()); // FileAlignment
        dll_bytes[opt + 40..opt + 42].copy_from_slice(&6u16.to_le_bytes());
        dll_bytes[opt + 48..opt + 50].copy_from_slice(&6u16.to_le_bytes());
        dll_bytes[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // WINDOWS_CUI
        dll_bytes[opt + 70..opt + 72].copy_from_slice(&0x0160u16.to_le_bytes()); // ASLR + NX
        dll_bytes[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

        let id = PeIdentity::from_pe_bytes(&dll_bytes).expect("valid DLL PE32+");
        let dir = tempfile::tempdir().unwrap();
        let dll_path = dir.path().join("probe-sites.dll");
        std::fs::write(&dll_path, &dll_bytes).unwrap();
        let wide: Vec<u16> = dll_path.as_os_str().encode_wide().chain(Some(0)).collect();

        // SAFETY: loads a pure-code DLL with no entry point (`AddressOfEntryPoint == 0`).
        unsafe {
            let module = LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0);
            assert!(!module.is_null(), "LoadLibraryExW failed: {}", std::io::Error::last_os_error());
            let base = module as usize;

            // Simulate pre-apply loader patches (`tls::redirect` / `hooks`) mutating `.text` in memory.
            let mut old = 0;
            assert_ne!(
                VirtualProtect((base + TEXT_RVA) as *const _, 16, PAGE_EXECUTE_READWRITE, &mut old),
                0
            );
            std::ptr::write((base + TEXT_RVA) as *mut u8, 0xcc);
            VirtualProtect((base + TEXT_RVA) as *const _, 16, old, &mut old);

            let stale = PeIdentity {
                timestamp: id.timestamp ^ 1,
                ..id
            };
            let at = TEXT_RVA + 3;
            let bad = format!("{}\nprobe-sites.dll {at:x}\n", stale.header_line("probe-sites.dll"));
            assert_eq!(apply("probe-sites.dll", base, 0x2000, &bad), 0);
            assert_eq!(std::ptr::read((base + at) as *const u8), 0x41);

            let good = format!("{}\nprobe-sites.dll {at:x}\n", id.header_line("probe-sites.dll"));
            assert_eq!(apply("probe-sites.dll", base, 0x2000, &good), 1);
            assert_eq!(std::ptr::read((base + at) as *const u8), 0xe9);

            FreeLibrary(module);
        }
    }
}

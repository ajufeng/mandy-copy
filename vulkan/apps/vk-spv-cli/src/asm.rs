//! Assembly listing directive parser (`tests/semantic/` format), cached `llvm-mc` assembler,
//! ELF64 `.text` extractor, `; encoding: [0x..]` raw splicer, and base64/hex helpers.

use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};

use thiserror::Error;
use vk_rdna_decode::{
    ComponentType, ShaderStage as DecodeStage, SignatureElement, WaveSize as DecodeWave,
};
use vk_spv_ir::{ShaderStage, WaveSize};

/// Errors produced while parsing directives or assembling `.s` listings.
#[derive(Debug, Error)]
pub enum AsmError {
    #[error("invalid directive `{line}`: {detail}")]
    BadDirective { line: String, detail: String },
    #[error("failed to spawn llvm-mc: {0}")]
    SpawnFailed(#[from] std::io::Error),
    #[error("llvm-mc assembly failed: {0}")]
    AssembleFailed(String),
    #[error("ELF object missing .text section")]
    MissingTextSection,
    #[error("truncated ELF object: {0}")]
    TruncatedElf(&'static str),
}

/// Parsed directives and normalized assembly body extracted from a `.s` / `.asm` listing.
#[derive(Clone, Debug)]
pub struct ParsedListing {
    pub stage: Option<ShaderStage>,
    pub wave_size: Option<WaveSize>,
    pub group: Option<[u32; 3]>,
    pub rsrc2: Option<u32>,
    pub lds_bytes: Option<u32>,
    pub db_shader_control: Option<u32>,
    pub spi_ps_input_addr: Option<u32>,
    pub mattr: Vec<String>,
    pub osg1: Vec<SignatureElement>,
    pub isg1: Vec<SignatureElement>,
    /// Unified single-pass assembly body (any `; encoding: [0x..]` overrides are lowered to
    /// inline `.byte ...` directives so branch labels across `; encoding:` lines resolve cleanly).
    pub asm_text: String,
    pub diagnostics: Vec<String>,
}

/// Formats raw instruction bytes as an inline `.byte 0x.., ...` MC directive.
fn format_dot_byte(bytes: &[u8]) -> String {
    let mut s = String::from(".byte ");
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("0x{b:02x}"));
    }
    s
}

/// Extracts an optional leading assembler label (`label:` / `.L_foo:`) from the prefix before `;`.
fn extract_leading_label(prefix: &str) -> Option<&str> {
    let p = prefix.trim();
    let colon = p.find(':')?;
    let name = &p[..colon];
    if !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$'))
    {
        Some(&p[..=colon])
    } else {
        None
    }
}

/// Parses `tests/semantic/` directives (`; stage:`, `; group:`, `; rsrc2:`, `; mattr:`, `; lds:`,
/// `; db_shader_control:`, `; spi_ps_input_addr:`, `; osg1:`, `; isg1:`, `; encoding:`) from text.
pub fn parse_listing(src: &str) -> Result<ParsedListing, AsmError> {
    let mut out = ParsedListing {
        stage: None,
        wave_size: None,
        group: None,
        rsrc2: None,
        lds_bytes: None,
        db_shader_control: None,
        spi_ps_input_addr: None,
        mattr: Vec::new(),
        osg1: Vec::new(),
        isg1: Vec::new(),
        asm_text: String::new(),
        diagnostics: Vec::new(),
    };

    let mut asm_lines: Vec<String> = Vec::new();

    for raw_line in src.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Check inline `; encoding: [0x.., ...]` on an instruction line OR standalone line.
        // Emit `.byte ...` inline in the same `llvm-mc` pass (preserving any leading label) so
        // branches crossing `; encoding:` resolve without undefined-label errors.
        if let Some(enc_pos) = find_encoding_comment(trimmed) {
            let bytes = parse_encoding_bytes(&trimmed[enc_pos..], trimmed)?;
            if let Some(semi) = trimmed.find(';')
                && let Some(lbl) = extract_leading_label(&trimmed[..semi])
            {
                asm_lines.push(lbl.to_string());
            }
            if !bytes.is_empty() {
                asm_lines.push(format_dot_byte(&bytes));
            }
            continue;
        }

        if let Some(comment) = trimmed.strip_prefix(';') {
            let c = comment.trim();
            if let Some((key, val)) = c.split_once(':') {
                let key_lc = key.trim().to_ascii_lowercase();
                let val_t = val.trim();
                match key_lc.as_str() {
                    "stage" => {
                        out.stage = Some(parse_stage_str(val_t).ok_or_else(|| {
                            AsmError::BadDirective {
                                line: trimmed.to_string(),
                                detail: format!("unknown stage `{val_t}`"),
                            }
                        })?);
                    }
                    "group" => {
                        out.group = Some(parse_group(val_t, trimmed)?);
                    }
                    "rsrc2" => {
                        let v = parse_u32_auto(val_t, trimmed)?;
                        out.rsrc2 = Some(v);
                        if out.lds_bytes.is_none() {
                            let lds_blocks = (v >> 15) & 0x1FF;
                            if lds_blocks > 0 {
                                out.lds_bytes = Some(lds_blocks * 512);
                            }
                        }
                    }
                    "lds" => {
                        out.lds_bytes = Some(parse_u32_auto(val_t, trimmed)?);
                    }
                    "db_shader_control" => {
                        out.db_shader_control = Some(parse_u32_auto(val_t, trimmed)?);
                    }
                    "spi_ps_input_addr" => {
                        out.spi_ps_input_addr = Some(parse_u32_auto(val_t, trimmed)?);
                    }
                    "mattr" => {
                        for tok in val_t.split([',', ' ', '\t']).filter(|s| !s.is_empty()) {
                            let lower = tok.to_ascii_lowercase();
                            if lower == "+wavefrontsize64"
                                || lower == "wavefrontsize64"
                                || lower == "-wavefrontsize32"
                            {
                                out.wave_size = Some(WaveSize::Wave64);
                            } else if lower == "+wavefrontsize32"
                                || lower == "wavefrontsize32"
                                || lower == "-wavefrontsize64"
                            {
                                out.wave_size = Some(WaveSize::Wave32);
                            }
                            out.mattr.push(tok.to_string());
                        }
                    }
                    "osg1" => {
                        parse_sig_list(val_t, &mut out.osg1, true, trimmed)?;
                    }
                    "isg1" => {
                        parse_sig_list(val_t, &mut out.isg1, false, trimmed)?;
                    }
                    "encoding" => {
                        let bytes = parse_encoding_bytes(val_t, trimmed)?;
                        if !bytes.is_empty() {
                            asm_lines.push(format_dot_byte(&bytes));
                        }
                    }
                    _ => {}
                }
            }
            continue;
        }

        // Strip trailing non-encoding comment from instruction line.
        let code_part = match trimmed.find(';') {
            Some(i) => trimmed[..i].trim(),
            None => trimmed,
        };
        if !code_part.is_empty() {
            asm_lines.push(normalize_asm_instruction(code_part));
        }
    }

    if !asm_lines.is_empty() {
        out.asm_text = asm_lines.join("\n") + "\n";
    }
    Ok(out)
}

/// Splits an optional leading label (`label: rest`) only when followed by whitespace or EOL.
fn split_leading_label(line: &str) -> (Option<&str>, &str) {
    if let Some(lbl) = extract_leading_label(line) {
        let rest = &line.trim()[lbl.len()..];
        if rest.is_empty() || rest.starts_with(|c: char| c.is_ascii_whitespace()) {
            return (Some(lbl), rest.trim());
        }
    }
    (None, line.trim())
}

/// Desugars text-only RDNA2 assembly shorthands that have no distinct GFX10 hardware opcode
/// (currently `v_dot4c_u32_u8[_e32|_e64] vdst, src0, src1 [mods]` -> `v_dot4_u32_u8 vdst, src0, src1, vdst [mods]`).
fn normalize_asm_instruction(line: &str) -> String {
    let (lbl, inst) = split_leading_label(line);
    let Some(first_ws) = inst.find(|c: char| c.is_ascii_whitespace()) else {
        return line.to_string();
    };
    let op = &inst[..first_ws];
    if !matches!(
        op.to_ascii_lowercase().as_str(),
        "v_dot4c_u32_u8" | "v_dot4c_u32_u8_e32" | "v_dot4c_u32_u8_e64"
    ) {
        return line.to_string();
    }
    let operands = inst[first_ws..].trim();
    let parts: Vec<&str> = operands.splitn(3, ',').map(str::trim).collect();
    if parts.len() != 3 || parts.iter().any(|p| p.is_empty()) {
        return line.to_string();
    }
    let (dst, src0) = (parts[0], parts[1]);
    let (src1, mods) = match parts[2].find(|c: char| c.is_ascii_whitespace()) {
        Some(idx) => (parts[2][..idx].trim(), parts[2][idx..].trim()),
        None => (parts[2], ""),
    };
    if src1.contains(',') {
        return line.to_string();
    }
    let rewritten = if mods.is_empty() {
        format!("v_dot4_u32_u8 {dst}, {src0}, {src1}, {dst}")
    } else {
        format!("v_dot4_u32_u8 {dst}, {src0}, {src1}, {dst} {mods}")
    };
    match lbl {
        Some(l) => format!("{l} {rewritten}"),
        None => rewritten,
    }
}

fn find_encoding_comment(line: &str) -> Option<usize> {
    let idx = line.find(';')?;
    let after = line[idx + 1..].trim_start();
    if after.len() >= 9 && after[..9].eq_ignore_ascii_case("encoding:") {
        Some(idx + 1 + (line[idx + 1..].len() - after.len()) + 9)
    } else {
        None
    }
}

fn parse_encoding_bytes(spec: &str, line: &str) -> Result<Vec<u8>, AsmError> {
    let inner = spec
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    let mut bytes = Vec::new();
    for tok in inner.split([',', ' ', '\t']).filter(|s| !s.is_empty()) {
        let hex = tok
            .strip_prefix("0x")
            .or_else(|| tok.strip_prefix("0X"))
            .unwrap_or(tok);
        let b = u8::from_str_radix(hex, 16).map_err(|_| AsmError::BadDirective {
            line: line.to_string(),
            detail: format!("invalid hex byte `{tok}`"),
        })?;
        bytes.push(b);
    }
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(AsmError::BadDirective {
            line: line.to_string(),
            detail: format!("encoding length {} must be non-empty multiple of 4", bytes.len()),
        });
    }
    Ok(bytes)
}

pub fn parse_stage_str(s: &str) -> Option<ShaderStage> {
    match s.trim().to_ascii_lowercase().as_str() {
        "cs" | "compute" => Some(ShaderStage::Compute),
        "ps" | "fs" | "fragment" | "pixel" => Some(ShaderStage::Fragment),
        "vs" | "vertex" => Some(ShaderStage::Vertex),
        "gs" | "geometry" => Some(ShaderStage::Geometry),
        "ms" | "mesh" => Some(ShaderStage::Mesh),
        _ => None,
    }
}

pub fn to_decode_stage(stage: ShaderStage) -> DecodeStage {
    match stage {
        ShaderStage::Compute => DecodeStage::Cs,
        ShaderStage::Fragment => DecodeStage::Ps,
        ShaderStage::Vertex => DecodeStage::Vs,
        ShaderStage::Geometry => DecodeStage::Gs,
        ShaderStage::Mesh => DecodeStage::Ms,
    }
}

pub fn to_decode_wave(wave: WaveSize) -> DecodeWave {
    match wave {
        WaveSize::Wave32 => DecodeWave::Wave32,
        WaveSize::Wave64 => DecodeWave::Wave64,
    }
}

fn parse_u32_auto(s: &str, line: &str) -> Result<u32, AsmError> {
    let t = s.trim();
    let parsed = if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(h, 16)
    } else {
        t.parse::<u32>()
    };
    parsed.map_err(|_| AsmError::BadDirective {
        line: line.to_string(),
        detail: format!("invalid u32 `{t}`"),
    })
}

fn parse_group(s: &str, line: &str) -> Result<[u32; 3], AsmError> {
    let parts: Vec<&str> = s
        .split([',', 'x', 'X', ' ', '\t'])
        .filter(|p| !p.is_empty())
        .collect();
    if parts.is_empty() || parts.len() > 3 {
        return Err(AsmError::BadDirective {
            line: line.to_string(),
            detail: format!("expected 1..3 group dimensions, got `{s}`"),
        });
    }
    let mut g = [1u32; 3];
    for (i, p) in parts.iter().enumerate() {
        g[i] = parse_u32_auto(p, line)?;
    }
    Ok(g)
}

/// Parses `; osg1:` or `; isg1:` entries of the form `SEMANTIC[IDX]:type[:mask[:reg]]` separated by `,`.
fn parse_sig_list(
    val: &str,
    out: &mut Vec<SignatureElement>,
    is_osg1: bool,
    line: &str,
) -> Result<(), AsmError> {
    for raw_item in val.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let parts: Vec<&str> = raw_item.split(':').map(str::trim).collect();
        if parts.is_empty() {
            continue;
        }
        let head = parts[0];
        let (semantic, sem_idx, sysv) = parse_semantic_head(head, is_osg1);
        let ctype = match parts.get(1).map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("uint") | Some("u32") => ComponentType::Uint,
            Some("sint") | Some("i32") | Some("int") => ComponentType::Sint,
            Some("float") | Some("f32") | None => ComponentType::Float,
            Some(other) => {
                return Err(AsmError::BadDirective {
                    line: line.to_string(),
                    detail: format!("unknown component type `{other}`"),
                });
            }
        };
        let mask = match parts.get(2) {
            Some(m) => parse_mask(m, line)?,
            None => 0xF,
        };
        let reg = match parts.get(3) {
            Some(r) => parse_u32_auto(r, line)?,
            None => out.len() as u32,
        };
        out.push(SignatureElement {
            stream: 0,
            semantic,
            semantic_index: sem_idx,
            system_value: sysv,
            component_type: ctype,
            register: reg,
            mask,
            rw_mask: mask,
        });
    }
    Ok(())
}

fn parse_semantic_head(head: &str, is_osg1: bool) -> (String, u32, u32) {
    if let Ok(idx) = head.parse::<u32>() {
        if is_osg1 {
            return ("SV_Target".to_string(), idx, 64);
        }
        return ("TEXCOORD".to_string(), idx, 0);
    }
    let split_at = head
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |i| i + 1);
    let name = head[..split_at].to_string();
    let idx = head[split_at..].parse::<u32>().unwrap_or(0);
    let upper = name.to_ascii_uppercase();
    let sysv = if upper == "SV_TARGET" {
        64
    } else if upper == "SV_POSITION" {
        1
    } else {
        0
    };
    (name, idx, sysv)
}

fn parse_mask(m: &str, line: &str) -> Result<u8, AsmError> {
    if let Ok(v) = parse_u32_auto(m, line) {
        return Ok((v & 0xF) as u8);
    }
    let mut bits = 0u8;
    for ch in m.to_ascii_lowercase().chars() {
        match ch {
            'x' | 'r' => bits |= 1,
            'y' | 'g' => bits |= 2,
            'z' | 'b' => bits |= 4,
            'w' | 'a' => bits |= 8,
            _ => {
                return Err(AsmError::BadDirective {
                    line: line.to_string(),
                    detail: format!("invalid channel mask `{m}`"),
                });
            }
        }
    }
    Ok(bits)
}

/// Default RDNA2 dot-product `llvm-mc` feature flags enabled alongside `-mcpu=gfx1013` so
/// GFX10.3 dot-product instructions assemble while preserving GFX10.1/gfx1013 legacy encodings.
const DEFAULT_DOT_MATTRS: &[&str] = &[
    "+dot1-insts", "+dot2-insts", "+dot5-insts", "+dot6-insts", "+dot7-insts", "+dot10-insts",
];

fn resolve_llvm_mc() -> String {
    std::env::var("LLVM_MC")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "llvm-mc".to_string())
}

/// Parses a 3-element VOP3P modifier list `[b0,b1,b2]` (each `0` or `1`) into a 3-bit mask.
fn parse_vop3p_bit3(raw: &str, line: &str) -> Result<u8, AsmError> {
    let toks: Vec<&str> = raw
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if toks.len() != 3 {
        return Err(AsmError::BadDirective {
            line: line.to_string(),
            detail: format!("expected 3 bits in `{raw}`"),
        });
    }
    let mut bits = 0u8;
    for (i, &tok) in toks.iter().enumerate() {
        match tok {
            "0" => {}
            "1" => bits |= 1u8 << i,
            _ => {
                return Err(AsmError::BadDirective {
                    line: line.to_string(),
                    detail: format!("invalid bit `{tok}` in `{raw}`"),
                });
            }
        }
    }
    Ok(bits)
}

/// Strips explicit `op_sel:[...]` / `op_sel_hi:[...]` modifiers from `v_dot4_{i32_i8,u32_u8}`
/// (LLVM's AMDGPU parser rejects them in text syntax despite VOP3P hardware support).
fn extract_dot4_opsel(inst: &str) -> Result<Option<(String, u8, u8)>, AsmError> {
    let Some(first_ws) = inst.find(|c: char| c.is_ascii_whitespace()) else {
        return Ok(None);
    };
    let op = inst[..first_ws].to_ascii_lowercase();
    if !matches!(
        op.as_str(),
        "v_dot4_i32_i8" | "v_dot4_i32_i8_e64" | "v_dot4_u32_u8" | "v_dot4_u32_u8_e64"
    ) {
        return Ok(None);
    }
    let lower = inst.to_ascii_lowercase();
    if !lower.contains("op_sel:") && !lower.contains("op_sel_hi:") {
        return Ok(None);
    }
    let (mut op_sel, mut op_sel_hi) = (0b000u8, 0b111u8);
    let mut stripped = String::with_capacity(inst.len());
    let mut pos = 0usize;
    while pos < inst.len() {
        let rem_lc = &lower[pos..];
        let matched = if rem_lc.starts_with("op_sel_hi:") {
            Some((true, "op_sel_hi:".len()))
        } else if rem_lc.starts_with("op_sel:") {
            Some((false, "op_sel:".len()))
        } else {
            None
        };
        if let Some((is_hi, key_len)) = matched {
            let val_start = pos + key_len;
            let Some(rel_close) = inst[val_start..].find(']') else {
                return Err(AsmError::BadDirective {
                    line: inst.to_string(),
                    detail: "unterminated op_sel bracket".to_string(),
                });
            };
            let val_end = val_start + rel_close + 1;
            let bits = parse_vop3p_bit3(&inst[val_start..val_end], inst)?;
            if is_hi { op_sel_hi = bits; } else { op_sel = bits; }
            pos = val_end;
            continue;
        }
        let ch = inst[pos..].chars().next().unwrap();
        stripped.push(ch);
        pos += ch.len_utf8();
    }
    Ok(Some((stripped.trim().to_string(), op_sel, op_sel_hi)))
}

/// Patches VOP3P `op_sel` (`w0[13:11]`) and `op_sel_hi` (`w1[28:27]` + `w0[14]`) bits into an
/// assembled 8-byte (or 12-byte with literal) RDNA2 VOP3P instruction.
fn patch_vop3p_opsel_bytes(bytes: &mut [u8], op_sel: u8, op_sel_hi: u8) -> Result<(), AsmError> {
    if bytes.len() != 8 && bytes.len() != 12 {
        return Err(AsmError::AssembleFailed(format!(
            "expected 8- or 12-byte VOP3P encoding for v_dot4 op_sel patch, got {} bytes",
            bytes.len()
        )));
    }
    let w0 = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if (w0 >> 23) != 0x198 {
        return Err(AsmError::AssembleFailed(format!(
            "unexpected non-VOP3P word0 0x{w0:08x} for v_dot4 op_sel patch"
        )));
    }
    let op_sel_bits = u32::from(op_sel & 0x7);
    let op_sel_hi_01 = u32::from(op_sel_hi & 0x3);
    let op_sel_hi_2 = u32::from((op_sel_hi >> 2) & 0x1);
    let patched_w0 = (w0 & !((0x7 << 11) | (0x1 << 14))) | (op_sel_bits << 11) | (op_sel_hi_2 << 14);
    let patched_w1 = (w1 & !(0x3 << 27)) | (op_sel_hi_01 << 27);
    bytes[0..4].copy_from_slice(&patched_w0.to_le_bytes());
    bytes[4..8].copy_from_slice(&patched_w1.to_le_bytes());
    Ok(())
}

/// Cached `llvm-mc` assembler for RDNA2 (`gfx1013` + dot-product mattrs) listings.
#[derive(Default)]
pub struct CachedAssembler {
    cache: HashMap<(String, String), Vec<u8>>,
}

impl CachedAssembler {
    /// Assembles all segments of `listing` (using `wave` if no `mattr` overrides wavefront size).
    pub fn assemble_listing(
        &mut self,
        listing: &ParsedListing,
        wave: WaveSize,
    ) -> Result<Vec<u8>, AsmError> {
        let mut mattr_parts = listing.mattr.clone();
        if !mattr_parts
            .iter()
            .any(|m| m.to_ascii_lowercase().contains("wavefrontsize"))
        {
            mattr_parts.push(match wave {
                WaveSize::Wave32 => "+wavefrontsize32".to_string(),
                WaveSize::Wave64 => "+wavefrontsize64".to_string(),
            });
        }
        for &feat in DEFAULT_DOT_MATTRS {
            let bare = feat.trim_start_matches(['+', '-']);
            if !mattr_parts
                .iter()
                .any(|m| m.trim_start_matches(['+', '-']).eq_ignore_ascii_case(bare))
            {
                mattr_parts.push(feat.to_string());
            }
        }
        if listing.asm_text.is_empty() {
            return Ok(Vec::new());
        }
        let mattr_str = mattr_parts.join(",");
        let effective_asm = self.lower_dot4_opsel_lines(&listing.asm_text, &mattr_str)?;
        self.assemble_text(&effective_asm, &mattr_str)
    }

    /// Lowers any `v_dot4_{i32_i8,u32_u8}` lines with explicit `op_sel`/`op_sel_hi` into patched
    /// inline `.byte` directives so single-pass assembly resolves labels across them cleanly.
    fn lower_dot4_opsel_lines(&mut self, text: &str, mattr: &str) -> Result<String, AsmError> {
        if !text.to_ascii_lowercase().contains("v_dot4_") {
            return Ok(text.to_string());
        }
        let mut out_lines: Vec<String> = Vec::new();
        let mut modified = false;
        for line in text.lines() {
            let (lbl, inst) = split_leading_label(line);
            if let Some((stripped, op_sel, op_sel_hi)) = extract_dot4_opsel(inst)? {
                let mut raw = self.assemble_text(&format!("{stripped}\n"), mattr)?;
                patch_vop3p_opsel_bytes(&mut raw, op_sel, op_sel_hi)?;
                if let Some(l) = lbl {
                    out_lines.push(l.to_string());
                }
                out_lines.push(format_dot_byte(&raw));
                modified = true;
            } else {
                out_lines.push(line.to_string());
            }
        }
        if !modified {
            return Ok(text.to_string());
        }
        Ok(out_lines.join("\n") + "\n")
    }

    /// Assembles raw text with `llvm-mc -mcpu=gfx1013 -filetype=obj` and caches by `(mattr, text)`.
    pub fn assemble_text(&mut self, text: &str, mattr: &str) -> Result<Vec<u8>, AsmError> {
        let key = (mattr.to_string(), text.to_string());
        if let Some(hit) = self.cache.get(&key) {
            return Ok(hit.clone());
        }
        let mut child = Command::new(resolve_llvm_mc())
            .args([
                "-triple=amdgcn",
                "-mcpu=gfx1013",
                &format!("-mattr={mattr}"),
                "-filetype=obj",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        // Feed stdin on a scoped writer thread while draining stdout/stderr concurrently so large
        // (> 64 KiB) listings can never deadlock on pipe buffer exhaustion.
        let stdin_pipe = child.stdin.take();
        let (write_res, out) = std::thread::scope(|s| {
            let writer = s.spawn(move || -> std::io::Result<()> {
                if let Some(mut stdin) = stdin_pipe {
                    stdin.write_all(text.as_bytes())?;
                }
                Ok(())
            });
            let out = child.wait_with_output();
            let wr = writer
                .join()
                .unwrap_or_else(|_| Err(std::io::Error::other("stdin writer panicked")));
            (wr, out)
        });
        let out = out?;
        if !out.status.success() {
            return Err(AsmError::AssembleFailed(
                String::from_utf8_lossy(&out.stderr).trim().to_string(),
            ));
        }
        write_res?;
        let bytes = extract_elf64_text(&out.stdout)?;
        self.cache.insert(key, bytes.clone());
        Ok(bytes)
    }
}

/// Extracts the `.text` section bytes from a 64-bit little-endian ELF relocatable object.
pub fn extract_elf64_text(obj: &[u8]) -> Result<Vec<u8>, AsmError> {
    if obj.len() < 64 || &obj[0..4] != b"\x7fELF" {
        return Err(AsmError::TruncatedElf("ELF64 header"));
    }
    let shoff = usize::try_from(u64::from_le_bytes(obj[40..48].try_into().unwrap()))
        .map_err(|_| AsmError::TruncatedElf("shoff overflow"))?;
    let shentsize = usize::from(u16::from_le_bytes(obj[58..60].try_into().unwrap()));
    let shnum = usize::from(u16::from_le_bytes(obj[60..62].try_into().unwrap()));
    let shstrndx = usize::from(u16::from_le_bytes(obj[62..64].try_into().unwrap()));
    if shentsize < 40 || shstrndx >= shnum {
        return Err(AsmError::TruncatedElf("section header size/index"));
    }
    let sh_table_bytes = shnum
        .checked_mul(shentsize)
        .ok_or(AsmError::TruncatedElf("section header table overflow"))?;
    let sh_table_end = shoff
        .checked_add(sh_table_bytes)
        .ok_or(AsmError::TruncatedElf("section header table end overflow"))?;
    if sh_table_end > obj.len() {
        return Err(AsmError::TruncatedElf("section header table"));
    }

    let read_u64 = |off: usize, ctx: &'static str| -> Result<usize, AsmError> {
        usize::try_from(u64::from_le_bytes(obj[off..off + 8].try_into().unwrap()))
            .map_err(|_| AsmError::TruncatedElf(ctx))
    };
    let str_hdr = shoff + shstrndx * shentsize;
    let str_off = read_u64(str_hdr + 24, "shstrtab offset overflow")?;
    let str_sz = read_u64(str_hdr + 32, "shstrtab size overflow")?;
    let str_end = str_off
        .checked_add(str_sz)
        .ok_or(AsmError::TruncatedElf("shstrtab end overflow"))?;
    if str_end > obj.len() {
        return Err(AsmError::TruncatedElf("shstrtab"));
    }
    let shstr = &obj[str_off..str_end];

    for i in 0..shnum {
        let h = shoff + i * shentsize;
        let name_off = u32::from_le_bytes(obj[h..h + 4].try_into().unwrap()) as usize;
        if name_off >= shstr.len() {
            continue;
        }
        let end = shstr[name_off..]
            .iter()
            .position(|&b| b == 0)
            .map_or(shstr.len(), |p| name_off + p);
        if &shstr[name_off..end] == b".text" {
            let off = read_u64(h + 24, ".text offset overflow")?;
            let sz = read_u64(h + 32, ".text size overflow")?;
            let text_end = off
                .checked_add(sz)
                .ok_or(AsmError::TruncatedElf(".text end overflow"))?;
            if text_end > obj.len() {
                return Err(AsmError::TruncatedElf(".text payload"));
            }
            return Ok(obj[off..text_end].to_vec());
        }
    }
    Err(AsmError::MissingTextSection)
}

/// Encodes SPIR-V words as lowercase hexadecimal string (little-endian bytes).
pub fn spirv_to_hex(words: &[u32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(words.len() * 8);
    for &w in words {
        for b in w.to_le_bytes() {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0xF) as usize] as char);
        }
    }
    out
}

/// Encodes SPIR-V words as standard RFC 4648 base64 string (little-endian bytes).
pub fn spirv_to_base64(words: &[u32]) -> String {
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map_or(0, u32::from);
        let b2 = chunk.get(2).copied().map_or(0, u32::from);
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64[((n >> 18) & 63) as usize] as char);
        out.push(B64[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { B64[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { B64[(n & 63) as usize] as char } else { '=' });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot4c_u32_u8_desugars_and_opsel_patches_vop3p() {
        assert_eq!(normalize_asm_instruction("v_dot4c_u32_u8 v7, v0, v1"), "v_dot4_u32_u8 v7, v0, v1, v7");
        assert_eq!(
            normalize_asm_instruction(".L0: v_dot4c_u32_u8_e64 v7, v0, v1 op_sel:[0,1,0] clamp"),
            ".L0: v_dot4_u32_u8 v7, v0, v1, v7 op_sel:[0,1,0] clamp"
        );
        for op in ["v_dot4_i32_i8", "v_dot4_i32_i8_e64", "v_dot4_u32_u8_e64"] {
            let line = format!("{op} v5, v6, v7, v8 op_sel:[0,1,0] op_sel_hi:[1,0,1]");
            let (s, sel, sel_hi) = extract_dot4_opsel(&line).unwrap().unwrap();
            assert_eq!((s, sel, sel_hi), (format!("{op} v5, v6, v7, v8"), 0b010, 0b101));
        }
        let mut raw = [0x05u8, 0x40, 0x16, 0xcc, 0x06, 0x0f, 0x22, 0x1c];
        patch_vop3p_opsel_bytes(&mut raw, 0b010, 0b101).unwrap();
        assert_eq!(raw, [0x05, 0x50, 0x16, 0xcc, 0x06, 0x0f, 0x22, 0x0c]);
    }
}

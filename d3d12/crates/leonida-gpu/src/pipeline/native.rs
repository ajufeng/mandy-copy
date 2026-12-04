//! Device methods 0x1c8 and 0x218: a graphics or a compute pipeline from
//! the blocks the console compiler made (machine code and state), where
//! the title keeps no bytecode of the PC kind. `(this, description, interface
//! id, out)`; the title asks for `ID3D12PipelineState` and goes without the
//! pipeline when the call fails (it draws nothing with it, silently).
//!
//! Switch `LEONIDA_NATIVE_PIPELINES`: OFF unless set to something but `0`
//! (`=1` turns it on), until a run in the game of 300 s has gone through
//! without a lost device. Off, the old answer stays (`E_NOTIMPL`, `out`
//! null, the first descriptions logged).
//!
//! Every pointer of a description is the title's: the description, its
//! blocks and the records are copied out through the protected read
//! (`host::read_into`), never followed in place, so that a wrong word is a
//! refusal in the journal and not an access violation. Only the first 0x68
//! bytes of the graphics description are measured (`docs/fspx.md`); the rest
//! is read from the console's header alone, so sizes, null pointers and
//! counts are all checked.
//!
//! The root signature word (`+0x00`) is not read: the host pipeline gets
//! the root signature the translated shaders define (`host.rs`), not the
//! title's. A title that binds through a layout other than the one its
//! shaders were translated for is therefore not caught here; the journal
//! says so on every line ("title root signature not used").
//!
//! Graphics description, 0x108 bytes of 8-byte words (the first 0x68 bytes
//! measured, `docs/fspx.md`; the rest from the console's header): `+0x00` root
//! signature; `+0x08` state block A (pointer, size: registers of the blend,
//! depth, stencil and raster state), `+0x18` state block B (formats, sample
//! mask, input layout); then seven stage blocks of 0x20 bytes from `+0x28`:
//! machine code (pointer, size) and the records of that stage (pointer,
//! size). The title fills two of them (pixel at `+0x28`, vertex at `+0x48`).
//!
//! Compute description, 0x48 bytes: `+0x00` root signature, then four
//! (pointer, size) pairs of the FSPX entries, kinds 0 (dispatch state), 1,
//! 6 (machine code) and 7 (records), the same entries a container's `ACCC`
//! part holds for the compute pipelines of slot 0x1f0.
//!
//! Where the shaders come from:
//! - compute: the four pairs are packed as one `FSPX` payload in a container
//!   of a single `ACCC` part, which is what slot 0x1f0 receives; nothing
//!   else is needed.
//! - graphics: a stage's records name its source container by the digest of
//!   its `HASH` part (after the `0x43` word, as in `docs/fspx.md`, kind 7).
//!   The machine code alone has not the signatures and layouts the
//!   translator needs, so the container comes from the user's own work
//!   folder, `LEONIDA_SHADERS=<work>/shaders/spirv`, whose
//!   `native_hashes.txt` (`tools/native_pso_hashes.py`) maps digest, stage and
//!   path. Without it graphics pipelines are refused, with the reason logged.
//!
//! A description that does not decode, a stage the catalog does not know and
//! a state the host cannot express are refused: `out` is null and the result
//! `E_INVALIDARG`. No pipeline is handed out half made.
//!
//! The first lines of each outcome are logged (`LOG_LINES` in all, then one
//! line saying so): the hash of the description, the stages, the reason.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::{Shader, hand_out, shader};
use crate::object::{E_INVALIDARG, HRESULT, Iid, This};

/// How many outcomes are written to the log in a run.
const LOG_LINES: u32 = 256;

pub(super) const GRAPHICS_SIZE: usize = 0x108;
pub(super) const COMPUTE_SIZE: usize = 0x48;
const STAGE_BLOCKS: usize = 7;
/// A pair larger than this is not a pair (the largest block seen is a few KiB).
const PAIR_LIMIT: u64 = 16 << 20;
const MAX_ELEMENTS: u32 = 32;
const MAX_NAME: u32 = 256;

type Digest = [u8; 16];

/// Whether the native pipeline methods are on (read once): `LEONIDA_NATIVE_PIPELINES`, off unless set and not `0`.
fn enabled() -> bool {
    #[cfg(windows)]
    {
        crate::asked!("LEONIDA_NATIVE_PIPELINES")
    }
    #[cfg(not(windows))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("LEONIDA_NATIVE_PIPELINES"))
    }
}

/// `len` bytes of title memory at `ptr`, or none where a page of them is
/// not readable (nothing faults).
fn title_read(ptr: u64, len: usize) -> Option<Vec<u8>> {
    if ptr == 0 {
        return None;
    }
    let mut bytes = vec![0u8; len];
    #[cfg(windows)]
    {
        crate::host::read_into(ptr as *const u8, &mut bytes).then_some(bytes)
    }
    #[cfg(not(windows))]
    {
        // SAFETY: the runtime runs on Windows only; this build is for
        // tests, whose pointers are their own.
        unsafe { std::ptr::copy_nonoverlapping(ptr as *const u8, bytes.as_mut_ptr(), len) };
        Some(bytes)
    }
}

// ---------------------------------------------------------------------------
// The description

/// A (pointer, size) pair of a description. The size says whether it is
/// there (a table entry of size 0 is absent whatever its pointer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Pair {
    pub(super) ptr: u64,
    pub(super) size: u64,
}

impl Pair {
    /// Whether it is there, without reading it.
    fn present(self) -> Result<bool, &'static str> {
        match (self.size, self.ptr) {
            (0, _) => Ok(false),
            (size, ptr) if ptr == 0 || size > PAIR_LIMIT => Err("a pointer and size pair is inconsistent"),
            _ => Ok(true),
        }
    }

    /// A copy of the bytes it names: none when absent, an error when it
    /// has a size and no pointer, more than [`PAIR_LIMIT`], or memory that
    /// is not readable.
    fn read(self) -> Result<Option<Vec<u8>>, &'static str> {
        if !self.present()? {
            return Ok(None);
        }
        title_read(self.ptr, self.size as usize)
            .map(Some)
            .ok_or("a block the description points at is not readable")
    }
}

fn word(b: &[u8], at: usize) -> u64 {
    b.get(at..at + 8)
        .map_or(0, |w| u64::from_le_bytes(w.try_into().expect("8 bytes")))
}

fn pair(b: &[u8], at: usize) -> Pair {
    Pair { ptr: word(b, at), size: word(b, at + 8) }
}

/// A graphics description: the 0x108 bytes the title passes.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct GraphicsDesc {
    pub(super) root: u64,
    pub(super) state_a: Pair,
    pub(super) state_b: Pair,
    pub(super) stages: [StageBlock; STAGE_BLOCKS],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StageBlock {
    pub(super) code: Pair,
    pub(super) records: Pair,
}

impl GraphicsDesc {
    pub(super) fn parse(b: &[u8]) -> Option<GraphicsDesc> {
        if b.len() < GRAPHICS_SIZE {
            return None;
        }
        let mut stages = [StageBlock::default(); STAGE_BLOCKS];
        for (k, s) in stages.iter_mut().enumerate() {
            *s = StageBlock { code: pair(b, 0x28 + 0x20 * k), records: pair(b, 0x38 + 0x20 * k) };
        }
        Some(GraphicsDesc { root: word(b, 0), state_a: pair(b, 0x08), state_b: pair(b, 0x18), stages })
    }
}

/// A compute description: the root signature and the pairs of kinds 0, 1,
/// 6 and 7.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct ComputeDesc {
    pub(super) root: u64,
    /// Kinds 0, 1, 6, 7 in this order.
    pub(super) parts: [Pair; 4],
}

impl ComputeDesc {
    pub(super) fn parse(b: &[u8]) -> Option<ComputeDesc> {
        if b.len() < COMPUTE_SIZE {
            return None;
        }
        Some(ComputeDesc {
            root: word(b, 0),
            parts: [pair(b, 0x08), pair(b, 0x18), pair(b, 0x28), pair(b, 0x38)],
        })
    }
}

const COMPUTE_KINDS: [u32; 4] = [0, 1, 6, 7];

/// The `FSPX` payload of a compute description's entries, in the layout
/// `leonida_shader::fspx_program` reads: the header (`"FSPX"`, version 1,
/// entry count, size), one 16-byte directory entry per present pair (kind,
/// offset, size, 0), each entry's bytes at a 16-byte boundary. The dispatch
/// state (kind 0), the program (kind 6) and its records (kind 7) must be
/// there.
pub(super) fn fspx_payload(parts: &[(u32, &[u8])]) -> Result<Vec<u8>, &'static str> {
    let align = |v: usize| (v + 15) & !15;
    let has = |kind| parts.iter().any(|&(k, _)| k == kind);
    if !has(0) || !has(6) || !has(7) {
        return Err("a compute description lacks its dispatch state, program or records");
    }
    let mut at = align(16 + 16 * parts.len());
    let mut offsets = Vec::with_capacity(parts.len());
    for (_, bytes) in parts {
        offsets.push(at);
        at = align(at + bytes.len());
    }
    let mut out = vec![0u8; at];
    out[0..4].copy_from_slice(b"FSPX");
    out[4..8].copy_from_slice(&1u32.to_le_bytes());
    out[8..12].copy_from_slice(&(parts.len() as u32).to_le_bytes());
    out[12..16].copy_from_slice(&(at as u32).to_le_bytes());
    for (i, ((kind, bytes), offset)) in parts.iter().zip(&offsets).enumerate() {
        let entry = 16 + 16 * i;
        out[entry..entry + 4].copy_from_slice(&kind.to_le_bytes());
        out[entry + 4..entry + 8].copy_from_slice(&(*offset as u32).to_le_bytes());
        out[entry + 8..entry + 12].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        out[*offset..*offset + bytes.len()].copy_from_slice(bytes);
    }
    Ok(out)
}

/// A DXBC container of one `ACCC` part: how a compute program that is only
/// native code reaches the translator (as slot 0x1f0's container does).
pub(super) fn accc_container(payload: &[u8]) -> Vec<u8> {
    let table = 0x20 + 4;
    let total = table + 8 + payload.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&blake3::hash(payload).as_bytes()[..16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(table as u32).to_le_bytes());
    out.extend_from_slice(b"ACCC");
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

// ---------------------------------------------------------------------------
// The state blocks

fn u32_at(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4)
        .map_or(0, |w| u32::from_le_bytes(w.try_into().expect("4 bytes")))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Element {
    pub(super) name: String,
    pub(super) semantic_index: u32,
    pub(super) format: u32,
    pub(super) slot: u32,
    pub(super) offset: u32,
    /// 0 per vertex, 1 per instance.
    pub(super) class: u32,
    pub(super) step_rate: u32,
}

/// State block B: `+0x10` eight render target formats (bytes), `+0x1c`
/// sample mask, `+0x24` depth format, `+0x25` target count, `+0x26` low
/// nibble topology type, `+0x28` sample count, `+0x4c` element count and from
/// `+0x50` the elements, each a length (name and NUL), the name, six words.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct StateB {
    pub(super) rtv_formats: [u8; 8],
    pub(super) sample_mask: u32,
    pub(super) dsv_format: u8,
    pub(super) rt_count: u8,
    pub(super) topology: u8,
    pub(super) sample_count: u8,
    pub(super) elements: Vec<Element>,
}

const STATE_B_HEADER: usize = 0x50;

pub(super) fn decode_state_b(b: &[u8]) -> Result<StateB, &'static str> {
    if b.len() < STATE_B_HEADER {
        return Err("state block B shorter than its header");
    }
    let rt_count = b[0x25];
    let topology = b[0x26] & 0x0f;
    if rt_count > 8 {
        return Err("state block B names more than 8 render targets");
    }
    if topology > 4 {
        return Err("state block B has a topology type past patch");
    }
    // A mask of 0 would draw no sample; it is not turned into "all": refused.
    if u32_at(b, 0x1c) == 0 {
        return Err("state block B has a sample mask of 0");
    }
    let count = u32_at(b, 0x4c);
    if count > MAX_ELEMENTS {
        return Err("state block B has more than 32 input elements");
    }
    let mut at = STATE_B_HEADER;
    let mut elements = Vec::new();
    for _ in 0..count {
        let length = u32_at(b, at);
        at += 4;
        if at > b.len() || !(2..=MAX_NAME).contains(&length) || at + length as usize + 24 > b.len() {
            return Err("an input element's name is out of range");
        }
        let name = &b[at..at + length as usize];
        let (last, text) = name.split_last().expect("two bytes at least");
        if *last != 0 || text.contains(&0) || !text.is_ascii() {
            return Err("an input element's name is not one terminated string");
        }
        at += length as usize;
        let class = u32_at(b, at + 16);
        if class > 1 {
            return Err("an input element has a class past per instance");
        }
        elements.push(Element {
            name: String::from_utf8_lossy(text).into_owned(),
            semantic_index: u32_at(b, at),
            format: u32_at(b, at + 4),
            slot: u32_at(b, at + 8),
            offset: u32_at(b, at + 12),
            class,
            step_rate: u32_at(b, at + 20),
        });
        at += 24;
    }
    Ok(StateB {
        rtv_formats: b[0x10..0x18].try_into().expect("8 bytes"),
        sample_mask: u32_at(b, 0x1c),
        dsv_format: b[0x24],
        rt_count,
        topology,
        sample_count: if b[0x28] == 0 { 1 } else { b[0x28] },
        elements,
    })
}

/// State block A: 380 + 8k bytes (k 0 to 5) for a vertex pipeline, 464 +
/// 8k (k 0 to 7) for a mesh pipeline, whose stage block is 84 bytes longer:
/// every offset past `+0x28` moves by 84. Word 0 is `0x4005d800` with
/// bits 3 and 4 free. `docs/fspx.md`, "State blob A".
const STATE_A_TAG: u32 = 0x4005_d800;
const STATE_A_MESH_SHIFT: usize = 84;

fn state_a_shift(a: &[u8]) -> Result<usize, &'static str> {
    let n = a.len();
    let shift = if (380..=420).contains(&n) && (n - 380).is_multiple_of(8) {
        0
    } else if (464..=520).contains(&n) && (n - 464).is_multiple_of(8) {
        STATE_A_MESH_SHIFT
    } else {
        return Err("state block A is not of a measured size");
    };
    if u32_at(a, 0) & !0x18 != STATE_A_TAG {
        return Err("state block A has not its tag");
    }
    Ok(shift)
}

/// One target's blend state; the numbers are `D3D12_BLEND` and
/// `D3D12_BLEND_OP`'s, `write_mask` is `D3D12_COLOR_WRITE_ENABLE`'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TargetBlend {
    pub(super) enable: bool,
    pub(super) src: u8,
    pub(super) dst: u8,
    pub(super) op: u8,
    pub(super) src_alpha: u8,
    pub(super) dst_alpha: u8,
    pub(super) op_alpha: u8,
    pub(super) write_mask: u8,
}

impl Default for TargetBlend {
    /// Blending off, every component written, as D3D12's own default.
    fn default() -> Self {
        TargetBlend { enable: false, src: 2, dst: 1, op: 1, src_alpha: 2, dst_alpha: 1, op_alpha: 1, write_mask: 0xf }
    }
}

/// An RDNA2 blend factor (`V_028780_BLEND_*`) as a `D3D12_BLEND`, or 0 for
/// one with none (`BOTH_SRC_ALPHA` and `BOTH_INV_SRC_ALPHA`). For the alpha
/// channel a colour factor names its alpha twin.
fn blend_factor(f: u32, alpha: bool) -> u8 {
    const COLOUR: [u8; 21] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 0, 14, 15, 16, 17, 18, 19, 20, 21];
    let Some(&colour) = COLOUR.get(f as usize) else {
        return 0;
    };
    if alpha {
        match f {
            2 => return 5,
            3 => return 6,
            8 => return 7,
            9 => return 8,
            15 => return 18,
            16 => return 19,
            _ => {}
        }
    }
    colour
}

/// An RDNA2 `COMB_FCN` as a `D3D12_BLEND_OP`, or 0.
fn blend_op(c: u32) -> u8 {
    [1, 2, 4, 5, 3].get(c as usize).copied().unwrap_or(0)
}

/// `CB_BLENDn_CONTROL`: colour source `[4:0]`, function `[7:5]`, destination
/// `[12:8]`; alpha source `[20:16]`, function `[23:21]`, destination
/// `[28:24]`; separate alpha `[29]`, enable `[30]`. Without separate alpha
/// the alpha channel takes the colour fields.
fn target_blend(control: u32, write_mask: u32) -> Option<TargetBlend> {
    let mut t = TargetBlend { write_mask: (write_mask & 0xf) as u8, ..TargetBlend::default() };
    if control >> 30 & 1 == 0 {
        return Some(t);
    }
    let separate = control >> 29 & 1 != 0;
    let (cs, cf, cd) = (control & 31, control >> 5 & 7, control >> 8 & 31);
    let (a_s, af, ad) = if separate {
        (control >> 16 & 31, control >> 21 & 7, control >> 24 & 31)
    } else {
        (cs, cf, cd)
    };
    t.enable = true;
    t.src = blend_factor(cs, false);
    t.dst = blend_factor(cd, false);
    t.op = blend_op(cf);
    t.src_alpha = blend_factor(a_s, true);
    t.dst_alpha = blend_factor(ad, true);
    t.op_alpha = blend_op(af);
    [t.src, t.dst, t.op, t.src_alpha, t.dst_alpha, t.op_alpha]
        .iter()
        .all(|&n| n != 0)
        .then_some(t)
}

/// A `DXGI_FORMAT` with unsigned or signed integer channels: the colour block
/// does not blend them, and D3D12 refuses a pipeline that does.
fn integer_format(f: u8) -> bool {
    matches!(
        f,
        3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64
    )
}

/// The blend state of the render targets `0..count`: `CB_SHADER_MASK` at
/// `+0x78`, `CB_COLOR_CONTROL` at `+0x7c`, `CB_TARGET_MASK` at `+0xcc` and
/// `CB_BLEND0..7_CONTROL` at `+0xd0` (vertex pipeline offsets).
pub(super) fn decode_blend(a: &[u8], count: u8, formats: &[u8; 8]) -> Result<[TargetBlend; 8], &'static str> {
    let shift = state_a_shift(a)?;
    let shader_mask = u32_at(a, 0x78 + shift);
    let color_control = u32_at(a, 0x7c + shift);
    let cb_target_mask = u32_at(a, 0xcc + shift);
    // CB_DISABLE writes nothing.
    let target_mask = if color_control & 0x70 == 0 { 0 } else { shader_mask & cb_target_mask };
    let mut out = [TargetBlend::default(); 8];
    for i in 0..usize::from(count).min(8) {
        let control = u32_at(a, 0xd0 + shift + 4 * i);
        let control = if integer_format(formats[i]) { control & !(1 << 30) } else { control };
        out[i] = target_blend(control, target_mask >> (4 * i))
            .ok_or("a render target's blend state has no D3D12 equivalent")?;
    }
    Ok(out)
}

/// One face's stencil state, in `D3D12_STENCIL_OP` and
/// `D3D12_COMPARISON_FUNC` numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StencilFace {
    pub(super) fail: u8,
    pub(super) depth_fail: u8,
    pub(super) pass: u8,
    pub(super) func: u8,
}

/// The depth, stencil and raster state, in D3D12's numbers
/// (`D3D12_CULL_MODE`, `D3D12_COMPARISON_FUNC`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct DepthRaster {
    pub(super) depth_enable: bool,
    pub(super) depth_write: bool,
    pub(super) depth_func: u8,
    pub(super) stencil_enable: bool,
    pub(super) read_mask: u8,
    pub(super) write_mask: u8,
    pub(super) front: StencilFace,
    pub(super) back: StencilFace,
    pub(super) cull: u8,
    pub(super) front_ccw: bool,
    pub(super) depth_clip: bool,
    pub(super) depth_bias: i32,
    pub(super) depth_bias_clamp: f32,
    pub(super) slope_scaled_depth_bias: f32,
}

impl Default for DepthRaster {
    /// The state before block A is read: depth always with writes, no
    /// stencil, no culling, depth clip on, no bias.
    fn default() -> Self {
        let keep = StencilFace { fail: 1, depth_fail: 1, pass: 1, func: 8 };
        DepthRaster {
            depth_enable: true,
            depth_write: true,
            depth_func: 8,
            stencil_enable: false,
            read_mask: 0xff,
            write_mask: 0xff,
            front: keep,
            back: keep,
            cull: 1,
            front_ccw: false,
            depth_clip: true,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
        }
    }
}

/// An RDNA2 stencil op as a `D3D12_STENCIL_OP`, or 0. The adding and
/// subtracting ops take the operand as their step, so they are INCR and DECR
/// only with a step of 1.
fn stencil_op(op: u32, operand: u32) -> u8 {
    match op {
        0 => 1,
        1 => 2,
        3 => 3,
        5 if operand == 1 => 4,
        6 if operand == 1 => 5,
        7 => 6,
        8 if operand == 1 => 7,
        9 if operand == 1 => 8,
        _ => 0,
    }
}

/// `PA_CL_CLIP_CNTL` at `+0x9c`, `PA_SU_SC_MODE_CNTL` at `+0xa0`,
/// `PA_SU_POLY_OFFSET_CLAMP`, `_FRONT_SCALE` and `_FRONT_OFFSET` (floats) at
/// `+0xac`, `+0xb0` and `+0xb4`, `DB_DEPTH_CONTROL` at `+0xb8`,
/// `DB_STENCIL_CONTROL` at `+0xbc`, `DB_STENCILREFMASK` and `_BF` at `+0xc0`
/// and `+0xc4`. Refuses what D3D12 cannot say: another clip space than D3D's,
/// one only of the two z clips off, a polygon mode, both faces culled, a bias
/// that is not finite or that is out of range, depth bounds, the colour
/// write flags of the depth block, a stencil op with no equivalent, and
/// two-sided stencil whose masks differ (D3D12 has one pair).
pub(super) fn decode_depth_raster(a: &[u8]) -> Result<DepthRaster, &'static str> {
    let shift = state_a_shift(a)?;
    let at = |o: usize| u32_at(a, o + shift);
    let (clip, mode, d) = (at(0x9c), at(0xa0), at(0xb8));
    let (stencil, refmask, refmask_bf) = (at(0xbc), at(0xc0), at(0xc4));
    let mut s = DepthRaster::default();
    if clip >> 19 & 1 == 0 || clip >> 26 & 1 != clip >> 27 & 1 {
        return Err("the clip space is not D3D's, or only one z clip is off");
    }
    s.depth_clip = clip >> 26 & 1 == 0;
    if mode >> 3 & 3 != 0 || mode & 3 == 3 {
        return Err("a polygon mode, or both faces culled");
    }
    s.cull = if mode & 1 != 0 { 2 } else if mode & 2 != 0 { 3 } else { 1 };
    s.front_ccw = mode >> 2 & 1 == 0;
    if mode >> 11 & 3 != 0 {
        let clamp = f32::from_bits(at(0xac));
        let scale = f32::from_bits(at(0xb0));
        let offset = f32::from_bits(at(0xb4));
        if !clamp.is_finite() || !scale.is_finite() || !offset.is_finite() {
            return Err("a depth bias that is not finite");
        }
        let offset = f64::from(offset);
        if offset < f64::from(i32::MIN) || offset > f64::from(i32::MAX) {
            return Err("a depth bias out of range");
        }
        s.depth_bias = offset as i32;
        s.depth_bias_clamp = if clamp == 0.0 { 0.0 } else { clamp };
        let slope = scale / 16.0;
        s.slope_scaled_depth_bias = if slope == 0.0 { 0.0 } else { slope };
    }
    if d >> 3 & 1 != 0 || d >> 30 != 0 {
        return Err("depth bounds, or the colour write flags of the depth block");
    }
    s.depth_enable = d >> 1 & 1 != 0;
    s.depth_write = d >> 2 & 1 != 0;
    s.depth_func = ((d >> 4 & 7) + 1) as u8;
    s.stencil_enable = d & 1 != 0;
    if !s.stencil_enable {
        return Ok(s);
    }
    let two_sided = d >> 7 & 1 != 0;
    if two_sided && refmask & 0x00ff_ff00 != refmask_bf & 0x00ff_ff00 {
        return Err("two-sided stencil with different masks");
    }
    s.read_mask = (refmask >> 8) as u8;
    s.write_mask = (refmask >> 16) as u8;
    let face = |ops: u32, func: u32, operand: u32| {
        let f = StencilFace {
            fail: stencil_op(ops & 15, operand),
            pass: stencil_op(ops >> 4 & 15, operand),
            depth_fail: stencil_op(ops >> 8 & 15, operand),
            func: (func + 1) as u8,
        };
        (f.fail != 0 && f.pass != 0 && f.depth_fail != 0).then_some(f)
    };
    let front = face(stencil, d >> 8 & 7, refmask >> 24);
    let back = if two_sided { face(stencil >> 12, d >> 20 & 7, refmask_bf >> 24) } else { front };
    let (Some(front), Some(back)) = (front, back) else {
        return Err("a stencil op with no D3D12 equivalent");
    };
    s.front = front;
    s.back = back;
    Ok(s)
}

/// What the two state blocks say, in D3D12's terms.
#[derive(Debug, PartialEq)]
pub(super) struct Fixed {
    pub(super) b: StateB,
    pub(super) blend: [TargetBlend; 8],
    pub(super) depth_raster: DepthRaster,
}

/// Reads both blocks. Block A is optional (without it the defaults stay); a
/// block A that is there and cannot be said in D3D12 refuses the pipeline.
pub(super) fn decode_state(a: Option<&[u8]>, b: &[u8]) -> Result<Fixed, &'static str> {
    let b = decode_state_b(b)?;
    let mut blend = [TargetBlend::default(); 8];
    let mut depth_raster = DepthRaster::default();
    if let Some(a) = a {
        blend = decode_blend(a, b.rt_count, &b.rtv_formats)?;
        depth_raster = decode_depth_raster(a)?;
    }
    // Without a depth target the console has nothing to test or to write.
    if b.dsv_format == 0 {
        depth_raster.depth_enable = false;
        depth_raster.stencil_enable = false;
    }
    Ok(Fixed { b, blend, depth_raster })
}

// ---------------------------------------------------------------------------
// The stages: the catalog of containers

/// A line of `native_hashes.txt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Entry {
    /// `vs`, `ps`, `gs`, `ms` or `cs`.
    pub(super) stage: String,
    /// Relative to the folder, `/` separated.
    pub(super) path: String,
}

fn parse_digest(text: &str) -> Option<Digest> {
    if text.len() != 32 || !text.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut d = [0u8; 16];
    for (i, byte) in d.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(d)
}

/// Whether a catalog path, relative to the catalog's folder (`<work>/shaders/spirv`),
/// stays inside the work folder: that is what `tools/native_pso_hashes.py` writes
/// (`os.path.relpath` of the carved folder, a sibling of `spirv`, so `../dxbc/<name>.dxbc`).
/// Resolved lexically, no step may go below the folder's parent, and no path is
/// absolute, has a drive, a backslash or an empty step.
pub(super) fn path_stays_in_work_folder(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains(['\\', ':']) {
        return false;
    }
    // 0 is the catalog's folder, -1 its parent, the work folder.
    let mut depth = 0i32;
    for part in path.split('/') {
        match part {
            "" | "." => return false,
            ".." => depth -= 1,
            _ => depth += 1,
        }
        if depth < -1 {
            return false;
        }
    }
    true
}

/// `native_hashes.txt`: a first line `# native_pso_hashes 1`, then one
/// `<32 hex digits>\t<stage>\t<path>` line per container. A path that leaves
/// the work folder (absolute, a drive, [`path_stays_in_work_folder`]) is refused: the file names the user's
/// own, but a line is not trusted to say where.
pub(super) fn parse_catalog(text: &str) -> Result<HashMap<Digest, Entry>, String> {
    let mut lines = text.lines();
    if lines.next() != Some("# native_pso_hashes 1") {
        return Err("native_hashes.txt: unknown header".to_owned());
    }
    let mut map: HashMap<Digest, Entry> = HashMap::new();
    for (n, line) in lines.enumerate() {
        let n = n + 2;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.splitn(3, '\t');
        let (Some(digest), Some(stage), Some(path)) = (fields.next(), fields.next(), fields.next()) else {
            return Err(format!("native_hashes.txt line {n}: expected three fields"));
        };
        let Some(digest) = parse_digest(digest) else {
            return Err(format!("native_hashes.txt line {n}: bad digest"));
        };
        if !matches!(stage, "vs" | "ps" | "gs" | "ms" | "cs") {
            return Err(format!("native_hashes.txt line {n}: unknown stage"));
        }
        if !path_stays_in_work_folder(path) {
            return Err(format!("native_hashes.txt line {n}: a path outside the work folder"));
        }
        let entry = Entry { stage: stage.to_owned(), path: path.to_owned() };
        if let Some(old) = map.insert(digest, entry.clone())
            && old != entry
        {
            return Err(format!("native_hashes.txt line {n}: conflicting digest"));
        }
    }
    Ok(map)
}

/// Every 16 bytes that follow a 4-aligned `0x43` word, without repeats. A
/// register number can read `0x43` too, so the catalog decides which one names
/// a container.
pub(super) fn record_digests(records: &[u8]) -> Vec<Digest> {
    let mut out: Vec<Digest> = Vec::new();
    let mut at = 0;
    while at + 20 <= records.len() {
        if u32_at(records, at) == 0x43 {
            let d: Digest = records[at + 4..at + 20].try_into().expect("16 bytes");
            if !out.contains(&d) {
                out.push(d);
            }
        }
        at += 4;
    }
    out
}

/// The stages of a graphics description: for each block that has code, the
/// catalog's entry its records name. Exactly one vertex or mesh stage, at
/// most one of each kind; geometry (the host does not make those), compute
/// and anything else is refused.
pub(super) fn resolve_stages<'c>(
    desc: &GraphicsDesc,
    catalog: &'c HashMap<Digest, Entry>,
) -> Result<Vec<(usize, &'c Entry)>, String> {
    let mut found: Vec<(usize, &Entry)> = Vec::new();
    for (k, block) in desc.stages.iter().enumerate() {
        let (code, records) = (block.code.present(), block.records.read());
        let (code, records) = match (code, records) {
            (Ok(c), Ok(r)) => (c, r),
            _ => return Err(format!("stage block {k}: a pointer and size pair is inconsistent")),
        };
        if !code && records.is_none() {
            continue;
        }
        let Some(records) = records else {
            return Err(format!("stage block {k}: code without records to name its container"));
        };
        let mut entry: Option<&Entry> = None;
        for digest in record_digests(&records) {
            let Some(e) = catalog.get(&digest) else { continue };
            if entry.is_some_and(|first| first != e) {
                return Err(format!("stage block {k}: its records name two containers"));
            }
            entry = Some(e);
        }
        let Some(entry) = entry else {
            return Err(format!("stage block {k}: no container of the catalog has its digest"));
        };
        if !matches!(entry.stage.as_str(), "vs" | "ps" | "ms") {
            return Err(format!("stage block {k}: a {} stage is not made", entry.stage));
        }
        if found.iter().any(|(_, e)| e.stage == entry.stage) {
            return Err(format!("stage block {k}: two {} stages", entry.stage));
        }
        found.push((k, entry));
    }
    let (vs, ms) = (
        found.iter().any(|(_, e)| e.stage == "vs"),
        found.iter().any(|(_, e)| e.stage == "ms"),
    );
    if vs == ms {
        return Err("a pipeline needs one vertex or mesh stage".to_owned());
    }
    Ok(found)
}

/// The stage's name in a pipeline's shader list.
fn stage_name(stage: &str) -> &'static str {
    match stage {
        "vs" => "vertex",
        "ps" => "pixel",
        "gs" => "geometry",
        "ms" => "mesh",
        _ => "compute",
    }
}

/// The user's catalog and the containers read from it so far.
struct Catalog {
    folder: PathBuf,
    entries: HashMap<Digest, Entry>,
    loaded: Mutex<HashMap<String, Arc<Shader>>>,
}

impl Catalog {
    fn open(folder: &Path) -> Result<Catalog, String> {
        let file = folder.join("native_hashes.txt");
        let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let entries = parse_catalog(&text)?;
        tracing::info!(containers = entries.len(), folder = %folder.display(), "native pipelines: catalog read");
        Ok(Catalog { folder: folder.to_owned(), entries, loaded: Mutex::new(HashMap::new()) })
    }

    /// The container an entry names, read once.
    fn shader(&self, entry: &Entry) -> Result<Arc<Shader>, String> {
        if let Some(s) = self.loaded.lock().unwrap_or_else(|e| e.into_inner()).get(&entry.path) {
            return Ok(s.clone());
        }
        let file = self.folder.join(entry.path.replace('/', std::path::MAIN_SEPARATOR_STR));
        let bytes = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let s = shader(stage_name(&entry.stage), &bytes);
        self.loaded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(entry.path.clone(), s.clone());
        Ok(s)
    }
}

fn catalog() -> Result<&'static Catalog, &'static str> {
    static CATALOG: OnceLock<Result<Catalog, String>> = OnceLock::new();
    CATALOG
        .get_or_init(|| match std::env::var_os("LEONIDA_SHADERS") {
            Some(folder) if !folder.is_empty() => Catalog::open(Path::new(&folder)),
            _ => Err("LEONIDA_SHADERS names no work folder of translated shaders".to_owned()),
        })
        .as_ref()
        .map_err(|e| {
            // Said once; the refusals say it was this.
            static SAID: OnceLock<()> = OnceLock::new();
            SAID.get_or_init(|| tracing::warn!(reason = %e, "native graphics pipelines have no container catalog"));
            "no container catalog (LEONIDA_SHADERS, native_hashes.txt)"
        })
}

// ---------------------------------------------------------------------------
// The journal

static LOGGED: AtomicU32 = AtomicU32::new(0);
static MADE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static REFUSED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// One line per outcome, [`LOG_LINES`] of them, then one saying the rest
/// is counted only. `hash` identifies the description, `stages` its
/// shaders.
fn journal(slot: u32, hash: &str, stages: &str, outcome: Result<(), &str>) {
    let n = usize::from(slot == 0x218);
    match outcome {
        Ok(()) => MADE[n].fetch_add(1, Ordering::Relaxed),
        Err(_) => REFUSED[n].fetch_add(1, Ordering::Relaxed),
    };
    let line = LOGGED.fetch_add(1, Ordering::Relaxed);
    if line < LOG_LINES {
        let slot = format_args!("{slot:#x}");
        match outcome {
            Ok(()) => tracing::info!(%slot, hash, stages, "native pipeline made (title root signature not used)"),
            Err(why) => tracing::warn!(%slot, hash, stages, why, "native pipeline refused"),
        }
    } else if line == LOG_LINES {
        tracing::info!(
            "native pipelines: {LOG_LINES} lines written, the rest only counted \
             (the pipeline report has the totals)"
        );
    }
}

/// Pipelines made and refused so far: graphics then compute.
#[allow(dead_code)]
pub(crate) fn counts() -> [[u64; 2]; 2] {
    [0, 1].map(|n| [MADE[n].load(Ordering::Relaxed), REFUSED[n].load(Ordering::Relaxed)])
}

/// A short name for a description: the first 8 bytes of the BLAKE3 of the
/// bytes that make it what it is.
fn hash_of(parts: &[&[u8]]) -> String {
    let mut h = blake3::Hasher::new();
    for p in parts {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    h.finalize().to_hex()[..16].to_owned()
}

// ---------------------------------------------------------------------------
// The device methods

/// Refuses: `out` null, the journal says why.
fn refuse(slot: u32, hash: &str, stages: &str, why: &str, out: *mut This) -> HRESULT {
    journal(slot, hash, stages, Err(why));
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    E_INVALIDARG
}

/// Device method 0x1c8: a graphics pipeline from native blocks.
pub(crate) extern "system" fn create_graphics(
    this: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_graphics_if(enabled(), this, desc, iid, out)
}

fn create_graphics_if(on: bool, this: This, desc: *const u8, iid: *const Iid, out: *mut This) -> HRESULT {
    if !on {
        return crate::device::unknown_pipeline::<0x1c8>(this, desc, iid, out);
    }
    if desc.is_null() || out.is_null() {
        return refuse(0x1c8, "-", "-", "no description or no out pointer", out);
    }
    let Some(raw) = title_read(desc as u64, GRAPHICS_SIZE) else {
        return refuse(0x1c8, "-", "-", "the description is not readable", out);
    };
    graphics_from(&raw, iid, out, catalog)
}

/// The body of [`create_graphics`], with the catalog's source as a
/// parameter so that a test gives its own.
fn graphics_from(
    raw: &[u8],
    iid: *const Iid,
    out: *mut This,
    catalog: impl FnOnce() -> Result<&'static Catalog, &'static str>,
) -> HRESULT {
    let slot = 0x1c8;
    let Some(desc) = GraphicsDesc::parse(raw) else {
        return refuse(slot, "-", "-", "description shorter than 0x108 bytes", out);
    };
    // The catalog first: without it nothing else of the title's memory is read.
    let catalog = match catalog() {
        Ok(c) => c,
        Err(why) => return refuse(slot, "-", "-", why, out),
    };
    let (a, b) = (desc.state_a.read(), desc.state_b.read());
    let (a, b) = match (a, b) {
        (Ok(a), Ok(Some(b))) => (a, b),
        (Ok(_), Ok(None)) => return refuse(slot, "-", "-", "state block B absent", out),
        (Err(why), _) | (_, Err(why)) => return refuse(slot, "-", "-", why, out),
    };
    let hash = hash_of(&[a.as_deref().unwrap_or(&[]), &b]);
    let fixed = match decode_state(a.as_deref(), &b) {
        Ok(f) => f,
        Err(why) => return refuse(slot, &hash, "-", why, out),
    };
    let found = match resolve_stages(&desc, &catalog.entries) {
        Ok(f) => f,
        Err(why) => return refuse(slot, &hash, "-", &why, out),
    };
    let mut named = String::new();
    let mut shaders: Vec<Arc<Shader>> = Vec::new();
    // Vertex or mesh first, then the pixel shader.
    let mut order: Vec<&(usize, &Entry)> = found.iter().collect();
    order.sort_by_key(|(_, e)| e.stage == "ps");
    for (_, entry) in order {
        match catalog.shader(entry) {
            Ok(s) => {
                named.push_str(&format!("{}:{} ", s.stage, s.hash));
                shaders.push(s);
            }
            Err(why) => return refuse(slot, &hash, &named, &why, out),
        }
    }
    let stages = named.trim_end().to_owned();
    #[cfg(windows)]
    let graphics = Some(Box::new(graphics_state(&fixed)));
    #[cfg(not(windows))]
    let _ = &fixed;
    let hr = hand_out(
        shaders,
        #[cfg(windows)]
        graphics,
        iid,
        out,
    );
    if hr == crate::object::S_OK {
        journal(slot, &hash, &stages, Ok(()));
    } else {
        // `hand_out` leaves `out` as it says.
        journal(slot, &hash, &stages, Err("the interface was not asked for"));
    }
    hr
}

/// Device method 0x218: a compute pipeline from native blocks.
pub(crate) extern "system" fn create_compute(
    this: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute_if(enabled(), this, desc, iid, out)
}

fn create_compute_if(on: bool, this: This, desc: *const u8, iid: *const Iid, out: *mut This) -> HRESULT {
    if !on {
        return crate::device::unknown_pipeline::<0x218>(this, desc, iid, out);
    }
    if desc.is_null() || out.is_null() {
        return refuse(0x218, "-", "-", "no description or no out pointer", out);
    }
    let Some(raw) = title_read(desc as u64, COMPUTE_SIZE) else {
        return refuse(0x218, "-", "-", "the description is not readable", out);
    };
    compute_from(&raw, iid, out)
}

fn compute_from(raw: &[u8], iid: *const Iid, out: *mut This) -> HRESULT {
    let slot = 0x218;
    let Some(desc) = ComputeDesc::parse(raw) else {
        return refuse(slot, "-", "-", "description shorter than 0x48 bytes", out);
    };
    let mut owned: Vec<(u32, Vec<u8>)> = Vec::new();
    for (&kind, pair) in COMPUTE_KINDS.iter().zip(&desc.parts) {
        match pair.read() {
            Ok(Some(bytes)) => owned.push((kind, bytes)),
            Ok(None) => {}
            Err(why) => return refuse(slot, "-", "compute", why, out),
        }
    }
    let parts: Vec<(u32, &[u8])> = owned.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let payload = match fspx_payload(&parts) {
        Ok(p) => p,
        Err(why) => return refuse(slot, "-", "compute", why, out),
    };
    // What the translator reads, checked now: a payload it cannot read is
    // not a pipeline.
    if let Err(e) = leonida_shader::native_programs(&payload) {
        return refuse(slot, &hash_of(&[&payload]), "compute", &format!("the program does not read: {e}"), out);
    }
    let container = accc_container(&payload);
    let s = shader("compute", &container);
    let stages = format!("compute:{}", s.hash);
    let hash = hash_of(&[&payload]);
    let hr = hand_out(
        vec![s],
        #[cfg(windows)]
        None,
        iid,
        out,
    );
    if hr == crate::object::S_OK {
        journal(slot, &hash, &stages, Ok(()));
    } else {
        journal(slot, &hash, &stages, Err("the interface was not asked for"));
    }
    hr
}

/// The graphics state of a decoded description, for the host pipeline: the
/// formats as a stream's (`GraphicsState::read`) names them.
#[cfg(windows)]
fn graphics_state(f: &Fixed) -> super::host::GraphicsState {
    use std::ffi::CString;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::PCSTR;

    let mut g = super::host::GraphicsState::default();
    let b = &f.b;
    let targets = usize::from(b.rt_count);
    for (i, t) in f.blend.iter().enumerate().take(targets) {
        let rt = &mut g.blend.RenderTarget[i];
        rt.BlendEnable = t.enable.into();
        rt.SrcBlend = D3D12_BLEND(i32::from(t.src));
        rt.DestBlend = D3D12_BLEND(i32::from(t.dst));
        rt.BlendOp = D3D12_BLEND_OP(i32::from(t.op));
        rt.SrcBlendAlpha = D3D12_BLEND(i32::from(t.src_alpha));
        rt.DestBlendAlpha = D3D12_BLEND(i32::from(t.dst_alpha));
        rt.BlendOpAlpha = D3D12_BLEND_OP(i32::from(t.op_alpha));
        rt.RenderTargetWriteMask = t.write_mask;
    }
    let first = g.blend.RenderTarget[0];
    g.blend.IndependentBlendEnable = g.blend.RenderTarget[1..targets.max(1)]
        .iter()
        .any(|rt| {
            (rt.BlendEnable, rt.SrcBlend, rt.DestBlend, rt.BlendOp, rt.SrcBlendAlpha, rt.DestBlendAlpha)
                != (first.BlendEnable, first.SrcBlend, first.DestBlend, first.BlendOp, first.SrcBlendAlpha, first.DestBlendAlpha)
                || rt.BlendOpAlpha != first.BlendOpAlpha
                || rt.RenderTargetWriteMask != first.RenderTargetWriteMask
        })
        .into();
    g.sample_mask = b.sample_mask;

    let d = &f.depth_raster;
    g.rasterizer = D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: D3D12_CULL_MODE(i32::from(d.cull)),
        FrontCounterClockwise: d.front_ccw.into(),
        DepthBias: d.depth_bias,
        DepthBiasClamp: d.depth_bias_clamp,
        SlopeScaledDepthBias: d.slope_scaled_depth_bias,
        DepthClipEnable: d.depth_clip.into(),
        ..Default::default()
    };
    let face = |s: &StencilFace| D3D12_DEPTH_STENCILOP_DESC {
        StencilFailOp: D3D12_STENCIL_OP(i32::from(s.fail)),
        StencilDepthFailOp: D3D12_STENCIL_OP(i32::from(s.depth_fail)),
        StencilPassOp: D3D12_STENCIL_OP(i32::from(s.pass)),
        StencilFunc: D3D12_COMPARISON_FUNC(i32::from(s.func)),
    };
    g.depth = D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: d.depth_enable.into(),
        DepthWriteMask: if d.depth_write { D3D12_DEPTH_WRITE_MASK_ALL } else { D3D12_DEPTH_WRITE_MASK_ZERO },
        DepthFunc: D3D12_COMPARISON_FUNC(i32::from(d.depth_func)),
        StencilEnable: d.stencil_enable.into(),
        StencilReadMask: d.read_mask,
        StencilWriteMask: d.write_mask,
        FrontFace: face(&d.front),
        BackFace: face(&d.back),
    };
    g.depth_bounds = false;

    // The names first: the elements point into them.
    g.names = b
        .elements
        .iter()
        .map(|e| CString::new(e.name.as_str()).expect("a name without NUL"))
        .collect();
    g.inputs = b
        .elements
        .iter()
        .zip(&g.names)
        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: e.semantic_index,
            Format: DXGI_FORMAT(crate::resource::pc_format(e.format) as i32),
            InputSlot: e.slot,
            AlignedByteOffset: e.offset,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(e.class as i32),
            InstanceDataStepRate: e.step_rate,
        })
        .collect();
    g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(if b.topology == 0 { 3 } else { i32::from(b.topology) });
    g.targets.NumRenderTargets = u32::from(b.rt_count);
    for (to, &from) in g.targets.RTFormats.iter_mut().zip(&b.rtv_formats).take(targets) {
        *to = DXGI_FORMAT(
            crate::resource::target_format(crate::resource::pc_format(u32::from(from))) as i32,
        );
    }
    g.depth_format = DXGI_FORMAT(crate::resource::pc_format(u32::from(b.dsv_format)) as i32);
    g.samples = DXGI_SAMPLE_DESC { Count: u32::from(b.sample_count), Quality: 0 };
    g
}

#[cfg(test)]
mod tests;

//! Opt-in compatibility hooks for known title builds.
//!
//! LOCAL: copied from vitutu1/leonida-perf crates/leonida-loader/src/hooks.rs, which ported it from
//! ZigZagBoi1/ScarlettPort (`runtime/victory`, GPL-3.0-or-later).
//! Only per-build offsets and short byte signatures live here (asset policy:
//! nothing of the title itself). Every hook checks the build's hash and the
//! exact bytes it replaces, and does nothing otherwise.

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// First 16 hex digits of the BLAKE3 of the Series X 1.0.2.1 executable.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// Whether `hash` is the 1.0.2.1 executable's.
pub(crate) fn is_build_1_0_2_1(hash: &blake3::Hash) -> bool {
    hash.to_hex().starts_with(BUILD_1_0_2_1)
}

/// Environment variable for the watchdog hook: on unless `0`.
pub(crate) const NO_WATCHDOG_ENV: &str = "LEONIDA_NO_WATCHDOG";

/// Whether the watchdog hook applies, given [`NO_WATCHDOG_ENV`]'s value: always but for `0`, which leaves the
/// title's watchdog alone. Leonida: on by default, as trustno1-coder/VIctory-NVIDIA aee4c45a (through
/// KyleS98/VIctory-Neo b686df1, GPL-3.0) quiets the title's watchdog by default: a stall of the title's main thread
/// past 30 s (a long load, the driver compiling) is then not ended as a crash. Those ports set the watchdog's own
/// quit flag twice a second; the patches here (checked against the build and their bytes) skip its fault instead.
pub(crate) fn watchdog_disarmed(switch: Option<&str>) -> bool {
    switch.is_none_or(|value| value.trim() != "0")
}

/// One code patch: `rva` must hold exactly `expect` before `new` is written.
pub(crate) struct Patch<'a> {
    pub(crate) what: &'static str,
    pub(crate) rva: usize,
    pub(crate) expect: &'a [u8],
    pub(crate) new: &'a [u8],
}

/// The title's watchdog thread ends the process on purpose when its main
/// thread has not advanced for about 30 one-second ticks. Two places do it:
/// the handler it calls (`mov dword ptr [0], imm32`) and, when the handler
/// returns or is unset, a fallback right after the call (`mov dword ptr [0],
/// 0; int3`). Jumping over the whole block returns the loop to its normal
/// path; the first patch makes the handler harmless if something else calls it.
const WATCHDOG: &[Patch<'static>] = &[
    Patch {
        what: "watchdog: skip the call and the fallback fault",
        rva: 0x2215c27,
        // mov rax, [rip + disp32] (the handler pointer)
        expect: &[0x48, 0x8B, 0x05, 0x1A, 0x07, 0xFA, 0x04],
        // jmp +0x18 (to the loop's normal continuation), then NOPs
        new: &[0xEB, 0x18, 0x90, 0x90, 0x90, 0x90, 0x90],
    },
    Patch {
        what: "watchdog: handler's deliberate fault",
        rva: 0x23cf683,
        expect: &[0xC7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xD4, 0x8B, 0x4D],
        // an eleven-byte NOP
        new: &[0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0, 0, 0, 0, 0],
    },
];

/// Applies the watchdog patches whose bytes match. Returns how many applied.
///
/// # Safety
/// `base` is the mapped image whose original BLAKE3 is `hash`, and no title
/// code is running yet.
pub(crate) unsafe fn disarm_watchdog(base: usize, hash: &blake3::Hash) -> usize {
    if !hash.to_hex().starts_with(BUILD_1_0_2_1) {
        return 0;
    }
    WATCHDOG
        .iter()
        // SAFETY: forwarded from this function's contract.
        .filter(|p| unsafe { apply(base, p) })
        .count()
}

/// Environment variable that pins the title's internal render scale
/// (`0.2..=1.0` of the output size). Testing lever, off by default.
pub(crate) const RENDER_SCALE_ENV: &str = "LEONIDA_RENDER_SCALE";
/// Environment variable that makes the title use its own temporal upscaler
/// on every console profile (Series S otherwise picks FSR).
pub(crate) const OWN_UPSCALER_ENV: &str = "LEONIDA_OWN_UPSCALER";
/// Leonida: environment variable for the title's own dynamic resolution (`0.2..=1.0` of the output size). The own
/// upscaler takes the larger of a minimum (2/3 as shipped) and the scale the title picks frame by frame;
/// [`RENDER_SCALE_ENV`] pins both to one value. This sets the minimum alone and leaves the title's choice above it,
/// so the title can render less in a heavy scene, as the console does (0.75 with a 2560x1440 output: 1080 to 1440
/// lines). A valid [`RENDER_SCALE_ENV`] wins over it.
pub(crate) const RENDER_SCALE_MIN_ENV: &str = "LEONIDA_RENDER_SCALE_MIN";

/// Leonida: environment variable that tops the title's output modes at 2560x1440 (Series X: the 3840x2160 row
/// of its mode table becomes 2560x1440, so it never finds a 4K mode and presents 1440p): [`OUTPUT_ENV`] with
/// `2560x1440`.
pub(crate) const OUTPUT_1440_ENV: &str = "LEONIDA_OUTPUT_1440";

/// Leonida: environment variable that sets the size of the title's largest output mode, `WIDTHxHEIGHT` (Series X:
/// `2560x1440`, or a wide one such as `5040x2160` or `3440x1440`). EXPERIMENTAL, not run yet: three places change
/// together ([`output_patches`], after VIctory's native 1440p profile as `runtime/src/display_profile.h` records
/// it). Alone, the mode row made the title stop at its own check at rva 0x247af2d a second after its window came
/// up (2026-11-27 runs, render scale 0.75 and 1.0 alike): what is left of the memory reserved for its scanout
/// buffers has to be under 2 MiB once they are made (`int3` when over), and the reservation was still the one for
/// 3840x2160.
pub(crate) const OUTPUT_ENV: &str = "LEONIDA_OUTPUT";

/// The title's table of output modes in `.rdata` (width, height, refresh, 1 per row: 720p, 936p, 1080p, 1440p,
/// 2160p, all 60 Hz): its last row, 3840x2160. The code that builds the mode list copies the rows, and the two
/// checks for a 4K output look 3840x2160 up in that list.
const OUTPUT_ROW: usize = 0x615c100;
/// `mov ecx, 0x4000000`: the bytes reserved for the scanout buffers off Series S (Series S takes another
/// immediate, by the `cmovne` after it).
const SCANOUT_RESERVATION: usize = 0x247ad4a;
/// `vmovsd xmm1, [rip + disp32]`: the Settings screen's viewport, read from a 3840x2160 pair of its own in `.data`.
const SETTINGS_VIEWPORT: usize = 0x58048d4;

/// The size [`OUTPUT_ENV`] asks for, if it is one the mode table can hold: even, 1280x720 to 7680x4320.
fn parse_output(text: &str) -> Option<(u32, u32)> {
    let (w, h) = text.trim().split_once(['x', 'X'])?;
    let (w, h): (u32, u32) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    ((1280..=7680).contains(&w) && (720..=4320).contains(&h) && w % 2 == 0 && h % 2 == 0).then_some((w, h))
}

/// The bytes the title reserves for its two scanout buffers of `width` x `height`: RGBA8 in the console's 64 KiB
/// tiling (128x128 texels a tile), together rounded up to 2 MiB. 0x4000000 for 3840x2160, the title's own figure.
fn scanout_pool_bytes(width: u32, height: u32) -> u32 {
    const TWO_MIB: u64 = 2 << 20;
    let tiles = u64::from(width.div_ceil(128)) * u64::from(height.div_ceil(128));
    ((tiles * 65536 * 2).div_ceil(TWO_MIB) * TWO_MIB) as u32
}

/// The patches for an output of `width` x `height` in place of 3840x2160: the mode row, the scanout
/// reservation that fits it, and the Settings viewport pointed at the mode row (it reads a pair of its own
/// otherwise). All three or none ([`apply_all`]).
fn output_patches(width: u32, height: u32) -> Vec<OwnedPatch> {
    let pair = |w: u32, h: u32| [w.to_le_bytes(), h.to_le_bytes()].concat();
    let reservation = |bytes: u32| [&[0xB9][..], &bytes.to_le_bytes()].concat();
    let viewport = (OUTPUT_ROW as i64 - (SETTINGS_VIEWPORT as i64 + 8)) as i32;
    vec![
        OwnedPatch {
            what: "output: the 3840x2160 mode row",
            rva: OUTPUT_ROW,
            expect: pair(3840, 2160),
            new: pair(width, height),
        },
        OwnedPatch {
            what: "output: the scanout buffers' reservation",
            rva: SCANOUT_RESERVATION,
            expect: reservation(scanout_pool_bytes(3840, 2160)),
            new: reservation(scanout_pool_bytes(width, height)),
        },
        OwnedPatch {
            what: "output: the Settings screen's viewport",
            rva: SETTINGS_VIEWPORT,
            expect: vec![0xC5, 0xFB, 0x10, 0x0D, 0x10, 0xF0, 0x13, 0x05],
            new: [&[0xC5, 0xFB, 0x10, 0x0D][..], &viewport.to_le_bytes()].concat(),
        },
    ]
}

/// A patch whose bytes are computed at load time.
struct OwnedPatch {
    what: &'static str,
    rva: usize,
    expect: Vec<u8>,
    new: Vec<u8>,
}

impl OwnedPatch {
    fn borrowed(&self) -> Patch<'_> {
        Patch { what: self.what, rva: self.rva, expect: &self.expect, new: &self.new }
    }
}

/// Leonida: the title's memory pools come from a table of nine sizes per console (`.rdata`, the row at 0x6186250 for
/// Series S and the one 0x50 on for the other consoles, copied at start by the function at 0x1e1ced0). Each row is
/// 8 bytes, then its nine sizes of 8 bytes each from +8 (the copy reads `[row + 0x8]`), so the third size, at
/// 0x6186268 for Series S, is the pool whose allocator (`.data` 0x71c2808, made at 0x1e1d418) the render targets come from: 1277 MiB on
/// Series S, 2199 MiB on the others. A Series S render scale above its own 2/3 does not fit it: at 1.0 an
/// allocation of 1 MiB (64 KiB aligned) fails at the first pipelines and the allocator, which treats a failure as
/// fatal, stops the title at its breakpoint (0x2219650, called from 0x4fac40e). Given the other consoles' size, it
/// fits. With [`SERIES_S_TRANSIENT_HEAP`] too, Series S at 1080p ran five minutes into the world (RTX 3060,
/// 2026-12-01), where before both it stopped as soon as it started.
const SERIES_S_TARGET_POOL: Patch<'static> = Patch {
    what: "Series S: the render-target pool as large as the other consoles'",
    rva: 0x6186268,
    expect: &[0x00, 0x00, 0xD0, 0x4F, 0x00, 0x00, 0x00, 0x00],
    new: &[0x00, 0x00, 0x70, 0x89, 0x00, 0x00, 0x00, 0x00],
};

/// The second Series S budget such a scale outgrows: a heap counted in 64 KiB pages, 0x1290 (297 MiB) on Series S
/// and 0x2c60 (710 MiB) on the others (`mov eax, 0x1290` then a `cmovne` at 0x1d488ac, in the function at 0x1d488a0
/// that the start at 0x5b056a0 keeps in `.data` 0x75eaeb8). The check at 0x2473e83 compares a resource's size with it
/// and stops the title at the breakpoint at 0x2473e88 when it is larger: at scale 1.0 a size of 432 MiB, once the
/// pool above was large enough. Given the other consoles' count, it fits.
const SERIES_S_TRANSIENT_HEAP: Patch<'static> = Patch {
    what: "Series S: the 64 KiB-page heap as large as the other consoles'",
    rva: 0x1d488ac,
    expect: &[0xB8, 0x90, 0x12, 0x00, 0x00],
    new: &[0xB8, 0x60, 0x2C, 0x00, 0x00],
};

/// The Series S budgets a scale above its own 2/3 outgrows, given the other consoles' sizes.
const SERIES_S_LARGER: [&Patch<'static>; 2] = [&SERIES_S_TARGET_POOL, &SERIES_S_TRANSIENT_HEAP];

/// Whether the highest scale the title can render at needs [`SERIES_S_LARGER`]: one above Series S' own 2/3
/// (`apply_levers` says which scale that is).
fn needs_series_s_larger(scale: f32) -> bool {
    scale > 2.0 / 3.0 + 1e-3
}

/// Writes [`SERIES_S_LARGER`] into the image at `base` when `scale` needs it: both budgets or neither, so a build
/// where one place differs keeps the console's own pair. Returns how many places were written.
///
/// # Safety
/// As `disarm_watchdog`.
unsafe fn series_s_budgets(base: usize, scale: f32) -> usize {
    if !needs_series_s_larger(scale) {
        return 0;
    }
    let pair: Vec<OwnedPatch> = SERIES_S_LARGER
        .iter()
        .map(|p| OwnedPatch { what: p.what, rva: p.rva, expect: p.expect.to_vec(), new: p.new.to_vec() })
        .collect();
    // SAFETY: forwarded from this function's contract.
    unsafe { apply_all(base, &pair) }
}

// Leonida: the Series S profile's output at 2560x1440 or 3840x2160 (`LEONIDA_SERIES_S_OUTPUT`,
// `crate::series_s_output`), after Darner (TrustNo1/Darner, GPL-3.0-or-later) commits f3080a5, d55c9fd, cb07682 by
// Jesper-Andersson (`apps/darner/src/native_1440p.rs`: `UI_POOL_S`, `SETTINGS_COPY`, `SETTINGS_CAVE`,
// `settings_cave_bytes`, `ui_pool_s_bytes`). Offsets and Darner's hash of the stock bytes only: the store is read from
// the player's image at load time and checked against that hash before anything is written.

/// `mov eax, 0x5200000`: Series S' size of the pool [`SCANOUT_RESERVATION`] sizes for the other consoles (the
/// `cmovne` after it takes this one on Series S). Darner: two 3840x2160 legacy UI surfaces and two UI targets of the
/// output's size, which Series S' 82 MiB holds at 1920x1080 only.
const UI_POOL_S: usize = 0x247ad45;
/// The settings collection's copy (the function at 0x1d70750), which every store of the title's settings goes
/// through: its last store of the video block and the `vzeroupper` after it. The video settings start at the
/// collection's +0x450: the legacy UI flag at +0x638 (byte), the legacy UI size at +0x63c/+0x640 and the output size
/// at +0x654/+0x658 (Darner's reading).
const SETTINGS_STORE: usize = 0x1d70b98;
const SETTINGS_STORE_LEN: usize = 11;
/// BLAKE3 (hex) of the [`SETTINGS_STORE_LEN`] stock bytes at [`SETTINGS_STORE`], Darner's `STOCK_SETTINGS_COPY`.
const SETTINGS_STORE_STOCK: &str = "9d8829e6720f7624fd7004b8905ccfd6e1d9c6610ec186100f8350e091344038";
/// `int3` padding between two functions, inside the mapped code (60 bytes from 0x55ff284): the code the store jumps
/// to.
const SETTINGS_CAVE: usize = 0x55ff285;
const SETTINGS_CAVE_LEN: usize = 59;

/// The Series S UI pool for a `width` x `height` output: two 3840x2160 legacy surfaces and two targets of the output,
/// each pair to 2 MiB ([`scanout_pool_bytes`]). 0x5200000 at 1920x1080 (Series S' own), 0x5E00000 at 2560x1440,
/// 0x8000000 at 3840x2160 (Darner's `ui_pool_s_bytes`).
fn series_s_ui_pool(width: u32, height: u32) -> u32 {
    scanout_pool_bytes(3840, 2160) + scanout_pool_bytes(width, height)
}

/// The code at [`SETTINGS_CAVE`]: the store the jump replaced (as `vmovdqu`, the same store), then the three settings
/// as Series S' preset has them with a `width` x `height` output (legacy UI flag 1, legacy UI size 3840x2160), the
/// `vzeroupper`, and the jump back after the store. Darner's `settings_cave_bytes`.
fn settings_cave_code(width: u32, height: u32) -> Vec<u8> {
    let pair = |w: u32, h: u32| (u64::from(h) << 32 | u64::from(w)).to_le_bytes();
    let mut cave = Vec::with_capacity(SETTINGS_CAVE_LEN);
    cave.extend_from_slice(&[0xC5, 0xFE, 0x7F, 0x86, 0x38, 0x06, 0, 0]); // vmovdqu [rsi+0x638], ymm0
    cave.extend_from_slice(&[0xC6, 0x86, 0x38, 0x06, 0, 0, 0x01]); // mov byte [rsi+0x638], 1
    cave.extend_from_slice(&[0x48, 0xB8]); // mov rax, legacy UI size
    cave.extend_from_slice(&pair(3840, 2160));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x3C, 0x06, 0, 0]); // mov [rsi+0x63c], rax
    cave.extend_from_slice(&[0x48, 0xB8]); // mov rax, output size
    cave.extend_from_slice(&pair(width, height));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x54, 0x06, 0, 0]); // mov [rsi+0x654], rax
    cave.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper
    let back = (SETTINGS_STORE + SETTINGS_STORE_LEN) as i64 - (SETTINGS_CAVE + cave.len() + 5) as i64;
    cave.push(0xE9); // jmp back
    cave.extend_from_slice(&(back as i32).to_le_bytes());
    cave
}

/// `jmp` [`SETTINGS_CAVE`] and NOPs over the store.
fn settings_store_jump() -> Vec<u8> {
    let mut site = vec![0x90; SETTINGS_STORE_LEN];
    site[0] = 0xE9;
    let to = SETTINGS_CAVE as i64 - (SETTINGS_STORE + 5) as i64;
    site[1..5].copy_from_slice(&(to as i32).to_le_bytes());
    site
}

/// The patches for a Series S output of `width` x `height`, given the bytes `store` now at [`SETTINGS_STORE`]: `None`
/// when they are not the stock ones (Darner's hash). The UI pool, the code in the padding (which must be all `int3`)
/// and the jump to it; all or none ([`apply_all`]).
fn series_s_output_patches(store: &[u8], width: u32, height: u32) -> Option<Vec<OwnedPatch>> {
    if blake3::hash(store).to_hex().as_str() != SETTINGS_STORE_STOCK {
        return None;
    }
    let pool = |bytes: u32| [&[0xB8][..], &bytes.to_le_bytes()].concat();
    let mut code = settings_cave_code(width, height);
    code.resize(SETTINGS_CAVE_LEN, 0xCC);
    Some(vec![
        OwnedPatch {
            what: "Series S output: the UI pool for two targets of the output's size",
            rva: UI_POOL_S,
            expect: pool(series_s_ui_pool(1920, 1080)),
            new: pool(series_s_ui_pool(width, height)),
        },
        OwnedPatch {
            what: "Series S output: the settings code in the padding",
            rva: SETTINGS_CAVE,
            expect: vec![0xCC; SETTINGS_CAVE_LEN],
            new: code,
        },
        OwnedPatch {
            what: "Series S output: the settings store jumps to it",
            rva: SETTINGS_STORE,
            expect: store.to_vec(),
            new: settings_store_jump(),
        },
    ])
}

/// Writes the Series S `output` into the image at `base`: its patches, and at 3840x2160 the other consoles' budgets
/// ([`SERIES_S_LARGER`]), which Darner's 4K run needed past the title screen. Returns how many places were written;
/// 0 when the output's own patches could not all be written (then nothing is).
///
/// # Safety
/// As `disarm_watchdog`.
unsafe fn series_s_output(base: usize, output: crate::series_s_output::Output) -> usize {
    // SAFETY: the store is inside the mapped image of this build; only read here.
    let store = unsafe { std::slice::from_raw_parts((base + SETTINGS_STORE) as *const u8, SETTINGS_STORE_LEN) }.to_vec();
    let Some(mut patches) = series_s_output_patches(&store, output.width, output.height) else {
        tracing::warn!("{}: the settings store is not the stock one; the game's 1920x1080 stays", crate::series_s_output::ENV);
        return 0;
    };
    // At 3840x2160 the budgets go with the output: both or neither.
    if output.height > 1440 {
        patches.extend(
            SERIES_S_LARGER
                .iter()
                .map(|p| OwnedPatch { what: p.what, rva: p.rva, expect: p.expect.to_vec(), new: p.new.to_vec() }),
        );
    }
    // SAFETY: forwarded from this function's contract.
    unsafe { apply_all(base, &patches) }
}

/// The upscaler choice: `mov eax, 6` (own upscaler) then `cmovne eax, ecx`
/// (FSR when the profile asks for it). NOPing the cmovne keeps 6.
const OWN_UPSCALER: Patch<'static> = Patch {
    what: "upscaler: always the title's own",
    rva: 0x7e9426,
    expect: &[0x0F, 0x45, 0xC1],
    new: &[0x0F, 0x1F, 0x00],
};

/// Leonida: environment variable that makes the title use its FidelityFX upscaler on every console profile
/// (Series X otherwise uses its own). Its upscale is then one `ffxDispatch` call, which DLSS or the stretch take
/// (`LEONIDA_UPSCALE`, `leonida-hle`'s `ffx.rs`) with the depth, motion vectors and jitter that frame generation
/// needs as well. [`OWN_UPSCALER_ENV`] wins over it.
pub(crate) const FSR_UPSCALER_ENV: &str = "LEONIDA_FSR_UPSCALER";

/// The upscaler choice again ([`OWN_UPSCALER`]), from two instructions earlier: `test al, al` asks whether the
/// console is a Series S (the device type, 6), and only then does the `cmovne` take ecx, which is 7 (FidelityFX)
/// when the title has that upscaler and 6 without it. `or al, 1` gives every console the Series S answer. Off
/// Series S the FidelityFX upscaler renders at scale 1.0 (its other load, [`FSR_LOAD_OTHER`]).
const FSR_UPSCALER: Patch<'static> = Patch {
    what: "upscaler: FidelityFX on every console",
    rva: 0x7e941f,
    expect: &[0x84, 0xC0, 0xB8, 0x06, 0, 0, 0, 0x0F, 0x45, 0xC1],
    new: &[0x0C, 0x01, 0xB8, 0x06, 0, 0, 0, 0x0F, 0x45, 0xC1],
};

/// The scale the FidelityFX upscaler loads on Series S, and where the constant is.
const FSR_SCALE_S: (f32, usize) = (2.0 / 3.0, 0x615d95c);
/// The scale it loads on the other consoles, and where the constant is.
const FSR_SCALE_OTHER: (f32, usize) = (1.0, 0x5fc6ed8);
/// The two loads, `vmovss xmm0, [rip + disp32]` (the next instruction at +8): Series S, the other consoles.
const FSR_LOAD_S: usize = 0x28ef6b2;
const FSR_LOAD_OTHER: usize = 0x28ef6a8;

/// Read-only float constants of this build usable as the FSR scale:
/// value, RVA. The two its loads read untouched are among them.
const FSR_SCALES: [(f32, usize); 8] = [
    (0.5, 0x5fc6edc),
    (0.4, 0x5fc6f90),
    (1.0 / 3.0, 0x615a240),
    (0.75, 0x6159b04),
    FSR_SCALE_S,
    FSR_SCALE_OTHER,
    (0.6, 0x615a220),
    (0.58, 0x61671d4),
];

/// Environment variable that also points the FidelityFX upscaler's maximum-size
/// vtable slot at its scaled-size function (`LEONIDA_FSR_MAX_SCALED=1`; off by default).
/// With that slot patched, Series X through FidelityFX (DLSS or stretch) below render
/// scale 1.0 stops drawing the world; leaving it off renders at the requested scale and
/// keeps the world lit.
pub(crate) const FSR_MAX_SCALED_ENV: &str = "LEONIDA_FSR_MAX_SCALED";

/// The render-scale patches for `scale`, with the image at `base`:
/// - the own upscaler's minimum scale (an immediate, 2/3 by default) set to
///   `scale` and its maximum made equal to the minimum (`vmaxss` → `vmovss`),
///   so the scale is fixed;
/// - FSR's scale (a load of 2/3 on Series S, another of 1.0 on the other consoles) pointed at a constant
///   equal to `scale`, when this build has one, and optionally its maximum size made the scaled
///   size (vtable slot 11 → slot 10's function) when `max_scaled` is set.
fn render_scale_patches(base: usize, scale: f32, fsr: bool, max_scaled: bool) -> Vec<OwnedPatch> {
    let mut patches = vec![
        OwnedPatch {
            what: "render scale: own upscaler minimum",
            rva: 0x28f1e7e,
            expect: vec![0xAB, 0xAA, 0x2A, 0x3F],
            new: scale.to_le_bytes().to_vec(),
        },
        OwnedPatch {
            what: "render scale: own upscaler maximum = minimum",
            rva: 0x28f1e87,
            expect: vec![0xC5, 0xFA, 0x5F, 0x86, 0x90, 0, 0, 0],
            new: vec![0xC5, 0xFA, 0x10, 0x86, 0x90, 0, 0, 0],
        },
    ];
    if !fsr {
        return patches;
    }
    match FSR_SCALES.iter().find(|(v, _)| (v - scale).abs() < 1e-3) {
        Some(&(_, constant)) => {
            let load = |at: usize, constant: usize| {
                let disp = (constant as i64 - (at as i64 + 8)) as i32;
                [&[0xC5, 0xFA, 0x10, 0x05][..], &disp.to_le_bytes()].concat()
            };
            for (what, at, stock) in [
                ("render scale: FSR scale", FSR_LOAD_S, FSR_SCALE_S.1),
                ("render scale: FSR scale off Series S", FSR_LOAD_OTHER, FSR_SCALE_OTHER.1),
            ] {
                // A load that reads this scale already stays as it is.
                if constant != stock {
                    patches.push(OwnedPatch { what, rva: at, expect: load(at, stock), new: load(at, constant) });
                }
            }
            if max_scaled {
                patches.push(OwnedPatch {
                    what: "render scale: FSR maximum = scaled size",
                    rva: 0x6300ba8,
                    expect: ((base + 0x28ef6f0) as u64).to_le_bytes().to_vec(),
                    new: ((base + 0x28ef680) as u64).to_le_bytes().to_vec(),
                });
            }
        }
        None => tracing::warn!(
            scale,
            "no FSR constant for this scale (1/3, 0.4, 0.5, 0.58, 0.6, 2/3, 0.75, 1); FSR keeps its own (use {OWN_UPSCALER_ENV}=1)"
        ),
    }
    patches
}

/// Leonida: environment variable of the longest step the title's game time takes in one frame, in milliseconds
/// (`100`, `125`, `200` or `250`; unset, `0` or `67`: the title's own 1/15 s).
pub(crate) const MAX_STEP_ENV: &str = "LEONIDA_SIM_MAX_STEP_MS";

/// The stock game timers step `clamp(real time, 1 / rate, 1/15 s)` a frame (+0x2226040, which the frame's own
/// timer at +0x22264d0 runs): a frame longer than 66.7 ms moves game time 66.7 ms, so below 15 frames a second,
/// and at every hitch longer than that, the world runs slower than the wall clock and the sound. The ceiling is
/// the constant at [`MAX_STEP_TITLE`], loaded in these two places (`vmovss xmm, [rip + disp32]`, the displacement
/// its last four bytes: xmm3 in the step, xmm0 in the frame's timer). After kylepelham/El1xr 9372c47f (GPL-3.0),
/// whose runs measured game time against the wall clock at 0.92 and 0.89 with the title's ceiling and 0.97 and
/// 0.98 with 100 ms; the places and constants are checked here against the 1.0.2.1 executable.
const MAX_STEP_LOADS: [(usize, [u8; 4]); 2] = [(0x2226045, [0xC5, 0xFA, 0x10, 0x1D]), (0x2226833, [0xC5, 0xFA, 0x10, 0x05])];

/// The title's ceiling of a frame's game step: its value and the `.rdata` constant that holds it.
const MAX_STEP_TITLE: (f32, usize) = (1.0 / 15.0, 0x6159ec0);

/// The ceilings that can be asked for: milliseconds, the value, and a constant of the image's `.rdata` that holds
/// it (constants the title has, so nothing is added to the image).
const MAX_STEPS: [(u32, f32, usize); 4] =
    [(100, 0.1, 0x6159dfc), (125, 0.125, 0x615a6b8), (200, 0.2, 0x6159f8c), (250, 0.25, 0x6159ca4)];

/// `vmovss xmm, [rip + disp32]` reads from the end of the eight-byte instruction.
fn step_load(at: usize, op: [u8; 4], target: usize) -> Vec<u8> {
    let disp = (target as i64 - (at as i64 + 8)) as i32;
    [&op[..], &disp.to_le_bytes()].concat()
}

/// The engine initializes its minimum step to 1/3000 s before the first tick. In the image file it is 1/30 s.
const MIN_STEP: usize = 0x6847660;
const NOMINAL_STEP: usize = 0x6849844;
const NOMINAL_STEP_LOADS: [(usize, [u8; 4]); 2] = [(0x222605a, [0xC5, 0xFA, 0x10, 0x25]), (0x2226854, [0xC5, 0xFA, 0x10, 0x0D])];

fn measured_frame_timing_patches() -> Vec<OwnedPatch> {
    let initial_min = (1.0f32 / 30.0).to_le_bytes().to_vec();
    let mut patches = vec![OwnedPatch {
        what: "game step: the timer's minimum before initialization",
        rva: MIN_STEP,
        expect: initial_min.clone(),
        new: initial_min,
    }];
    for (at, op) in NOMINAL_STEP_LOADS {
        patches.push(OwnedPatch {
            what: "game step: use the timer's minimum instead of the nominal step",
            rva: at,
            expect: step_load(at, op, NOMINAL_STEP),
            new: step_load(at, op, MIN_STEP),
        });
    }
    // The title's frame limiter compares the elapsed interval with its deadline. Fall through to the existing
    // completion path even if the frame is early, keeping its timestamps and return value. The device's frame
    // events still enforce the cap selected by the player, including changes made during play.
    patches.push(OwnedPatch {
        what: "frame pacing: leave the wait to the runtime's frame events",
        rva: 0x12062c,
        expect: vec![0x0F, 0x86, 0x85, 0x00, 0x00, 0x00],
        new: vec![0x90; 6],
    });
    patches
}

/// Let the runtime pace rendering and make the game and camera clocks use measured steps. The existing
/// maximum step still bounds hitches, and the separate script counter patch still guards its 60 FPS branch.
/// The measured floor comes from the repository's earlier `runtime/src/frame_step.h` at 2694497e8.
///
/// # Safety
/// As `disarm_watchdog`.
pub(crate) unsafe fn measured_frame_timing(base: usize, hash: &blake3::Hash) -> usize {
    if !is_build_1_0_2_1(hash) {
        return 0;
    }
    // SAFETY: forwarded from this function's contract.
    unsafe { apply_all(base, &measured_frame_timing_patches()) }
}

/// The ceiling `LEONIDA_SIM_MAX_STEP_MS` asks for: `Some(None)` for the title's own, `None` if not one of them.
fn parse_max_step(text: &str) -> Option<Option<(u32, f32, usize)>> {
    match text.trim() {
        "" | "0" | "67" => Some(None),
        v => {
            let ms = v.parse::<u32>().ok()?;
            MAX_STEPS.iter().copied().find(|s| s.0 == ms).map(Some)
        }
    }
}

/// The patches that make the title's game step stop at `value` seconds, the constant at `constant`: the title's
/// ceiling and the new one checked to hold their values (the same bytes put back), then the two loads pointed at
/// the new one. Applied all or none ([`apply_all`]).
fn max_step_patches(value: f32, constant: usize) -> Vec<OwnedPatch> {
    let mut patches = vec![
        OwnedPatch {
            what: "game step: the title's longest step is 1/15 s",
            rva: MAX_STEP_TITLE.1,
            expect: MAX_STEP_TITLE.0.to_le_bytes().to_vec(),
            new: MAX_STEP_TITLE.0.to_le_bytes().to_vec(),
        },
        OwnedPatch {
            what: "game step: the constant of the longest step asked for holds it",
            rva: constant,
            expect: value.to_le_bytes().to_vec(),
            new: value.to_le_bytes().to_vec(),
        },
    ];
    for (at, op) in MAX_STEP_LOADS {
        patches.push(OwnedPatch {
            what: "game step: a load of the longest step a frame",
            rva: at,
            expect: step_load(at, op, MAX_STEP_TITLE.1),
            new: step_load(at, op, constant),
        });
    }
    patches
}

/// Leonida: [`MAX_STEP_ENV`] for the 1.0.2.1 executable mapped at `base`. Returns how many places were written.
///
/// # Safety
/// As `disarm_watchdog`.
pub(crate) unsafe fn max_step(base: usize, hash: &blake3::Hash) -> usize {
    let Ok(text) = std::env::var(MAX_STEP_ENV) else {
        return 0;
    };
    let asked = match parse_max_step(&text) {
        Some(Some(asked)) => asked,
        Some(None) => return 0,
        None => {
            tracing::warn!(text, "{MAX_STEP_ENV} wants 100, 125, 200 or 250 (ms), or 0 for the title's 67");
            return 0;
        }
    };
    // Every image the loader maps comes here (the title's DLLs too); only the 1.0.2.1 executable has the places.
    if !is_build_1_0_2_1(hash) {
        tracing::debug!("{MAX_STEP_ENV}: not the 1.0.2.1 executable; nothing patched");
        return 0;
    }
    let (ms, value, constant) = asked;
    // SAFETY: forwarded from this function's contract.
    let applied = unsafe { apply_all(base, &max_step_patches(value, constant)) };
    tracing::info!(ms, applied, "the longest step the title's game time takes a frame ({MAX_STEP_ENV})");
    applied
}

/// Whether the "FSR maximum = scaled size" patch is opted in (`LEONIDA_FSR_MAX_SCALED=1`; off by default).
fn parse_fsr_max_scaled(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

fn fsr_max_scaled() -> bool {
    parse_fsr_max_scaled(std::env::var_os(FSR_MAX_SCALED_ENV).as_deref())
}

/// The scale `LEONIDA_RENDER_SCALE` asks for, if valid.
fn parse_scale(text: &str) -> Option<f32> {
    let v: f32 = text.trim().parse().ok()?;
    (0.2..=1.0).contains(&v).then_some(v)
}

/// Applies the resolution levers asked for in the environment
/// ([`RENDER_SCALE_ENV`], [`OWN_UPSCALER_ENV`], [`FSR_UPSCALER_ENV`], [`OUTPUT_ENV`]). Returns how many applied.
///
/// # Safety
/// As `disarm_watchdog`.
pub(crate) unsafe fn resolution_levers(base: usize, hash: &blake3::Hash) -> usize {
    let levers = Levers::from_env();
    if levers.is_empty() {
        return 0;
    }
    // Every image the loader maps comes here (the title's DLLs too); only
    // the 1.0.2.1 executable has the patched places.
    if !hash.to_hex().starts_with(BUILD_1_0_2_1) {
        tracing::debug!("resolution levers: not the 1.0.2.1 executable; nothing patched");
        return 0;
    }
    // SAFETY: forwarded from this function's contract.
    unsafe { apply_levers(base, &levers) }
}

/// The resolution levers the environment asks for, as [`resolution_levers`] reads them.
#[derive(Default)]
struct Levers {
    scale: Option<String>,
    min: Option<String>,
    own: bool,
    fsr: bool,
    output: Option<String>,
    /// Leonida: the Series S output `crate::series_s_output` decided on (`LEONIDA_SERIES_S_OUTPUT`).
    series_s: Option<crate::series_s_output::Output>,
}

impl Levers {
    fn from_env() -> Self {
        let set = |var: &str| std::env::var(var).ok().filter(|v| !v.trim().is_empty());
        Levers {
            scale: set(RENDER_SCALE_ENV),
            min: set(RENDER_SCALE_MIN_ENV),
            own: std::env::var_os(OWN_UPSCALER_ENV).is_some_and(|v| v != "0"),
            fsr: std::env::var_os(FSR_UPSCALER_ENV).is_some_and(|v| v == "1"),
            output: set(OUTPUT_ENV).or_else(|| {
                std::env::var_os(OUTPUT_1440_ENV).is_some_and(|v| v == "1").then(|| "2560x1440".to_owned())
            }),
            series_s: crate::series_s_output::asked(),
        }
    }

    fn is_empty(&self) -> bool {
        self.scale.is_none() && self.min.is_none() && !self.own && !self.fsr && self.output.is_none() && self.series_s.is_none()
    }
}

/// Writes `levers` into the 1.0.2.1 image at `base`. Returns how many places were written.
///
/// # Safety
/// As `disarm_watchdog`.
unsafe fn apply_levers(base: usize, levers: &Levers) -> usize {
    let Levers { scale, min, own, fsr, output, series_s } = levers;
    let (own, fsr) = (*own, *fsr);
    let mut applied = 0;
    // Leonida: the Series S output first. Written, its scene scale (at most 1280x720) is the pinned scale, in place of
    // any asked for; not written, nothing of it is and the scale asked for stays.
    let mut scale = scale.clone();
    if let Some(out) = series_s {
        // SAFETY: forwarded from this function's contract.
        let done = unsafe { series_s_output(base, *out) };
        if done > 0 {
            let (w, h) = out.scene();
            tracing::warn!(
                width = out.width,
                height = out.height,
                scale = out.scale,
                "Series S output: experimental, the title outputs this size from a scene of {w}x{h} ({})",
                crate::series_s_output::ENV
            );
            scale = Some(out.scale.to_string());
        }
        applied += done;
    }
    let pinned_scale = scale.as_deref().and_then(parse_scale);
    let pinned = pinned_scale.is_some();
    if let Some(text) = output {
        match parse_output(text) {
            // The title's own output.
            Some((3840, 2160)) => {}
            Some((width, height)) => {
                tracing::warn!(width, height, "{OUTPUT_ENV}: experimental, the title's largest output mode is changed");
                // SAFETY: forwarded from this function's contract.
                applied += unsafe { apply_all(base, &output_patches(width, height)) };
            }
            None => tracing::warn!(text, "{OUTPUT_ENV} wants WIDTHxHEIGHT, even, from 1280x720 to 7680x4320"),
        }
    }
    if own {
        if fsr {
            tracing::warn!("{OWN_UPSCALER_ENV} and {FSR_UPSCALER_ENV} are both set: the title's own upscaler it is");
        }
        // SAFETY: forwarded from this function's contract.
        applied += usize::from(unsafe { apply(base, &OWN_UPSCALER) });
    } else if fsr {
        // SAFETY: forwarded from this function's contract.
        applied += usize::from(unsafe { apply(base, &FSR_UPSCALER) });
    }
    if let Some(text) = &scale {
        match parse_scale(text) {
            Some(scale) => {
                // With the own upscaler forced, FSR is left as it is.
                for p in render_scale_patches(base, scale, !own, fsr_max_scaled()) {
                    // SAFETY: forwarded from this function's contract.
                    applied += usize::from(unsafe { apply(base, &p.borrowed()) });
                }
            }
            None => tracing::warn!(text, "{RENDER_SCALE_ENV} wants a number in 0.2..=1.0"),
        }
    }
    let mut dynamic = false;
    if let Some(text) = min.as_ref().filter(|_| !pinned) {
        match parse_scale(text) {
            Some(min) => {
                dynamic = true;
                // The minimum alone (the first of the render-scale patches); the title's own choice stays above it.
                if let Some(p) = render_scale_patches(base, min, false, false).into_iter().next() {
                    // SAFETY: forwarded from this function's contract.
                    let done = unsafe { apply(base, &p.borrowed()) };
                    applied += usize::from(done);
                    tracing::info!(min, applied = done, "the title's own dynamic resolution: its lowest render scale set, the scale above it left to the title ({RENDER_SCALE_MIN_ENV})");
                }
            }
            None => tracing::warn!(text, "{RENDER_SCALE_MIN_ENV} wants a number in 0.2..=1.0"),
        }
    }
    // Series S' budgets, for the highest scale the title can render at. A pinned scale is that scale. Otherwise the
    // title's own dynamic resolution rises up to its maximum, max(minimum, 1.0) on Series S (the minimum stored at
    // 0x28f1e78, the maximum's `vmaxss` at 0x28f1e87, 1.0 from 0x1fb4300 there and 2/3 elsewhere), so with its
    // upscaler forced or a lowest scale asked for the ceiling is 1.0 whatever the lowest. Only Series S' budgets
    // change: the other consoles' hold any of these already.
    let ceiling = pinned_scale.or_else(|| (own || dynamic).then_some(1.0));
    if let Some(top) = ceiling {
        // SAFETY: forwarded from this function's contract.
        applied += unsafe { series_s_budgets(base, top) };
    }
    applied
}

/// Applies `patches` if every one of them finds its bytes, and none of them otherwise. Returns how many were
/// written.
///
/// # Safety
/// As `disarm_watchdog`.
unsafe fn apply_all(base: usize, patches: &[OwnedPatch]) -> usize {
    let there = |p: &OwnedPatch| {
        // SAFETY: the offset is inside the mapped image of this exact build; only read here.
        let now = unsafe { std::slice::from_raw_parts((base + p.rva) as *const u8, p.expect.len()) };
        now == p.expect && p.new.len() == p.expect.len()
    };
    if let Some(missing) = patches.iter().find(|p| !there(p)) {
        tracing::warn!(what = missing.what, "hooks skipped, all that go with it too: the bytes are not the expected ones");
        return 0;
    }
    let mut writable = Vec::with_capacity(patches.len());
    for p in patches {
        let at = (base + p.rva) as *mut u8;
        let mut old = 0;
        // SAFETY: the bytes were checked above and the image is mapped for the duration of the call.
        if unsafe { VirtualProtect(at as _, p.new.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            tracing::warn!(what = p.what, "hooks skipped: could not make every patch writable");
            break;
        }
        writable.push((at, p.new.len(), old));
    }
    let ready = writable.len() == patches.len();
    if ready {
        for (p, &(at, len, _)) in patches.iter().zip(&writable) {
            // SAFETY: each destination is validated and writable and the source is owned by the patch.
            unsafe { std::ptr::copy_nonoverlapping(p.new.as_ptr(), at, len) };
            tracing::info!(what = p.what, "hook applied");
        }
    }
    // Several patches can share a page. Undo protection changes in reverse order.
    for (at, len, old) in writable.into_iter().rev() {
        let mut ignored = 0;
        // SAFETY: these are the ranges just made writable.
        unsafe {
            VirtualProtect(at as _, len, old, &mut ignored);
            if ready {
                FlushInstructionCache(GetCurrentProcess(), at as _, len);
            }
        }
    }
    if ready { patches.len() } else { 0 }
}

/// Leonida: applies the game patches of `vipatch.rs` (after VI-Patch, `docs/vi_patch.md`) to the title's
/// executable mapped at `base`: 60 frames a second always, the others by their switches. Each place is found by
/// its pattern in the image's code (at the offset known for 1.0.2.1, or by a search in another build) and a patch
/// is written only if all its places are found. Returns how many places were changed.
///
/// # Safety
/// As `disarm_watchdog`; `info` is the image's.
pub(crate) unsafe fn game_patches(base: usize, info: &leonida_pe::ImageInfo) -> usize {
    use crate::vipatch;
    let mut writes = Vec::new();
    {
        // The image's code as it is mapped. The slices end with this block, before anything is written.
        let code: Vec<(usize, &[u8])> = info
            .sections
            .iter()
            .filter(|s| s.characteristics & vipatch::SCN_MEM_EXECUTE != 0)
            .filter(|s| {
                u64::from(s.rva) + u64::from(s.virtual_size) <= u64::from(info.size_of_image)
            })
            .map(|s| {
                let (start, len) = (s.rva as usize, s.virtual_size as usize);
                // SAFETY: a section of the mapped image, readable, which nothing writes yet.
                let bytes = unsafe { std::slice::from_raw_parts((base + start) as *const u8, len) };
                (start, bytes)
            })
            .collect();
        for patch in vipatch::PATCHES.iter().filter(|p| p.wanted()) {
            match vipatch::plan(patch, &code) {
                Ok(places) => writes.extend(places),
                Err(miss) => tracing::warn!(patch = patch.name, "game patch not applied: {miss}"),
            }
        }
    }
    writes
        .iter()
        .filter(|w| {
            let p = Patch {
                what: w.what,
                rva: w.rva,
                expect: &w.expect,
                new: w.new,
            };
            // SAFETY: forwarded from this function's contract; the place is in the image's code.
            unsafe { apply(base, &p) }
        })
        .count()
}

/// # Safety
/// See `disarm_watchdog`.
pub(crate) unsafe fn apply(base: usize, p: &Patch<'_>) -> bool {
    let at = (base + p.rva) as *mut u8;
    // SAFETY: the offset is inside the mapped image of this exact build (.text, or .rdata for the mode table).
    let now = unsafe { std::slice::from_raw_parts(at, p.expect.len()) };
    if now != p.expect || p.new.len() != p.expect.len() {
        tracing::warn!(what = p.what, "hook skipped: the bytes are not the expected ones");
        return false;
    }
    let mut old = 0;
    // SAFETY: changing the protection of those bytes only, restored below.
    if unsafe { VirtualProtect(at as _, p.new.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return false;
    }
    // SAFETY: writable now; the bytes are the ones checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(p.new.as_ptr(), at, p.new.len());
        VirtualProtect(at as _, p.new.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as _, p.new.len());
    }
    tracing::info!(what = p.what, "hook applied");
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_watchdog_is_quieted_unless_told_not_to() {
        assert!(watchdog_disarmed(None));
        assert!(watchdog_disarmed(Some("1")));
        assert!(watchdog_disarmed(Some("")));
        assert!(!watchdog_disarmed(Some("0")));
        assert!(!watchdog_disarmed(Some(" 0 ")));
    }

    #[test]
    fn the_output_patches_change_the_mode_row_the_reservation_and_the_settings_viewport() {
        let pair = |b: &[u8]| {
            (u32::from_le_bytes(b[0..4].try_into().unwrap()), u32::from_le_bytes(b[4..8].try_into().unwrap()))
        };
        let p = output_patches(2560, 1440);
        assert_eq!(p.len(), 3);
        assert_eq!((p[0].rva, pair(&p[0].expect), pair(&p[0].new)), (0x615c100, (3840, 2160), (2560, 1440)));
        // mov ecx, imm32: the title's own 0x4000000 before, 240 tiles of 64 KiB twice, to 2 MiB, after.
        assert_eq!(p[1].expect, [0xB9, 0, 0, 0, 0x04]);
        assert_eq!(p[1].new, [0xB9, 0, 0, 0xE0, 0x01]);
        // The viewport's load reads the mode row: its displacement from the next instruction.
        assert_eq!(p[2].new, [0xC5, 0xFB, 0x10, 0x0D, 0x24, 0x78, 0x95, 0x00]);
        assert_eq!(0x58048d4 + 8 + 0x957824, 0x615c100);
        assert!(p.iter().all(|p| p.new.len() == p.expect.len() && p.new != p.expect));
    }

    #[test]
    fn the_scanout_reservation_is_two_tiled_buffers_to_two_mib() {
        assert_eq!(scanout_pool_bytes(3840, 2160), 0x400_0000);
        assert_eq!(scanout_pool_bytes(2560, 1440), 0x1E0_0000);
        // 21:9 and 32:9 at the title's height, and a 3440x1440 monitor.
        assert_eq!(scanout_pool_bytes(5040, 2160), 0x560_0000);
        assert_eq!(scanout_pool_bytes(7680, 2160), 0x800_0000);
        assert_eq!(scanout_pool_bytes(3440, 1440), 0x2A0_0000);
    }

    #[test]
    fn output_sizes_are_even_and_within_the_mode_table() {
        assert_eq!(parse_output("5040x2160"), Some((5040, 2160)));
        assert_eq!(parse_output(" 2560X1440 "), Some((2560, 1440)));
        for wrong in ["", "2560", "2561x1440", "640x360", "9000x2160", "21:9", "x", "2560x"] {
            assert_eq!(parse_output(wrong), None, "{wrong:?}");
        }
    }

    #[test]
    fn the_fidelityfx_patch_gives_every_console_the_series_s_answer() {
        // test al, al -> or al, 1; the mov eax, 6 and the cmovne eax, ecx after it stay.
        assert_eq!(FSR_UPSCALER.expect[..2], [0x84, 0xC0]);
        assert_eq!(FSR_UPSCALER.new[..2], [0x0C, 0x01]);
        assert_eq!(FSR_UPSCALER.expect[2..], FSR_UPSCALER.new[2..]);
        // The own-upscaler patch is the cmovne of the same choice: one or the other.
        assert_eq!(FSR_UPSCALER.rva + 7, OWN_UPSCALER.rva);
        assert_eq!(FSR_UPSCALER.expect[7..], *OWN_UPSCALER.expect);
    }

    #[test]
    fn a_scale_one_of_the_fidelityfx_loads_reads_already_leaves_that_load() {
        let base = 0x7ff0_0000_0000;
        // 2/3 is Series S' own: only the other consoles' load changes.
        let p = render_scale_patches(base, 0.6667, true, false);
        assert_eq!(p.iter().map(|p| p.rva).collect::<Vec<_>>(), [0x28f1e7e, 0x28f1e87, FSR_LOAD_OTHER]);
        assert_eq!(p[2].expect, [0xC5, 0xFA, 0x10, 0x05, 0x28, 0x78, 0x6D, 0x03]);
        assert_eq!(FSR_LOAD_OTHER + 8 + 0x36d7828, FSR_SCALE_OTHER.1);
        let disp = i32::from_le_bytes(p[2].new[4..].try_into().unwrap());
        assert_eq!((FSR_LOAD_OTHER + 8).wrapping_add_signed(disp as isize), FSR_SCALE_S.1);
        // 1.0 is the other consoles' own: only Series S' load changes.
        let p = render_scale_patches(base, 1.0, true, false);
        assert_eq!(p.iter().map(|p| p.rva).collect::<Vec<_>>(), [0x28f1e7e, 0x28f1e87, FSR_LOAD_S]);
    }

    #[test]
    fn the_fidelityfx_maximum_patch_is_left_out_by_default() {
        use std::ffi::OsStr;
        assert!(!parse_fsr_max_scaled(None));
        assert!(!parse_fsr_max_scaled(Some(OsStr::new("0"))));
        assert!(parse_fsr_max_scaled(Some(OsStr::new("1"))));
        let base = 0x7ff0_0000_0000;
        let off = render_scale_patches(base, 0.6667, true, parse_fsr_max_scaled(None));
        assert!(!off.iter().any(|p| p.rva == 0x6300ba8));
        let on = render_scale_patches(base, 0.6667, true, parse_fsr_max_scaled(Some(OsStr::new("1"))));
        assert_eq!(on.iter().map(|p| p.rva).collect::<Vec<_>>(), [0x28f1e7e, 0x28f1e87, FSR_LOAD_OTHER, 0x6300ba8]);
    }

    /// With `LEONIDA_GAME_DIR` set to the folder of the Xbox package and the 1.0.2.1 executable in it: every
    /// place of the resolution levers holds the bytes expected, and every scale constant its value.
    #[test]
    fn the_resolution_places_are_in_the_retail_executable() {
        let Some(dir) = std::env::var_os("LEONIDA_GAME_DIR") else {
            eprintln!("SKIP: LEONIDA_GAME_DIR is not set");
            return;
        };
        let path = std::path::Path::new(&dir).join("game_scarlett_master.exe");
        let Ok(data) = std::fs::read(&path) else {
            eprintln!("SKIP: {} is not there", path.display());
            return;
        };
        if !is_build_1_0_2_1(&blake3::hash(&data)) {
            eprintln!("SKIP: not the 1.0.2.1 executable");
            return;
        }
        let info = leonida_pe::ImageInfo::parse(&data).expect("a PE image");
        let at = |rva: usize, len: usize| -> &[u8] {
            let s = info
                .sections
                .iter()
                .find(|s| (s.rva as usize..s.rva as usize + s.file_size as usize).contains(&rva))
                .unwrap_or_else(|| panic!("{rva:#x} is in no section's file bytes"));
            let offset = s.file_offset as usize + rva - s.rva as usize;
            &data[offset..offset + len]
        };
        for p in [&FSR_UPSCALER, &OWN_UPSCALER, &SERIES_S_TARGET_POOL, &SERIES_S_TRANSIENT_HEAP] {
            assert_eq!(at(p.rva, p.expect.len()), p.expect, "{}", p.what);
        }
        // The other consoles' row: what the Series S pool is given.
        assert_eq!(at(SERIES_S_TARGET_POOL.rva + 0x50, 8), SERIES_S_TARGET_POOL.new, "the other consoles' pool");
        // The image's base does not matter to these: the vtable slot (a relocated pointer) is left out.
        let scales = render_scale_patches(0, 0.5, true, true);
        for p in output_patches(2560, 1440).iter().chain(scales.iter().filter(|p| p.rva != 0x6300ba8)) {
            assert_eq!(at(p.rva, p.expect.len()), p.expect, "{}", p.what);
        }
        for (value, rva) in FSR_SCALES {
            assert_eq!(at(rva, 4), value.to_le_bytes(), "{value} at {rva:#x}");
        }
        for p in measured_frame_timing_patches() {
            assert_eq!(at(p.rva, p.expect.len()), p.expect, "{} at {:#x}", p.what, p.rva);
        }
        // The engine initializes the floor's destination before using it as a step.
        assert_eq!(at(0x2226196, 4), (1.0f32 / 3000.0).to_le_bytes());

        // The Series S output's places (Darner's): the stock settings store by its hash, free padding, Series S' pool.
        assert_eq!(blake3::hash(at(SETTINGS_STORE, SETTINGS_STORE_LEN)).to_hex().as_str(), SETTINGS_STORE_STOCK);
        assert!(at(SETTINGS_CAVE, SETTINGS_CAVE_LEN).iter().all(|b| *b == 0xCC), "the padding is int3");
        assert_eq!(at(UI_POOL_S, 5), [&[0xB8][..], &series_s_ui_pool(1920, 1080).to_le_bytes()].concat());
        // Through the levers, on the image laid out as mapped: the output, its scene scale, and at 2160 the budgets.
        let mapped = || {
            let mut image = vec![0u8; info.size_of_image as usize];
            for s in &info.sections {
                let n = (s.file_size as usize).min(s.virtual_size as usize);
                image[s.rva as usize..s.rva as usize + n].copy_from_slice(&data[s.file_offset as usize..s.file_offset as usize + n]);
            }
            image
        };
        for (w, h, scale, budgets) in [(2560, 1440, 0.5f32, false), (3840, 2160, 1.0 / 3.0, true)] {
            let mut image = mapped();
            let out = crate::series_s_output::Output { width: w, height: h, scale };
            let levers = Levers { series_s: Some(out), ..Default::default() };
            // SAFETY: a buffer of the image's size; only its bytes change.
            let applied = unsafe { apply_levers(image.as_mut_ptr() as usize, &levers) };
            assert!(applied >= 3 + 2 * usize::from(budgets), "{h}: {applied}");
            let size = u64::from_le_bytes(image[SETTINGS_CAVE + 34..SETTINGS_CAVE + 42].try_into().unwrap());
            assert_eq!((size as u32, (size >> 32) as u32), (w, h));
            assert_eq!(image[SETTINGS_STORE..SETTINGS_STORE + SETTINGS_STORE_LEN], settings_store_jump()[..]);
            assert_eq!(image[UI_POOL_S + 1..UI_POOL_S + 5], series_s_ui_pool(w, h).to_le_bytes());
            assert_eq!(image[0x28f1e7e..0x28f1e82], scale.to_le_bytes(), "the scene scale");
            let disp = i32::from_le_bytes(image[FSR_LOAD_S + 4..FSR_LOAD_S + 8].try_into().unwrap());
            let loaded = (FSR_LOAD_S + 8).wrapping_add_signed(disp as isize);
            assert!((f32::from_le_bytes(image[loaded..loaded + 4].try_into().unwrap()) - scale).abs() < 1e-3);
            for p in SERIES_S_LARGER {
                let now = &image[p.rva..p.rva + p.new.len()];
                assert_eq!(now, if budgets { p.new } else { p.expect }, "{h}: {}", p.what);
            }
        }

        // The optional ceiling is still applied independently of the measured step.
        for (_, value, constant) in MAX_STEPS {
            for p in max_step_patches(value, constant) {
                assert_eq!(at(p.rva, p.expect.len()), p.expect, "{} at {:#x}", p.what, p.rva);
            }
        }
    }

    /// Series S' own scale and those below it keep the console's budgets; any scale above it gets the larger pair.
    #[test]
    fn only_a_scale_above_series_s_own_grows_its_budgets() {
        for scale in [0.3333, 0.5, 0.6, 0.6667, 2.0 / 3.0] {
            assert!(!needs_series_s_larger(scale), "{scale}");
        }
        for scale in [0.75, 0.8, 1.0] {
            assert!(needs_series_s_larger(scale), "{scale}");
        }
        assert_eq!(u64::from_le_bytes(SERIES_S_TARGET_POOL.expect.try_into().unwrap()), 1277 << 20);
        assert_eq!(u64::from_le_bytes(SERIES_S_TARGET_POOL.new.try_into().unwrap()), 2199 << 20);
        // The heap's page counts: 297 MiB on Series S, 710 MiB on the others.
        let pages = |b: &[u8]| u32::from_le_bytes(b[1..5].try_into().unwrap()) as u64;
        assert_eq!(pages(SERIES_S_TRANSIENT_HEAP.expect), 0x1290);
        assert_eq!(pages(SERIES_S_TRANSIENT_HEAP.new), 0x2c60);
    }

    /// The budgets land in an image: both at a scale above 2/3, neither at Series S' own, and neither when one
    /// place holds other bytes (an image of zeros with the two places written, as far as the pool's place).
    #[test]
    fn the_series_s_budgets_are_written_both_or_neither() {
        let image = || {
            let mut bytes = vec![0u8; SERIES_S_TARGET_POOL.rva + 8];
            for p in SERIES_S_LARGER {
                bytes[p.rva..p.rva + p.expect.len()].copy_from_slice(p.expect);
            }
            bytes
        };
        let at = |bytes: &[u8], p: &Patch<'_>| bytes[p.rva..p.rva + p.expect.len()].to_vec();
        for (scale, written) in [(1.0, 2), (0.75, 2), (0.6667, 0), (0.5, 0)] {
            let mut bytes = image();
            // SAFETY: the buffer holds every place written; the patches only change bytes the buffer owns.
            let done = unsafe { series_s_budgets(bytes.as_mut_ptr() as usize, scale) };
            assert_eq!(done, written, "{scale}");
            for p in SERIES_S_LARGER {
                assert_eq!(at(&bytes, p), if written == 2 { p.new } else { p.expect }, "{scale}: {}", p.what);
            }
        }
        // The heap's place holds other bytes: the pool is left as it was too.
        let mut bytes = image();
        let heap = SERIES_S_TRANSIENT_HEAP.rva;
        bytes[heap] = 0x90;
        // SAFETY: as above.
        assert_eq!(unsafe { series_s_budgets(bytes.as_mut_ptr() as usize, 1.0) }, 0);
        assert_eq!(at(&bytes, &SERIES_S_TARGET_POOL), SERIES_S_TARGET_POOL.expect);
    }

    /// The levers give Series S its budgets for the highest scale the title can render at: a pinned one, else the
    /// 1.0 its own upscaler may rise to there. Run through `apply_levers`, as `resolution_levers` does after its
    /// checks, on an image of zeros with the two places written (as far as the FSR vtable slot the levers read).
    #[test]
    fn the_levers_give_series_s_its_budgets_for_the_highest_scale_it_can_reach() {
        let written = |levers: Levers| -> bool {
            let mut bytes = vec![0u8; 0x640_0000];
            for p in SERIES_S_LARGER {
                bytes[p.rva..p.rva + p.expect.len()].copy_from_slice(p.expect);
            }
            // SAFETY: the buffer holds every place the levers read or write; only its bytes change.
            unsafe { apply_levers(bytes.as_mut_ptr() as usize, &levers) };
            SERIES_S_LARGER.iter().all(|p| bytes[p.rva..p.rva + p.new.len()] == *p.new)
        };
        let s = |v: &str| Some(v.to_owned());
        // -Resolution 1080 and -Lowest 1080, with the own upscaler the launcher forces for both.
        assert!(written(Levers { scale: s("1"), own: true, ..Default::default() }));
        assert!(written(Levers { min: s("1"), own: true, ..Default::default() }));
        // -Lowest 720: the lowest is Series S' own 2/3, but the title may rise to 1.0 above it.
        assert!(written(Levers { min: s("0.6667"), own: true, ..Default::default() }));
        // The own upscaler alone (the F1 menu's OWN UPSCALER).
        assert!(written(Levers { own: true, ..Default::default() }));
        // A lowest scale alone (the F1 menu's LOWEST SCALE without OWN UPSCALER): the maximum is still
        // max(lowest, 1.0) there. One the levers refuse asks for nothing.
        assert!(written(Levers { min: s("0.6667"), ..Default::default() }));
        assert!(written(Levers { min: s("0.6667"), fsr: true, ..Default::default() }));
        assert!(!written(Levers { min: s("half"), ..Default::default() }));
        // A pinned scale at Series S' own 2/3 or below is the most the title renders at; a pinned scale wins over a
        // lowest one.
        assert!(!written(Levers { scale: s("0.6667"), own: true, ..Default::default() }));
        assert!(!written(Levers { scale: s("0.5"), min: s("1"), own: true, ..Default::default() }));
        // Neither the own upscaler nor a scale.
        assert!(!written(Levers { fsr: true, ..Default::default() }));
    }

    /// `resolution_levers`, as the loader calls it: it reads the levers from the environment and patches only the
    /// 1.0.2.1 executable (a hash that starts as that build's). The environment is set under a lock and put back.
    #[test]
    fn the_loader_entry_reads_the_environment_and_patches_only_that_build() {
        static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _held = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let vars = [
            RENDER_SCALE_ENV,
            RENDER_SCALE_MIN_ENV,
            OWN_UPSCALER_ENV,
            FSR_UPSCALER_ENV,
            OUTPUT_ENV,
            OUTPUT_1440_ENV,
        ];
        let saved: Vec<_> = vars.iter().map(std::env::var_os).collect();
        let set = |pairs: &[(&str, &str)]| {
            for v in vars {
                // SAFETY: the only test that changes these, under `ENV`; nothing else in this process sets them.
                unsafe { std::env::remove_var(v) };
            }
            for (v, value) in pairs {
                // SAFETY: as above.
                unsafe { std::env::set_var(v, value) };
            }
        };
        let mut prefix = [0u8; 32];
        prefix[..8].copy_from_slice(&[0xb9, 0x9f, 0x87, 0x6b, 0x74, 0xd4, 0xa7, 0x7f]);
        let build = blake3::Hash::from(prefix);
        let other = blake3::Hash::from([0u8; 32]);
        let written = |hash: &blake3::Hash| -> bool {
            let mut bytes = vec![0u8; 0x640_0000];
            for p in SERIES_S_LARGER {
                bytes[p.rva..p.rva + p.expect.len()].copy_from_slice(p.expect);
            }
            // SAFETY: the buffer holds every place the levers read or write; only its bytes change.
            unsafe { resolution_levers(bytes.as_mut_ptr() as usize, hash) };
            SERIES_S_LARGER.iter().all(|p| bytes[p.rva..p.rva + p.new.len()] == *p.new)
        };
        // -Resolution 1080 on Series S, as the launcher sets it.
        set(&[(RENDER_SCALE_ENV, "1"), (OWN_UPSCALER_ENV, "1")]);
        let (at_build, at_other) = (written(&build), written(&other));
        // Nothing asked for.
        set(&[]);
        let unasked = written(&build);
        for (v, value) in vars.iter().zip(saved) {
            // SAFETY: as above.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(v, value),
                    None => std::env::remove_var(v),
                }
            }
        }
        assert!(at_build, "the 1.0.2.1 executable with -Resolution 1080");
        assert!(!at_other, "another image");
        assert!(!unasked, "no lever set");
    }

    /// The game step's loads are pointed from the title's 1/15 s at the constant asked for, the displacement
    /// counted from the next instruction; the two constants are checked by bytes put back unchanged.
    #[test]
    fn the_game_step_loads_point_at_the_ceiling_asked_for() {
        assert_eq!(parse_max_step(""), Some(None));
        assert_eq!(parse_max_step("67"), Some(None));
        assert_eq!(parse_max_step(" 100 "), Some(Some((100, 0.1, 0x6159dfc))));
        assert_eq!(parse_max_step("150"), None);
        let p = max_step_patches(0.1, 0x6159dfc);
        assert_eq!(p.len(), 4);
        assert_eq!((p[0].rva, p[0].expect.as_slice()), (0x6159ec0, (1.0f32 / 15.0).to_le_bytes().as_slice()));
        assert_eq!(p[0].new, p[0].expect);
        assert_eq!((p[1].rva, p[1].expect.as_slice()), (0x6159dfc, 0.1f32.to_le_bytes().as_slice()));
        assert_eq!(p[1].new, p[1].expect);
        // The title's bytes at the two loads, and the displacements to 0.1 from +0x222604d and +0x222683b.
        assert_eq!(p[2].expect, [0xC5, 0xFA, 0x10, 0x1D, 0x73, 0x3E, 0xF3, 0x03]);
        assert_eq!(p[2].new, [0xC5, 0xFA, 0x10, 0x1D, 0xAF, 0x3D, 0xF3, 0x03]);
        assert_eq!(p[3].expect, [0xC5, 0xFA, 0x10, 0x05, 0x85, 0x36, 0xF3, 0x03]);
        assert_eq!(p[3].new, [0xC5, 0xFA, 0x10, 0x05, 0xC1, 0x35, 0xF3, 0x03]);
    }

    #[test]
    fn measured_steps_and_the_title_wait_are_patched_together() {
        let patches = measured_frame_timing_patches();
        let mut image = vec![0u8; 0x6847664];
        for p in &patches {
            image[p.rva..p.rva + p.expect.len()].copy_from_slice(&p.expect);
        }
        let read_i32 = |bytes: &[u8], at: usize| i32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!(0x2226062 + read_i32(&image, 0x222605e), 0x6849844);
        assert_eq!(0x222685c + read_i32(&image, 0x2226858), 0x6849844);

        let base = image.as_mut_ptr() as usize;
        let last = image[0x12062c];
        image[0x12062c] = 0;
        // SAFETY: the synthetic image holds every patch range.
        assert_eq!(unsafe { apply_all(base, &patches) }, 0);
        assert_eq!(0x2226062 + read_i32(&image, 0x222605e), 0x6849844);
        image[0x12062c] = last;
        // SAFETY: as above.
        assert_eq!(unsafe { apply_all(base, &patches) }, patches.len());
        assert_eq!(0x2226062 + read_i32(&image, 0x222605e), 0x6847660);
        assert_eq!(0x222685c + read_i32(&image, 0x2226858), 0x6847660);
        assert_eq!(&image[0x12062c..0x120632], &[0x90; 6]);
    }

    #[test]
    fn scales_outside_the_floor_are_refused() {
        assert_eq!(parse_scale("0.5"), Some(0.5));
        assert_eq!(parse_scale(" 1 "), Some(1.0));
        assert_eq!(parse_scale("0.1"), None);
        assert_eq!(parse_scale("1.5"), None);
        assert_eq!(parse_scale("half"), None);
    }

    #[test]
    fn half_scale_patches_both_upscalers() {
        let base = 0x7ff0_0000_0000;
        let p = render_scale_patches(base, 0.5, true, true);
        assert_eq!(p.len(), 5);
        assert_eq!(p[0].new, 0.5f32.to_le_bytes());
        // The FSR loads now read 0.5 at 0x5fc6edc: disp from the next instruction. Series S' (2/3 before), then
        // the other consoles' (1.0 before).
        assert_eq!(p[2].expect, [0xC5, 0xFA, 0x10, 0x05, 0xA2, 0xE2, 0x86, 0x03]);
        assert_eq!(p[2].new, [0xC5, 0xFA, 0x10, 0x05, 0x22, 0x78, 0x6D, 0x03]);
        assert_eq!(p[3].expect, [0xC5, 0xFA, 0x10, 0x05, 0x28, 0x78, 0x6D, 0x03]);
        assert_eq!(p[3].new, [0xC5, 0xFA, 0x10, 0x05, 0x2C, 0x78, 0x6D, 0x03]);
        assert_eq!(p[4].new, ((base + 0x28ef680) as u64).to_le_bytes());
        assert!(p.iter().all(|p| p.new.len() == p.expect.len()));
    }

    #[test]
    fn the_game_patches_are_written_into_the_code_of_an_image() {
        use crate::vipatch::{PATCHES, SCN_MEM_EXECUTE};
        // A made-up image: one section of code with the bytes each pattern names (its `??` as zeros), away
        // from the offsets known for the title, so each place is found by the search.
        let mut image = vec![0xCCu8; 0x3000];
        let mut places = Vec::new();
        for (i, (patch, site)) in PATCHES
            .iter()
            .flat_map(|p| p.sites.iter().map(move |s| (p, s)))
            .enumerate()
        {
            let bytes: Vec<u8> = site
                .pattern
                .split_ascii_whitespace()
                .map(|t| u8::from_str_radix(t, 16).unwrap_or(0))
                .collect();
            let at = 0x1010 + i * 0x100;
            image[at..at + bytes.len()].copy_from_slice(&bytes);
            let old = bytes[site.at..site.at + site.new.len()].to_vec();
            places.push((patch.wanted(), at + site.at, old, site.new));
        }
        let info = leonida_pe::ImageInfo {
            machine: leonida_pe::MACHINE_AMD64,
            characteristics: 0,
            timestamp: 0,
            subsystem: 0,
            dll_characteristics: 0,
            image_base: 0,
            size_of_image: image.len() as u32,
            entry_rva: 0,
            stack_reserve: 0,
            stack_commit: 0,
            sections: vec![leonida_pe::SectionInfo {
                name: ".text".to_owned(),
                rva: 0x1000,
                virtual_size: 0x2000,
                file_offset: 0,
                file_size: 0,
                characteristics: SCN_MEM_EXECUTE,
            }],
            imports: Vec::new(),
            delay_imports: Vec::new(),
            exports: Vec::new(),
            tls: None,
            has_relocations: false,
            has_exception_table: false,
            has_load_config: false,
            codeview: None,
        };
        // SAFETY: `image` is memory of ours of the size `info` says, and nothing else uses it.
        let applied = unsafe { game_patches(image.as_mut_ptr() as usize, &info) };
        assert_eq!(applied, places.iter().filter(|p| p.0).count());
        // The frame-rate patch has no switch: its two places at least.
        assert!(applied >= 2);
        for (wanted, at, old, new) in places {
            let now = &image[at..at + new.len()];
            assert_eq!(now, if wanted { new } else { &old[..] }, "{at:#x}");
        }
        // A second pass finds nothing to change: the patterns are gone where they were written.
        // SAFETY: as above.
        let again = unsafe { game_patches(image.as_mut_ptr() as usize, &info) };
        assert_eq!(again, 0);
    }

    /// The Series S UI pool by the formula: Series S' own at 1920x1080 and Darner's two sizes.
    #[test]
    fn the_series_s_ui_pool_fits_two_targets_of_the_output() {
        assert_eq!(series_s_ui_pool(1920, 1080), 0x520_0000);
        assert_eq!(series_s_ui_pool(2560, 1440), 0x5E0_0000);
        assert_eq!(series_s_ui_pool(3840, 2160), 0x800_0000);
        // The address of the immediate Series S takes, right before the other consoles' one.
        assert_eq!(UI_POOL_S + 5, SCANOUT_RESERVATION);
    }

    /// The store jumps into the padding, and the code there comes back right after the store, within the padding.
    #[test]
    fn the_settings_code_fits_its_padding_and_comes_back_after_the_store() {
        for (w, h) in [(2560, 1440), (3840, 2160)] {
            let code = settings_cave_code(w, h);
            assert!(code.len() <= SETTINGS_CAVE_LEN, "{}", code.len());
            let back = i32::from_le_bytes(code[code.len() - 4..].try_into().unwrap());
            assert_eq!((SETTINGS_CAVE + code.len()).wrapping_add_signed(back as isize), SETTINGS_STORE + SETTINGS_STORE_LEN);
            // The output size is the second 64-bit immediate: width low, height high.
            let size = u64::from_le_bytes(code[34..42].try_into().unwrap());
            assert_eq!((size as u32, (size >> 32) as u32), (w, h));
        }
        let jump = settings_store_jump();
        assert_eq!((jump.len(), jump[0]), (SETTINGS_STORE_LEN, 0xE9));
        let to = i32::from_le_bytes(jump[1..5].try_into().unwrap());
        assert_eq!((SETTINGS_STORE + 5).wrapping_add_signed(to as isize), SETTINGS_CAVE);
        assert!(jump[5..].iter().all(|b| *b == 0x90));
    }

    /// Bytes at the store that are not the stock ones (here zeros) give no patch at all, and through the levers
    /// nothing is written and the scale asked for stays.
    #[test]
    fn the_series_s_output_needs_the_stock_settings_store() {
        assert!(series_s_output_patches(&[0; SETTINGS_STORE_LEN], 2560, 1440).is_none());
        let mut bytes = vec![0u8; 0x640_0000];
        for p in SERIES_S_LARGER {
            bytes[p.rva..p.rva + p.expect.len()].copy_from_slice(p.expect);
        }
        let stock = bytes.clone();
        let out = crate::series_s_output::Output { width: 3840, height: 2160, scale: 1.0 / 3.0 };
        let levers = Levers { series_s: Some(out), ..Default::default() };
        // SAFETY: the buffer holds every place the levers read or write; only its bytes change.
        assert_eq!(unsafe { apply_levers(bytes.as_mut_ptr() as usize, &levers) }, 0);
        assert!(bytes == stock, "nothing written");
    }

    #[test]
    fn odd_scales_patch_only_the_own_upscaler() {
        assert_eq!(render_scale_patches(0, 0.55, true, false).len(), 2);
        assert_eq!(render_scale_patches(0, 0.5, false, false).len(), 2);
    }
}


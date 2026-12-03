//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

pub(crate) mod ahead;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    /// A buffer of its own, or the block [`Staging::piece`] is part of.
    buffer: ID3D12Resource,
    /// Where in `buffer` it begins (the footprints count from there).
    base: u64,
    /// Back in the pool with the last list that names it.
    _piece: Option<crate::pool::StagingPiece>,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    size: u64,
    data: *mut u8,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: leonida_formats::texture::Layout,
    /// Mips per array slice, of the title's texture.
    mips: u32,
    /// The first of them that is read and uploaded
    /// (`crate::resource::held_only`), the one the host copy begins at, and
    /// the bytes of title memory read.
    first: u32,
    level0: u32,
    read: usize,
    /// Which host copy it uploads into, and what that is told to hold.
    serial: u64,
    holds: Arc<crate::resource::Holds>,
    /// Made by the pass over textures picked by index, for one upload
    /// ([`once`]): read when the list is submitted, and never looked at again.
    once: std::sync::atomic::AtomicBool,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    /// Whether the guard may stand for a hash of this texture (LOCAL,
    /// fxceless #489): not for a video's picture planes, which the decoder
    /// writes through another view of the same pages.
    guard_view: bool,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// How many bytes of the texture's memory were mapped when a list last
    /// recorded an upload of it ([`fill_unlocked`]; 0: not asked).
    expected: std::sync::atomic::AtomicU64,
    /// Levels on demand (`crate::tiles`): the texture's host copy was made
    /// without memory of its own when the staging buffer was made.
    on_demand: bool,
    /// For such a texture: the levels that were the title's at the last
    /// detiling (a bit a level; the staging buffer holds zeros for the
    /// others), and what that was judged by ([`Staging::judgement`]).
    detiled: std::sync::atomic::AtomicU32,
    judged: [std::sync::atomic::AtomicU64; 2],
    /// For such a texture: when an upload last left a held level without
    /// tiles (`crate::host::moment`, never 0; 0: none did). The upload is
    /// recorded again about a second later if the card has room by then
    /// ([`upload`]).
    waiting: std::sync::atomic::AtomicU64,
    /// Recorded for a one-shot decoration bake (`BAKING`): submission-time
    /// refresh must wait for title memory to stop remapping
    /// (`title_memory_reading`) instead of taking `no_wait()` /
    /// `refresh_unlocked()` or the 30-frame partial-read throttle.
    exact: std::sync::atomic::AtomicBool,
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<Digest>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// Until this frame a guarded texture is hashed at every check: its
    /// first checks, and after the hash found a change the guard had not
    /// seen ([`hot_textures`]). 0: not checked under the guard yet.
    hot_until: u64,
    /// Looks behind the guard in a row (no write seen) that found the
    /// texture as it was ([`hash_backoff`]).
    quiet: u32,
}

/// Frames a guarded texture is hashed at every check from its first check,
/// and after the hash found a change the guard did not see.
const HOT_FRAMES: u64 = 64;

/// Every how many frames a partly mapped texture is read while the guards
/// see no write to it (reading around unmapped pages is slow).
const PARTIAL_EVERY: u64 = 30;

/// Whether a partly mapped texture last read in frame `at` is read again in
/// `frame`: once a frame while the guards see writes to it, else every
/// [`PARTIAL_EVERY`]th frame. A texture streamed into pages mapped with
/// another's bytes was read with those, and kept them for up to 30 frames
/// after its own texels landed: blocks of noise on the shirt of a close-up.
fn partial_due(at: Option<u64>, frame: u64, written: bool) -> bool {
    at.is_none_or(|at| if written { frame != at } else { frame >= at + PARTIAL_EVERY })
}

/// Whether a write the guards see makes a partly mapped texture read again
/// the next frame ([`partial_due`]; `LEONIDA_PARTIAL_WRITTEN=0`: every 30th
/// frame only, as before; `LEONIDA_AB` can turn it while the title runs).
/// After trustno1-coder/VIctory-NVIDIA dbba4ad7 (101Leafy, GPL-3.0, as this),
/// where it is off by default and was always on on 101Leafy's own branch.
fn partial_written() -> bool {
    crate::toggled!("LEONIDA_PARTIAL_WRITTEN")
}

/// LOCAL (wt5 build38, bodnjenie14 12457b43 "Bink video flickering"): after
/// the hash finds a change the guard did not see, the texture stays hot this
/// many frames (`LEONIDA_VIDEO_HOT_FRAMES`, 1,024 unless said; 64 before).
/// With 64 the intro video's ring slots went cold between their own changes
/// and showed frames from earlier again (wt5 r_fps2; the user confirmed
/// 1,024 fixed it). Only textures caught changing unseen get it, so the
/// world's static textures do not pay for it.
fn blind_hot_frames() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LEONIDA_VIDEO_HOT_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024)
    })
}

/// Whether a guarded texture whose memory the hash found changed although
/// the guard saw no write is hashed at every check for a while
/// ([`HOT_FRAMES`]), not every eighth frame. A title that writes such a
/// texture through another view of its pages (the guard sees none of it)
/// every frame, a video's frames in a ring of three, showed each one up
/// to eight frames late and in turns: the boot logo video and the loading
/// animation flickered between old and new pictures (fx-flicker run 1441:
/// the presented picture cycled through three, a new one every eight
/// frames). A texture also starts hot, for the ones written that way from
/// the start (the six-star screen of the first seconds, which the hash
/// never caught changing). `LEONIDA_TEXTURE_HOT=0`: every eighth frame
/// only, as before.
fn hot_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_TEXTURE_HOT").is_none_or(|v| v != "0"))
}

/// Whether a guarded texture the guard saw no write to, whose last
/// [`backoff_after`] looks behind the guard found it as it was, takes only one
/// of every [`backoff_every`] of its turns (`LEONIDA_TEXTURE_HASH_BACKOFF`, off
/// unless asked; `LEONIDA_AB` can turn it while the title runs). Standing at
/// one save a frame hashed 38 to 40 MB of guarded textures and found 0.0
/// changes the guard had not seen (run d69), in the 7 to 17 ms a frame the pass
/// over the heap's views spends on textures. A write the guard sees, a change
/// the hash finds, a partly mapped read, a hot texture and an exact refresh
/// start it over; so a write the guard misses to a quiet texture shows at most
/// `N` turns later than without it (128 frames with 16 and turns of 8), and
/// everything the guard sees is read at once, as before.
/// After kylepelham/El1xr d9fc89a4 (`VICTORY_TEXTURE_HASH_BACKOFF`, GPL-3.0).
fn hash_backoff() -> bool {
    crate::asked!("LEONIDA_TEXTURE_HASH_BACKOFF")
}

/// One turn in this many for a quiet texture ([`hash_backoff`];
/// `LEONIDA_TEXTURE_HASH_BACKOFF_N`, 16).
fn backoff_every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LEONIDA_TEXTURE_HASH_BACKOFF_N").ok().and_then(|v| v.trim().parse().ok()).filter(|&n: &u64| n > 1).unwrap_or(16)
    })
}

/// Looks in a row that found a texture as it was before it backs off
/// ([`hash_backoff`]; `LEONIDA_TEXTURE_HASH_BACKOFF_AFTER`, 4).
fn backoff_after() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("LEONIDA_TEXTURE_HASH_BACKOFF_AFTER").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u32).max(1)
    })
}

/// Whether the turn of the texture at `start` in `frame` is one a quiet
/// texture leaves out ([`hash_backoff`]): its turns, counted by the frame and
/// the address as the turns themselves are (`hash_every` frames apart), are
/// taken one in `every` once `quiet` reached `after`.
fn turn_skipped(frame: u64, start: usize, quiet: u32, after: u32, every: u64, hash_every: u64) -> bool {
    quiet >= after && !(frame.wrapping_add((start >> 16) as u64) / hash_every).is_multiple_of(every)
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<HashMap<usize, Arc<Staging>>>> = Mutex::new(None);

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    /// Made with the view, or for a pair copied from texture to texture ([`alias_direct`]) when
    /// a copy first goes through it; `None` inside if the host had none to give then.
    buffer: std::sync::OnceLock<Option<ID3D12Resource>>,
    /// The buffer's size and name.
    bytes: u64,
    name: String,
    /// Whether the host copies from the written texture's format to the view's ([`direct_pair`]).
    direct: bool,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
    /// For the copy's note and [`alias_line`]: width, height, parts and the two formats, and
    /// the bytes a copy moves.
    #[cfg(feature = "diagnostics")]
    what: (String, u64),
}

/// The buffer of a [`Through`]: `bytes` long, named `name`.
fn through_buffer(host: &crate::host::Host, bytes: u64, name: &str) -> Option<ID3D12Resource> {
    let buffer = host.uav_buffer(bytes)?;
    crate::host::name(&buffer, || name.to_owned());
    Some(buffer)
}

/// Whether the host copies a texture of format `written` into one of format `read` texel for
/// texel as they are, bits unchanged: of the pairs of other formats Direct3D has copied between
/// since 10.1 ("format conversion": R32_UINT or R32_SINT and R9G9B9E5_SHAREDEXP, the 64-bit
/// and 128-bit integer formats and the block-compressed ones) the first, which is what every
/// aliased view of the title's is (R32_UINT written, 42, read as R9G9B9E5, 67: 59 views of 20
/// sizes in a run of 2026-11-28).
fn direct_pair(written: i32, read: i32) -> bool {
    const R32_UINT: i32 = 42;
    const R32_SINT: i32 = 43;
    const R9G9B9E5: i32 = 67;
    matches!(written, R32_UINT | R32_SINT) && read == R9G9B9E5
}

/// Whether the copy behind an aliased view goes from texture to texture where the host copies
/// between the two formats ([`direct_pair`]), instead of through a buffer
/// (`LEONIDA_ALIAS_DIRECT=1`; off by default: through the buffer, as before; `LEONIDA_AB` can
/// name it). One copy of each part instead of two, no buffer of the texture's size on the card
/// for each view, and two changes of state fewer a copy.
fn alias_direct() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ALIAS_DIRECT.get() {
        return on;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("LEONIDA_ALIAS_DIRECT") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("LEONIDA_ALIAS_DIRECT"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`alias_direct`], for its thread only.
    pub(crate) static TEST_ALIAS_DIRECT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// A test's choice for [`alias_cast`], for its thread only.
    pub(crate) static TEST_ALIAS_CAST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Routes non-RT/non-DS UAV `R32_UINT`/`R32_SINT` host textures on this thread through
    /// `pool::texture_with_cast` (`CreatePlacedResource2`) for placed-casting GPU tests.
    pub(crate) static TEST_POOL_CAST_TARGETS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Reads of aliased views on this thread that recorded a fallback copy.
    pub(crate) static TEST_ALIAS_COPIES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The castable format list passed to `CreateCommittedResource3` and `CreatePlacedResource2`
/// for `R32_UINT` / `R32_SINT` textures read through placed `R9G9B9E5_SHAREDEXP` views.
pub(crate) const R9G9B9E5_CASTABLE: [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT; 1] = [
    windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
];

/// Whether an `R9G9B9E5` view placed in a shader-written `R32_UINT` or `R32_SINT` texture reads
/// that host texture in place through a castable-format view (`CreateCommittedResource3` or
/// `CreatePlacedResource2`), with no copy on the card and no host texture of its own
/// (`LEONIDA_ALIAS_CAST=0`: copied as before; `LEONIDA_AB` can name it).
pub(crate) fn alias_cast() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ALIAS_CAST.get() {
        return on;
    }
    crate::toggled!("LEONIDA_ALIAS_CAST")
}

/// Whether `R32_UINT` and `R32_SINT` host textures ask for `R9G9B9E5_SHAREDEXP` among their
/// castable formats when made: whenever [`alias_cast`] may be on (including while `LEONIDA_AB`
/// switches `LEONIDA_ALIAS_CAST` in turns).
pub(crate) fn alias_cast_create() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ALIAS_CAST.get() {
        return on;
    }
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit("LEONIDA_ALIAS_CAST").is_some() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_ALIAS_CAST").is_none_or(|v| v != "0"))
}

fn query_relaxed_format_casting(device: &ID3D12Device) -> bool {
    use windows::core::Interface;
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    let has_device10 = device.cast::<ID3D12Device10>().is_ok();
    // SAFETY: writes `options` of the given size.
    let ok = has_device10
        && unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
                .is_ok()
        };
    ok && options.EnhancedBarriersSupported.as_bool() && options.RelaxedFormatCastingSupported.as_bool()
}

/// Whether `device` supports `ID3D12Device10` relaxed format casting (`EnhancedBarriersSupported`
/// and `RelaxedFormatCastingSupported`); cached for the primary adapter and logged once.
pub(crate) fn relaxed_format_casting(device: &ID3D12Device) -> bool {
    static PRIMARY: std::sync::OnceLock<(i32, u32, bool)> = std::sync::OnceLock::new();
    // SAFETY: plain LUID query on a live device.
    let luid = unsafe { device.GetAdapterLuid() };
    let &(hi, lo, supported) = PRIMARY.get_or_init(|| {
        let supported = query_relaxed_format_casting(device);
        tracing::info!(supported, "relaxed format casting");
        (luid.HighPart, luid.LowPart, supported)
    });
    if (luid.HighPart, luid.LowPart) == (hi, lo) {
        supported
    } else {
        query_relaxed_format_casting(device)
    }
}

/// Whether `device` should create compatible `R32_UINT` / `R32_SINT` textures with
/// `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` in `pCastableFormats`.
pub(crate) fn castable_r9g9b9e5(device: &ID3D12Device) -> bool {
    alias_cast_create() && relaxed_format_casting(device)
}

/// Whether `desc` describes a single-sample, shader-readable `R32_UINT` or `R32_SINT`
/// 1D/2D/3D/array texture eligible for `R9G9B9E5_SHAREDEXP` relaxed format casting.
pub(crate) fn want_r9g9b9e5_cast(desc: &D3D12_RESOURCE_DESC) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_SINT, DXGI_FORMAT_R32_UINT};
    matches!(
        desc.Dimension,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D
    ) && desc.SampleDesc.Count <= 1
        && !desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        && !desc.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        && desc.Layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE
        && matches!(desc.Format, DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_SINT)
}

/// Widens a legacy `D3D12_RESOURCE_DESC` to `D3D12_RESOURCE_DESC1` with an empty mip region.
pub(crate) fn desc1_of(desc: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: Default::default(),
    }
}

/// Placement size and alignment for `desc` when placed with [`R9G9B9E5_CASTABLE`], trying
/// 4 KiB small-resource alignment first via `ID3D12Device12::GetResourceAllocationInfo3`
/// and falling back to default 64 KiB alignment.
pub(crate) fn r9g9b9e5_placed_allocation_info(
    device: &ID3D12Device,
    desc: &mut D3D12_RESOURCE_DESC,
) -> D3D12_RESOURCE_ALLOCATION_INFO {
    use windows::core::Interface;
    if let Ok(device12) = device.cast::<ID3D12Device12>() {
        let count = R9G9B9E5_CASTABLE.len() as u32;
        let fmt_ptr = R9G9B9E5_CASTABLE.as_ptr();
        desc.Alignment = u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT);
        let d1_small = desc1_of(desc);
        // SAFETY: `d1_small`, `count`, and `fmt_ptr` outlive the synchronous query.
        let info = unsafe {
            device12.GetResourceAllocationInfo3(0, 1, &d1_small, Some(&count), Some(&fmt_ptr), None)
        };
        if info.SizeInBytes != u64::MAX && info.Alignment == desc.Alignment {
            return info;
        }
        desc.Alignment = 0;
        let d1_default = desc1_of(desc);
        // SAFETY: as above.
        unsafe { device12.GetResourceAllocationInfo3(0, 1, &d1_default, Some(&count), Some(&fmt_ptr), None) }
    } else {
        desc.Alignment = 0;
        // SAFETY: plain query on a single valid `D3D12_RESOURCE_DESC`.
        unsafe { device.GetResourceAllocationInfo(0, &[*desc]) }
    }
}

/// Creates a committed texture with `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` in `pCastableFormats`
/// and `D3D12_BARRIER_LAYOUT_COMMON` (so legacy `ResourceBarrier` transitions continue to
/// work everywhere) when [`want_r9g9b9e5_cast`] and [`castable_r9g9b9e5`] hold, falling back
/// to `CreateCommittedResource` with `initial_state` otherwise.
///
/// # Safety
/// `heap`, `desc`, and any `clear` pointer must be valid for the call.
pub(crate) unsafe fn create_committed_r9g9b9e5_or_legacy(
    device: &ID3D12Device,
    heap: &D3D12_HEAP_PROPERTIES,
    heap_flags: D3D12_HEAP_FLAGS,
    desc: &D3D12_RESOURCE_DESC,
    initial_state: D3D12_RESOURCE_STATES,
    clear: Option<*const D3D12_CLEAR_VALUE>,
) -> windows::core::Result<(ID3D12Resource, bool)> {
    use windows::Win32::Foundation::E_OUTOFMEMORY;
    use windows::core::Interface;
    if want_r9g9b9e5_cast(desc)
        && castable_r9g9b9e5(device)
        && let Ok(device10) = device.cast::<ID3D12Device10>()
    {
        let desc1 = desc1_of(desc);
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: valid heap/resource descriptions and castable format slice; `made` is ours.
        let hr = unsafe {
            device10.CreateCommittedResource3(
                heap,
                heap_flags,
                &desc1,
                D3D12_BARRIER_LAYOUT_COMMON,
                clear,
                None::<&ID3D12ProtectedResourceSession>,
                Some(&R9G9B9E5_CASTABLE),
                &mut made,
            )
        };
        match (hr, made) {
            (Ok(()), Some(made)) => return Ok((made, true)),
            (Ok(()), None) => return Err(windows::core::Error::empty()),
            (Err(e), _) if e.code() == E_OUTOFMEMORY => return Err(e),
            (Err(e), _) => {
                once!(error = %e, ?desc, "CreateCommittedResource3 refused R9G9B9E5 castable list; falling back to CreateCommittedResource");
            }
        }
    }
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: forwarded from caller; `made` is ours.
    unsafe { device.CreateCommittedResource(heap, heap_flags, desc, initial_state, clear, &mut made)? };
    made.map(|m| (m, false)).ok_or_else(windows::core::Error::empty)
}

/// Creates a placed texture in `heap` at `offset` with `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` in
/// `pCastableFormats` and `D3D12_BARRIER_LAYOUT_COMMON` when [`want_r9g9b9e5_cast`] and
/// [`castable_r9g9b9e5`] hold, falling back to `CreatePlacedResource` with `initial_state`
/// when `allow_fallback` holds (or when casting is off / unsupported).
///
/// # Safety
/// `heap` must be a live heap with an unaliased range at `offset` fitting `desc`.
pub(crate) unsafe fn create_placed_r9g9b9e5_or_legacy(
    device: &ID3D12Device,
    heap: &ID3D12Heap,
    offset: u64,
    desc: &D3D12_RESOURCE_DESC,
    initial_state: D3D12_RESOURCE_STATES,
    clear: Option<*const D3D12_CLEAR_VALUE>,
    allow_fallback: bool,
) -> windows::core::Result<(ID3D12Resource, bool)> {
    use windows::Win32::Foundation::E_OUTOFMEMORY;
    use windows::core::Interface;
    if want_r9g9b9e5_cast(desc)
        && castable_r9g9b9e5(device)
        && let Ok(device10) = device.cast::<ID3D12Device10>()
    {
        let desc1 = desc1_of(desc);
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: caller guarantees `heap` + `offset` fit the castable allocation info; `made` is ours.
        let hr = unsafe {
            device10.CreatePlacedResource2(
                heap,
                offset,
                &desc1,
                D3D12_BARRIER_LAYOUT_COMMON,
                clear,
                Some(&R9G9B9E5_CASTABLE),
                &mut made,
            )
        };
        match (hr, made) {
            (Ok(()), Some(made)) => return Ok((made, true)),
            (Ok(()), None) => return Err(windows::core::Error::empty()),
            (Err(e), _) if !allow_fallback || e.code() == E_OUTOFMEMORY => return Err(e),
            (Err(e), _) => {
                once!(error = %e, ?desc, offset, "CreatePlacedResource2 refused R9G9B9E5 castable list; falling back to CreatePlacedResource");
            }
        }
    }
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: caller guarantees `heap` + `offset` fit `desc`; `made` is ours.
    unsafe { device.CreatePlacedResource(heap, offset, desc, initial_state, clear, &mut made)? };
    made.map(|m| (m, false)).ok_or_else(windows::core::Error::empty)
}

/// Since the last frame-rate line: reads of aliased views served in place through a castable
/// view on their source texture ([`alias_cast`]).
#[cfg(feature = "diagnostics")]
static ALIAS_CAST_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes one read of an aliased view served in place without a copy ([`alias_cast`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn alias_cast_counted() {
    ALIAS_CAST_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Since the last frame-rate line, for [`alias_line`]: reads of aliased views that asked for
/// their copy; those that needed none (the list had copied from this source and has not used
/// it otherwise since); copies at a list's first read of the view with the source as the list
/// found it, last read by the list, last written by it; and copies made again in a list with
/// the source last read, last written.
#[cfg(feature = "diagnostics")]
static ALIAS_COUNTS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// With [`alias_counting`], since the last frame-rate line and by view: what it is, its copies,
/// and its source's host texture.
#[cfg(feature = "diagnostics")]
static ALIAS_VIEWS: Mutex<Option<HashMap<usize, ((String, u64), u64, usize)>>> = Mutex::new(None);

/// With [`alias_counting`], by source's host texture: how often a list moved it to a state the
/// card writes it in (target, unordered access, copy or resolve destination) since the last
/// frame-rate line.
#[cfg(feature = "diagnostics")]
static ALIAS_SOURCES: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

/// The host states the card writes a texture in.
#[cfg(feature = "diagnostics")]
const WRITTEN_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;

/// Whether the copies behind aliased views are counted by view, with how often each source is
/// written (`LEONIDA_ALIAS_COUNT=1`, diagnostics; off by default: a lock for every change of a
/// texture's state to a written one).
#[cfg(feature = "diagnostics")]
pub(crate) fn alias_counting() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("LEONIDA_ALIAS_COUNT"))
}

/// A list moves host texture `texture` to the state `wanted` ([`HostList::transition`]): counted
/// if it is the source of an aliased view and the state one the card writes in.
#[cfg(feature = "diagnostics")]
pub(crate) fn alias_source_moved(texture: &ID3D12Resource, wanted: u32) {
    use windows::core::Interface;
    if wanted & WRITTEN_STATES == 0 || !alias_counting() {
        return;
    }
    if let Some(map) = ALIAS_SOURCES.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        && let Some(n) = map.get_mut(&(texture.as_raw() as usize))
    {
        *n += 1;
    }
}

/// A read of the aliased view `placed` asked for its copy from `from` ([`alias`]): `new_source`
/// and `before` as there.
#[cfg(feature = "diagnostics")]
fn alias_counted(placed: This, from: &ID3D12Resource, through: &Through, new_source: bool, before: Option<u32>) {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    let kind = match (new_source, before) {
        (false, None) => 1,
        (true, None) => 2,
        (true, Some(b)) if b & WRITTEN_STATES == 0 => 3,
        (true, Some(_)) => 4,
        (false, Some(b)) if b & WRITTEN_STATES == 0 => 5,
        (false, Some(_)) => 6,
    };
    ALIAS_COUNTS[0].fetch_add(1, Relaxed);
    ALIAS_COUNTS[kind].fetch_add(1, Relaxed);
    if kind == 1 || !alias_counting() {
        return;
    }
    let source = from.as_raw() as usize;
    {
        let mut views = ALIAS_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        let e = views
            .get_or_insert_with(HashMap::new)
            .entry(placed as usize)
            .or_insert_with(|| (through.what.clone(), 0, source));
        e.1 += 1;
        e.2 = source;
    }
    ALIAS_SOURCES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).entry(source).or_insert(0);
}

/// For the frame-rate line: what became of the reads of aliased views ([`ALIAS_COUNTS`]), and
/// with [`alias_counting`] the views copied most.
#[cfg(feature = "diagnostics")]
pub(crate) fn alias_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let cast = ALIAS_CAST_READS.swap(0, Relaxed) as f64 / frames;
    let c: [f64; 7] = std::array::from_fn(|i| ALIAS_COUNTS[i].swap(0, Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        if cast > 0.0 {
            tracing::info!("aliased views per frame: {cast:.1} read in place as castable views, 0.0 copied");
        }
        return;
    }
    tracing::info!(
        "aliased views per frame: {cast:.1} read in place, {:.1} asked for their copy and {:.1} needed none (their list had it); copies at a list's first read: \
         {:.1} with the source as the list found it, {:.1} with it last read by the list, {:.1} last written; copies again in a list: {:.1} \
         with the source last read, {:.1} last written",
        c[0], c[1], c[2], c[3], c[4], c[5], c[6]
    );
    if !alias_counting() {
        return;
    }
    let views = ALIAS_VIEWS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let written: HashMap<usize, u64> = {
        let mut sources = ALIAS_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
        sources.as_mut().map(|m| m.iter_mut().map(|(k, n)| (*k, std::mem::take(n))).collect()).unwrap_or_default()
    };
    let mut views: Vec<_> = views.into_iter().collect();
    views.sort_by_key(|(_, (what, copies, _))| std::cmp::Reverse(copies * what.1));
    let all: u64 = views.iter().map(|(_, (what, copies, _))| copies * what.1).sum();
    tracing::info!("  aliased views copied: {} of them, {:.1} MiB a frame", views.len(), all as f64 / frames / 1048576.0);
    for (view, ((what, bytes), copies, source)) in views.into_iter().take(40) {
        tracing::info!(
            "  aliased view {view:#x} {what} ({} KiB): {:.2} copies a frame; its source {source:#x} moved to a written state {:.2} times a frame",
            bytes >> 10,
            copies as f64 / frames,
            written.get(&source).copied().unwrap_or(0) as f64 / frames
        );
    }
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    // (All of its levels: the copy is level by level.)
    crate::resource::want_level(placed, 0);
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) => through.clone(),
            None => {
                // SAFETY: live textures.
                let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                let name = format!(
                    "alias copy {}x{} f{} to f{}",
                    of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                );
                // (A pair copied from texture to texture ([`alias_direct`]) gets its buffer
                // when a copy first goes through one.)
                let direct = direct_pair(of_from.Format.0, of_to.Format.0);
                let buffer = std::sync::OnceLock::new();
                if !(direct && alias_direct()) {
                    let Some(made) = through_buffer(host, bytes[0], &name) else {
                        return false;
                    };
                    let _ = buffer.set(Some(made));
                }
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    buffer,
                    bytes: bytes[0],
                    name,
                    direct,
                    parts: of_written.into_iter().zip(of_read).collect(),
                    #[cfg(feature = "diagnostics")]
                    what: (
                        format!(
                            "{}x{}x{parts}:f{}>f{}",
                            of_from.Width, of_from.Height, of_from.Format.0, of_to.Format.0
                        ),
                        bytes[0],
                    ),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    // Timing experiment (`LEONIDA_AB=<s>,LEONIDA_EXP_NO_ALIAS_COPY`): no copy is recorded while it
    // is on (the views show what they were last given), so a phase's frame time against the next
    // one's says what the copies cost the card. For timing only: the light read through such
    // views stands still while it is on.
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("LEONIDA_EXP_NO_ALIAS_COPY").unwrap_or(false) {
        return true;
    }
    // An upload from title memory can have already used this view. Only
    // a copy from the same GPU source can satisfy this read.
    list.first_use(placed as usize);
    let new_source = list.alias_source_changed(to, from);
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    #[cfg(feature = "diagnostics")]
    alias_counted(placed, from, &through, new_source, before);
    if !new_source && before.is_none() {
        return true;
    }
    #[cfg(test)]
    TEST_ALIAS_COPIES.set(TEST_ALIAS_COPIES.get() + 1);
    card_writes(list, placed, to, None);
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    // Through the buffer, or from texture to texture ([`alias_direct`]; also where no buffer is
    // to be had for a pair that can go so: every other pair got its buffer with its view).
    let buffer = if through.direct && alias_direct() {
        None
    } else {
        through.buffer.get_or_init(|| through_buffer(host, through.bytes, &through.name)).as_ref()
    };
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "alias {}:{} of {source:?} into {placed:?}",
            if buffer.is_some() { "copy" } else { "direct" },
            through.what.0
        )
    });
    let Some(buffer) = buffer else {
        // SAFETY: an open list and live textures, the source in the copy source state and the
        // view's in the copy destination state; the two have the same parts of the same sizes.
        unsafe {
            for index in 0..through.parts.len() {
                list.list.CopyTextureRegion(&part(to, index), 0, 0, 0, &part(from, index), None);
            }
        }
        return alias_copied(list, source, before);
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(buffer, read, common)]);
    }
    list.keep(buffer);
    alias_copied(list, source, before)
}

/// The end of [`alias`], its copy recorded: `before`, the state the list had `source` in.
fn alias_copied(list: &HostList, source: This, before: Option<u32>) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`LEONIDA_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. A staging buffer that holds nothing
/// yet is filled with what is there all the same ([`fill_unlocked`]): a list
/// has recorded the upload from it by then.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a refresh that does not wait ([`no_wait`]) and finds a page
/// missing fills a staging buffer that was never filled from the pages that
/// are there (`LEONIDA_TEXTURE_FILL=0`: it was left as it was made).
///
/// Left for the next refresh, it was uploaded as it was: the upload is
/// recorded before the refresh, and a texture picked by index has no next
/// refresh (its staging buffer goes with the upload). A texture the title
/// holds only the smaller levels of is never all there, so whenever the
/// runtime was remapping at that moment, its levels became zeros on the
/// card, good ones too: of 16,135 textures a recorded frame's slots show,
/// 2,382 had zeros in the first level shown; 137 of that frame's 787 repeated
/// uploads put zeros over a filled level (run pic1-1; 68,700 refreshes left
/// in the 150 s of world of run play1).
fn fill_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_TEXTURE_FILL").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there; staging buffers
/// filled from the pages there ([`fill_unlocked`]), and of them those that
/// got less than was mapped (their slots are looked at again).
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        f(&mut read[..size])
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`LEONIDA_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn live_staging_bytes() -> u64 {
    STAGED[1].load(std::sync::atomic::Ordering::Relaxed)
}

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
        STAGED[1].fetch_sub(self.bytes, Relaxed);
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_mut() else {
        return;
    };
    if map.is_empty() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::residency::headroom());
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running.
    let (mut went, mut bytes) = (0u64, 0u64);
    map.retain(|_, s| {
        let keep = Arc::strong_count(s) > 1
            || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES);
        if !keep {
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(s.bytes, Relaxed);
            went += 1;
            bytes += s.bytes;
        }
        keep
    });
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let new = {
        let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        set.get_or_insert_with(Default::default).insert(resource as usize)
    };
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    // The copy reaches title memory with `LEONIDA_COPY_BACK` (`crate::texback`), but only for textures the title
    // fills: a texture the card renders to or an upscale writes (the black world of DLSS on Series X) is not copied
    // back, so the lead is looked for whatever that switch says.
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
pub(crate) fn host_wrote(resource: usize) -> bool {
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// Title textures a host copy or resolve wrote, by lists that were submitted
/// ([`host_write_listed`]): by texture, the list that wrote it ([`list_key`];
/// 0: more than one list did).
static WRITTEN_BY: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

/// A host list as [`WRITTEN_BY`] and [`PreludeUpload`] name it: by its
/// command list. The host list itself moves when the title's list hands it
/// over at submission (`crate::list::detach`); its command list does not.
fn list_key(list: &HostList) -> usize {
    windows::core::Interface::as_raw(&list.list) as usize
}

/// `list` records a host copy or resolve into the title texture `resource`,
/// whose host copy is `texture`: noted when the list is submitted, in the
/// order of its steps. ([`host_written`] is noted when the list records it,
/// and a list another thread recorded a moment before may hold an upload of
/// the texture and still be submitted after this one: [`upload_guard`].)
/// Only a texture whose host copy is filled from title memory has such
/// uploads ([`title_written`]): the others are not noted.
pub(crate) fn host_write_listed(list: &HostList, resource: This, texture: &ID3D12Resource) {
    if !title_written(texture) {
        return;
    }
    let (resource, by) = (resource as usize, list_key(list));
    list.defer_host(move || {
        // A texture the title released after the copy was recorded is not
        // noted (`forget` took it out of `HOST_WRITTEN`, where the copy put
        // it): one made at its address since would have every other list's
        // upload left out. (Under that lock, which `forget` holds too.)
        let written = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        if written.as_ref().is_some_and(|set| set.contains(&resource)) {
            note_written(resource, by);
        }
    });
}

/// The list `by` ([`list_key`]), which wrote `resource` on the host GPU, is
/// being submitted.
fn note_written(resource: usize, by: usize) {
    let mut map = WRITTEN_BY.lock().unwrap_or_else(|e| e.into_inner());
    let was = map.get_or_insert_with(HashMap::new).entry(resource).or_insert(by);
    if *was != by {
        *was = 0;
    }
}

/// Whether a list other than `list` ([`list_key`]) wrote `resource` on the
/// host GPU and was submitted ([`host_write_listed`]).
fn written_by_another(resource: usize, list: usize) -> bool {
    WRITTEN_BY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&resource).copied())
        .is_some_and(|by| by != list)
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = set.as_mut() {
        set.remove(&resource);
    }
    // (A texture made where it was starts with no write of its own.)
    if let Some(written) = WRITTEN_BY.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        written.remove(&resource);
    }
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state. Or, with [`prelude_upload`], leaves the copy to the
/// list's prelude, which makes it ahead of the list's commands if that
/// detiling, or one before it, found the memory changed; the texture's state
/// in the list is then what the caller makes it.
pub(crate) fn upload(list: &HostList, resource: This, _texture: &ID3D12Resource) {
    upload_from(list, resource, 0);
}

thread_local! {
    /// The thread records uploads for a draw that bakes from them.
    pub(crate) static BAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The thread records the upload of a texture picked by index, of which
    /// that many bytes were found mapped just now (`u64::MAX`: not asked).
    pub(crate) static PICKING: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Whether a staging buffer made for one upload of a texture picked by index
/// is filled without asking the write watch and the guards
/// (`LEONIDA_TEXTURE_ONCE=0`: with, as before). What they say is for the next
/// refresh, and there is none: the buffer goes with the upload. Asking guards
/// the texture's blocks (a change of protection, under the lock every other
/// refresh wants), and the title's next write there faults to open them.
fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_TEXTURE_ONCE").is_none_or(|v| v != "0"))
}

/// A 128-bit digest of `bytes`, to tell a texture's memory changed. (Not a
/// cryptographic one, which took 0.27 ms a megabyte, four times the detiling
/// it was to spare; nobody makes up textures to collide.) With AES-NI, which
/// every processor the title runs on has, [`digest_aes`]; without,
/// [`digest_folded`]. The digests are only compared with one another inside
/// one run, none is written out, and which of the two is used cannot change
/// during it: they need not agree on a value.
pub(crate) fn digest(bytes: &[u8]) -> Digest {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("aes") {
        // SAFETY: the processor has AES-NI (and SSE2, which every x86-64 one has).
        return unsafe { digest_aes(bytes) };
    }
    digest_folded(bytes)
}

/// [`digest`] of eight 128-bit lanes of AES rounds over 128 bytes at a time:
/// lane `i` takes the block's `i`-th 16 bytes with `aesenc` (a round of AES
/// with those bytes as its round key). They are eight independent chains,
/// which hide the latency of the rounds. Before the lanes meet, each goes
/// through two more rounds on its own, so that a change in one of the last
/// blocks has spread over all 16 bytes of its lane: with the lanes met by
/// one round, as in `aesenc(lane0, lane1)`, two single-bit changes in two
/// lanes cancelled one time in about 2^7 (`no_two_changes_cancel_in_the_aes_digest`
/// has that version as its negative control). The length is mixed in at the
/// end. 117-143 GB/s from cache and 70 GB/s from memory on a Ryzen 7 7800X3D,
/// where [`digest_folded`] is 23.5 GB/s at every size.
///
/// # Safety
/// The processor has AES-NI and SSE2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes,sse2")]
unsafe fn digest_aes(bytes: &[u8]) -> Digest {
    use std::arch::x86_64::{
        __m128i, _mm_aesenc_si128, _mm_loadu_si128, _mm_set_epi64x, _mm_storeu_si128, _mm_xor_si128,
    };
    // SAFETY: the intrinsics need the features this function enables, and the loads
    // and the store are of 16 bytes inside the block, the padded block and `out`.
    unsafe {
        // Round keys, a different one for every `i`: two multiplications of
        // the splitmix constants by `i + 1`, folded.
        let key = |i: u64| {
            let x = (i + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let lo = (x ^ x >> 29).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let hi = (x ^ x >> 31).wrapping_mul(0x94d0_49bb_1331_11eb);
            _mm_set_epi64x((hi ^ hi >> 32) as i64, (lo ^ lo >> 32) as i64)
        };
        let mut lane: [__m128i; 8] = std::array::from_fn(|i| key(i as u64));
        let mut absorb = |block: &[u8; 128]| {
            let at = block.as_ptr().cast::<__m128i>();
            for (i, one) in lane.iter_mut().enumerate() {
                *one = _mm_aesenc_si128(*one, _mm_loadu_si128(at.add(i)));
            }
        };
        let mut blocks = bytes.chunks_exact(128);
        for block in &mut blocks {
            absorb(block.try_into().unwrap_or(&[0; 128]));
        }
        let rest = blocks.remainder();
        let mut last = [0u8; 128];
        last[..rest.len()].copy_from_slice(rest);
        absorb(&last);
        let mut met = _mm_set_epi64x(bytes.len() as i64, !(bytes.len() as i64));
        for (i, one) in lane.iter().enumerate() {
            let own = _mm_aesenc_si128(
                _mm_aesenc_si128(*one, key(8 + i as u64)),
                key(16 + i as u64),
            );
            met = _mm_xor_si128(met, own);
        }
        let met = _mm_aesenc_si128(_mm_aesenc_si128(met, key(24)), key(25));
        let mut out = [0u8; 16];
        _mm_storeu_si128(out.as_mut_ptr().cast(), met);
        Digest(u128::from_le_bytes(out))
    }
}

/// [`digest`] of four lanes of folded multiplications over 64 bytes at a
/// time: 23.5 GB/s at every size on a Ryzen 7 7800X3D, the multiplications
/// being the limit and not the memory.
fn digest_folded(bytes: &[u8]) -> Digest {
    const K: [u64; 8] = [
        0xa076_1d64_78bd_642f,
        0xe703_7ed1_a0b4_28db,
        0x8ebc_6af0_9c88_c6e3,
        0x5899_65cc_7537_4cc3,
        0x1d8e_4e27_c47d_124f,
        0xeb44_acca_b455_d165,
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
    ];
    let fold = |a: u64, b: u64| {
        let p = u128::from(a) * u128::from(b);
        p as u64 ^ (p >> 64) as u64
    };
    let word = |b: &[u8]| {
        let mut w = [0; 8];
        w[..b.len()].copy_from_slice(b);
        u64::from_le_bytes(w)
    };
    let mut lanes = [K[0], K[1], K[2], K[3]];
    let mut step = |block: &[u8; 64]| {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let a = word(&block[16 * i..16 * i + 8]);
            let b = word(&block[16 * i + 8..16 * i + 16]);
            // (What went in is added again: a product with a factor of zero
            // forgets neither the lane nor the block.)
            *lane = fold(a ^ K[4 + i], b ^ *lane).wrapping_add(a.rotate_left(23) ^ lane.rotate_left(41)) ^ b;
        }
    };
    let mut blocks = bytes.chunks_exact(64);
    for block in &mut blocks {
        step(block.try_into().unwrap_or(&[0; 64]));
    }
    let rest = blocks.remainder();
    let mut last = [0u8; 64];
    last[..rest.len()].copy_from_slice(rest);
    step(&last);
    let len = bytes.len() as u64;
    let low = fold(lanes[0] ^ K[1], lanes[1] ^ len) ^ fold(lanes[2] ^ K[3], lanes[3] ^ K[5]);
    let high = fold(lanes[0].rotate_left(32) ^ K[6], lanes[2] ^ len) ^ fold(lanes[1].rotate_left(32) ^ K[7], lanes[3] ^ K[2]);
    Digest(u128::from(low) << 64 | u128::from(high))
}

/// See [`digest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Digest(u128);

/// [`upload`] of the levels from `first` on, the ones a view shows: of a
/// texture the title placed there may be no memory of the larger ones, and
/// what lies there is another texture's. (After leonida-amd 4436f8f1.)
pub(crate) fn upload_from(list: &HostList, resource: This, first: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::note_volume(resource);
    let first = if crate::resource::held_only() { first } else { 0 };
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written {
        return;
    }
    // Once a list for each first level; not again for one that the list's
    // upload of larger ones held too.
    if !list.first_use(1 << 63 | (resource as usize) << 4 | first as usize & 15) {
        return;
    }
    if !list.first_use(resource as usize) && staged_from(resource) <= first {
        return;
    }
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    let texture = &copy.texture;
    ahead::listed(&copy);
    let Some(staging) = staging(resource, &copy, first) else {
        return;
    };
    use std::sync::atomic::Ordering::Relaxed;
    let baking = BAKING.get();
    if baking {
        staging.exact.store(true, Relaxed);
    }
    let picking = PICKING.get();
    if picking.is_none() {
        // A draw samples it through a table: kept and checked from here on.
        staging.once.store(false, Relaxed);
    }
    staging.used.store(crate::host::moment(), Relaxed);
    // Levels on demand: a view of the texture now starts at another
    // level, or another texture now starts inside its span, with no byte
    // of its memory changed. The levels are judged anew: detiled again at
    // this list's submission, and uploaded by this list.
    if staging.on_demand && staging.judgement() != staging.judged() {
        staging.forget();
        staging.dirty.store(true, Relaxed);
    }
    // Levels on demand: the last upload left a held level without tiles
    // (the card had no room, or no heap could be had), and nothing else
    // would record an upload again until the title writes the texture: the
    // level stayed empty, the texture blurred or black. Asked again about
    // once a second, and only when the card has room; the staging buffer
    // still holds the level's bytes.
    if staging.on_demand {
        let since = staging.waiting.load(Relaxed);
        if since != 0 && crate::host::long_ago(since, 1000, 2) {
            if crate::resource::room_lately() {
                staging.waiting.store(0, Relaxed);
                staging.dirty.store(true, Relaxed);
                crate::tiles::STATS[10].fetch_add(1, Relaxed);
            } else {
                staging.waiting.store(crate::host::moment().max(1), Relaxed);
            }
        }
    }
    // The video decoder cycles CPU-written linear plane buffers. Keep a
    // dedicated per-list upload buffer through the list's GPU fence so
    // concurrent frames never overwrite each other or stall on staging hashes.
    if staging.movie_plane() {
        let (at, len) = staging.memory();
        let footprint = staging.footprints[0].Footprint;
        let pitch = footprint.RowPitch as usize;
        let bytes = pitch * staging.rows[0] as usize;
        let plane = staging.clone();
        let Some(source) = list.plane_upload(bytes as u64, (at, len), move |dst| {
            fill_plane(&plane.layout, at, len, dst, bytes, pitch);
        }) else {
            once!("no upload buffer for a CPU-written movie plane");
            return;
        };
        record_upload(list, resource, texture, &staging, &source, 0);
        staging.uploaded.store(true, Relaxed);
        return;
    }
    // The copy is the list's prelude's, recorded at the list's submission
    // when the check there is done ([`prelude_upload`]): of what that check,
    // or one before it, found changed, and of a buffer never copied.
    if prelude_upload() {
        if (!staging.uploaded.load(Relaxed) || staging.dirty.load(Relaxed)) && no_wait() && fill_unlocked() {
            let there = match picking {
                Some(there) if there != u64::MAX => there,
                _ => mapped_bytes(staging.memory, staging.read),
            };
            staging.expected.store(there, Relaxed);
        }
        let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
        // The check, once per submission however many of its lists sample
        // the texture; then, at this list's turn, what its prelude copies.
        list.defer_texture(staging.clone());
        list.upload_in_prelude(PreludeUpload {
            staging,
            copy,
            on_demand,
            resource: resource as usize,
            list: list_key(list),
        });
        return;
    }
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check). During a one-shot bake we
    // always record the copy so any change found at submission lands in
    // VRAM before the bake draw executes.
    // LOCAL: not for a video's picture planes (`guard_view` false). Their
    // check at submission finds the frame the decoder wrote since, but the
    // copy came only with the next list that samples the plane: three
    // frames later in the video's ring of three, and the brightness and
    // colour planes each on their own turn, so the intro showed colour
    // ghosts and pictures from earlier (r_avm23, the user's recording).
    // With the copy recorded here, it takes what that check puts in the
    // staging buffer at this list's submission.
    if !baking && staging.guard_view && staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        list.defer_texture(staging);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    if no_wait() && fill_unlocked() {
        let there = match picking {
            Some(there) if there != u64::MAX => there,
            _ => mapped_bytes(staging.memory, staging.read),
        };
        staging.expected.store(there, Relaxed);
    }
    record_upload(list, resource, texture, &staging, &staging.buffer, staging.base);
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        list.defer_host(move || {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
        });
    }
    // A host copy that took the place of one with fewer levels: the slots
    // that show that one are made again once this upload has run.
    if staging.first == staging.level0 && copy.grown.swap(false, Relaxed) {
        let start = staging.memory as u64;
        list.defer_host(move || crate::descriptor::host::levels_changed_after(start));
    }
    let noted = staging.clone();
    // Levels on demand (`crate::tiles`): after the check below, in the
    // order of this list's steps, and before the list is executed, the
    // levels the staging buffer holds as the title's are given the card's
    // memory if they have none. The list copies every level, so each one
    // given here is written whole by it (the rest are copies into no
    // memory, which the card drops).
    let on_demand = if staging.on_demand { crate::resource::host_tiled(resource) } else { None };
    let Some(on_demand) = on_demand else {
        // Once per submission however many of its lists sample the texture.
        list.defer_texture(staging);
        // Then what the list's copy puts in the host copy is known.
        list.defer_host(move || noted.note_held());
        return;
    };
    list.defer_texture(staging.clone());
    list.defer_host(move || {
        let waiting = on_demand.uploaded(staging.detiled.load(Relaxed), staging.memory as u64);
        staging.waiting.store(if waiting { crate::host::moment().max(1) } else { 0 }, Relaxed);
        // A texture picked by index has no staging buffer after this
        // upload: its slots are made due again by the texture pass.
        if waiting {
            crate::descriptor::host::levels_waiting(staging.memory as u64);
        }
    });
}

/// Whether a title texture a list reads is copied into its host copy by that
/// list's prelude, recorded at the list's submission once the check of the
/// texture's memory is done there (`LEONIDA_PRELUDE_UPLOAD=0`: by the list
/// itself, where it was recorded, as before).
///
/// From Belobug/VIctory-Belobug-AMD 5d6bd84 (GPL-3.0, as this). A list
/// recorded the copy only if the staging buffer had been detiled since the
/// last one; the check that detiles it runs at submission. What that check
/// found changed was therefore copied by the next list recorded after it: a
/// frame late where every list of the frame was recorded before the frame's
/// first submission, which is every frame with lists translated by threads of
/// ours (`LEONIDA_THIN=1`), and by whichever list that was, with parts of
/// submissions joined (`LEONIDA_JOIN_PARTS`). Now the first list of a
/// submission that reads the texture, in the order the lists run, brings what
/// the check found, ahead of its own commands.
///
/// What stays as it was: a video's planes, each list's own copy of which is
/// read at its submission ([`Staging::movie_plane`]); the first uploads on the
/// copy queue ([`ahead`]); textures the card wrote. What differs: the copies
/// are not among the list's noted commands (diagnostics), and a texture found
/// changed is copied once a submission, not by every list recorded while it
/// was marked.
pub(crate) fn prelude_upload() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`); a list goes
    // by what was on when it was recorded.
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("LEONIDA_PRELUDE_UPLOAD") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_PRELUDE_UPLOAD").is_none_or(|v| v != "0"))
}

/// Whether a list's prelude leaves out its upload of a title texture from
/// title memory when another list wrote the texture on the host GPU and was
/// submitted before it ([`PreludeUpload::claim`], [`host_write_listed`];
/// `LEONIDA_UPLOAD_GUARD=0`: made, as before; `LEONIDA_AB` can turn it while
/// the title runs, the writes are noted either way).
///
/// After trustno1-coder/VIctory-NVIDIA e530c003 (aventureroestelar-source),
/// with the check where 3f6ba011 (Ahyildiz) makes its own, at the prelude's
/// claim (both GPL-3.0, as this). The title records its lists on several
/// threads: a list recorded a moment before the one with the decoration
/// bake's copy into a character's make-up or stubble texture holds an upload
/// of that texture from title memory, which the copy never reached (the
/// console's GPU writes it: noise, or another texture's bytes), and can be
/// submitted after it. The upload lay over the bake, and stayed: no list
/// recorded after the copy uploads a host-written texture ([`upload_from`]).
/// There "a face in noise or black for a whole scene, about one launch in
/// three", and "15-50 such uploads per run are found and skipped" (uploads
/// recorded in the lists, skipped by a predicate; here those are the ones of
/// `LEONIDA_PRELUDE_UPLOAD=0`, and are not checked). 3f6ba011 leaves a
/// prelude's upload out after any host write recorded before the submission
/// ("broken in about 5 of 10 runs before; clean in 5 of 5 runs after, where
/// the check fired ~10 times per run"); here only after one submitted before
/// it, by another list: a list recorded and not yet submitted runs after the
/// upload, and the list that wrote the texture keeps its own upload, which
/// its prelude makes ahead of its copy (the first copy into a title texture
/// that was read before uploads it first, `crate::list`). Not measured in
/// this tree.
fn upload_guard() -> bool {
    crate::toggled!("LEONIDA_UPLOAD_GUARD")
}

/// Uploads [`PreludeUpload::claim`] left out over a host write
/// ([`upload_guard`]), since the start.
static UPLOADS_OVER_WRITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title texture a list reads, for the list's submission
/// ([`prelude_upload`]): its staging buffer, checked there by the list's
/// [`HostList::defer_texture`] step, and the host copy the list's prelude
/// copies it into if need be ([`PreludeUpload::claim`]). The list holds both
/// until it is reset.
pub(crate) struct PreludeUpload {
    staging: Arc<Staging>,
    copy: Arc<crate::resource::HostTexture>,
    /// Levels on demand (`crate::tiles`): the host copy, made without memory.
    on_demand: Option<crate::resource::OnDemand>,
    /// The title's texture ([`upload_guard`]).
    resource: usize,
    /// The list that reads it ([`list_key`]).
    list: usize,
}

/// A copy of a staging buffer into its host copy that a list's prelude
/// records ([`PreludeUpload::claim`]).
#[derive(Clone)]
pub(crate) struct Upload {
    staging: Arc<Staging>,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    /// The first copy from this staging buffer.
    pub(crate) first: bool,
}

/// Whether a staging buffer is to be copied into its host copy now: it never
/// was (`Some(true)`), or it was detiled since the last copy (`Some(false)`).
/// The copy is then the caller's, and the buffer counts as copied.
fn claim_upload(uploaded: &std::sync::atomic::AtomicBool, dirty: &std::sync::atomic::AtomicBool) -> Option<bool> {
    use std::sync::atomic::Ordering::{AcqRel, Acquire};
    // After XaviFortes/VIctory-RDNA a5886a0 (GPL-3.0): a staging buffer that
    // was uploaded and is clean needs no atomic writes at each list that
    // samples it; the two swaps below bounce the cache line between the cores
    // of the submitting threads. A change after the load is claimed by the
    // next list. LEONIDA_CLAIM_READ_FIRST=0 restores the swaps.
    if crate::toggled!("LEONIDA_CLAIM_READ_FIRST") && uploaded.load(Acquire) && !dirty.load(Acquire) {
        return None;
    }
    let was_uploaded = uploaded.swap(true, AcqRel);
    let was_dirty = dirty.swap(false, AcqRel);
    (!was_uploaded || was_dirty).then_some(!was_uploaded)
}

#[cfg(test)]
thread_local! {
    /// For tests: copies this thread's submissions gave to preludes.
    static CLAIMED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// For tests: copies this thread's submissions left out of preludes over
    /// a host write ([`upload_guard`]).
    static LEFT_OUT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

impl PreludeUpload {
    /// At the submission of the list that reads the texture, with the check of
    /// the texture's memory done for it and the submission lock held: the copy
    /// for the list's prelude to record, if the staging buffer holds what the
    /// host copy does not and no other list wrote the host copy and was
    /// submitted before ([`upload_guard`]). What the list's steps did behind
    /// the check before is done here: the host copy is told what it holds from
    /// now on, and levels on demand get their memory ahead of the copy.
    pub(crate) fn claim(&self) -> Option<Upload> {
        use std::sync::atomic::Ordering::Relaxed;
        let staging = &self.staging;
        let Some(first) = claim_upload(&staging.uploaded, &staging.dirty) else {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexSkipped, 1);
            return None;
        };
        // Another list wrote the texture on the host GPU (the decoration
        // bake's copy) and was submitted first, this one recorded before that
        // copy, on another thread: its upload would lay title memory over the
        // copy for good. Left out, and the staging buffer counts as copied:
        // what the host copy holds is the host's from now on.
        if upload_guard() && written_by_another(self.resource, self.list) {
            // A host copy that took the place of one with fewer levels: the
            // slots that show that one are made again to show this one, which
            // holds the write (no later upload of a host-written texture asks
            // for that).
            if staging.first == staging.level0 && self.copy.grown.swap(false, Relaxed) {
                crate::descriptor::host::levels_changed_after(staging.memory as u64);
            }
            self.left_out();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexSkipped, 1);
            return None;
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexUploads, 1);
        #[cfg(test)]
        CLAIMED.set(CLAIMED.get() + 1);
        // A host copy that took the place of one with fewer levels: the slots
        // that show that one are made again once this upload has run.
        if staging.first == staging.level0 && self.copy.grown.swap(false, Relaxed) {
            crate::descriptor::host::levels_changed_after(staging.memory as u64);
        }
        match &self.on_demand {
            // Levels on demand (`crate::tiles`): the levels the staging
            // buffer holds as the title's are given the card's memory if
            // they have none, before the prelude goes to the card. It copies
            // every level, so each one given here is written whole by it.
            Some(on_demand) => {
                let waiting = on_demand.uploaded(staging.detiled.load(Relaxed), staging.memory as u64);
                staging.waiting.store(if waiting { crate::host::moment().max(1) } else { 0 }, Relaxed);
                // A texture picked by index has no staging buffer after this
                // upload: its slots are made due again by the texture pass.
                if waiting {
                    crate::descriptor::host::levels_waiting(staging.memory as u64);
                }
            }
            // What the copy puts in the host copy is known.
            None => staging.note_held(),
        }
        Some(Upload { staging: staging.clone(), copy: self.copy.clone(), first })
    }

    /// [`PreludeUpload::claim`] left the copy out over a host write: counted,
    /// and said for the first eight and then at each power of two.
    fn left_out(&self) {
        #[cfg(test)]
        LEFT_OUT.set(LEFT_OUT.get() + 1);
        let n = UPLOADS_OVER_WRITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            // SAFETY: a live texture (the list holds its host copy).
            let desc = unsafe { self.copy.texture.GetDesc() };
            tracing::warn!(
                n,
                resource = format_args!("{:#x}", self.resource),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                frame = crate::frame::current(),
                "UPLOAD OVER HOST WRITE: a list's prelude would copy a texture from title memory over what another list, submitted before it, wrote there on the host GPU: left out (LEONIDA_UPLOAD_GUARD)"
            );
        }
    }
}

impl Upload {
    /// Records the copies of the staging buffer's levels into the host copy.
    ///
    /// # Safety
    /// `list` is an open list that has the host copy in the copy destination
    /// state here, and whoever runs it holds the staging buffer and the host
    /// copy until it has run (the list whose prelude it is does).
    pub(crate) unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let (staging, texture) = (&self.staging, &self.copy.texture);
        for (i, footprint) in staging.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: staging.first - staging.level0 + i as u32,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&staging.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: staging.base + footprint.Offset,
                        ..*footprint
                    },
                },
            };
            // SAFETY: the caller's.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

fn record_upload(
    list: &HostList,
    resource: This,
    texture: &ID3D12Resource,
    staging: &Staging,
    source: &ID3D12Resource,
    base: u64,
) {
    use std::sync::atomic::Ordering::Relaxed;
    const COPY_DEST: u32 = 0x400;
    // A texture cut from a block may lie where another did: what the card
    // holds of that one is done with before the first upload into this one.
    if crate::pool::on() && !staging.uploaded.load(Relaxed) {
        let aliasing = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResourceAfter: unsafe { std::mem::transmute_copy(texture) },
                }),
            },
        };
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[aliasing]) };
    }
    crate::list::ensure_state(list, resource, COPY_DEST);
    // The staging/plane upload buffer lives until the list is reset.
    for (i, footprint) in staging.footprints.iter().enumerate() {
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (source.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        base + footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + base + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: staging.first - staging.level0 + i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(source) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: base + footprint.Offset,
                    ..*footprint
                },
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

fn fill_plane(
    layout: &leonida_formats::texture::Layout,
    at: usize,
    len: usize,
    dst: usize,
    bytes: usize,
    pitch: usize,
) {
    let _pin = crate::watch::title_memory_reading_range(at, len);
    // SAFETY: the list owns this full upload allocation until its GPU work completes.
    let out = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, bytes) };
    let mip = &layout.mips[0];
    if mip.offset == 0
        && mip.pitch as usize * layout.desc.element_bytes as usize == pitch
        && bytes <= len
        && crate::host::read_into(at as *const _, out)
    {
        return;
    }
    with_read(len, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), at as *const u8, len, false);
        if let Err(error) = layout.detile(read, 0, 0, out, pitch, bytes) {
            out.fill(0);
            once!("could not copy the linear plane into the list's upload buffer: {error:?}");
        }
    });
}

/// Levels on demand: the levels a list claimed for its zeros
/// (`crate::tiles::Tiled::claim`), held by the list's submission-time
/// step. A list that is reset without having been submitted gives the
/// claim up, or the next list that writes those levels would send no zeros
/// and what its write does not cover would be what the tiles' last owner
/// left.
struct Claimed {
    on_demand: crate::resource::OnDemand,
    fresh: u32,
    ran: std::sync::atomic::AtomicBool,
}

impl Drop for Claimed {
    fn drop(&mut self) {
        if self.fresh != 0
            && !*self.ran.get_mut()
            && let Some(tiled) = self.on_demand.tiled()
        {
            tiled.unclaim(self.fresh);
        }
    }
}

/// Records copies of zeros into every subresource of `texture`, which is in
/// the copy destination state.
pub(crate) fn zeros(list: &HostList, host: &crate::host::Host, texture: &ID3D12Resource) {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize) };
    let count = u32::from(d.MipLevels) * layers;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut bytes = 0u64;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device
            .GetCopyableFootprints(&d, 0, count, 0, Some(footprints.as_mut_ptr()), None, None, Some(&mut bytes));
    }
    if bytes == 0 || bytes == u64::MAX {
        return;
    }
    let Some((buffer, data)) = list.upload(host, bytes) else {
        return;
    };
    // SAFETY: a mapped buffer of `bytes` bytes, just made.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above; the list holds the buffer until it is reset.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

/// Levels on demand (`crate::tiles`): the card itself is about to write
/// title texture `resource` in `list` (a copy or a resolve into level
/// `level`, or into every level). If its host copy `texture` was made
/// without memory, the levels written get theirs when the list is
/// submitted, ahead of it on the queue; the ones that have none yet are
/// first written with zeros, here in the same list, so that what the
/// card's write does not cover is not what the tiles' last owner left.
/// To be called before the list is brought to the state of that write.
/// shortcut: two lists that write the same new level, submitted in the
/// other order than recorded, lose the first one's write under the zeros
/// of the other; so does an upload recorded and not yet submitted.
pub(crate) fn card_writes(list: &HostList, resource: This, texture: &ID3D12Resource, level: Option<u32>) {
    let Some(on_demand) = crate::resource::host_tiled(resource) else {
        return;
    };
    let Some(tiled) = on_demand.tiled() else {
        return;
    };
    let levels = match level {
        Some(level) => tiled.with_level(level),
        None => tiled.every_level(),
    };
    if levels == 0 {
        return;
    }
    let fresh = tiled.claim(levels);
    // Of them, the ones whose zeros could not be recorded.
    let mut unzeroed = if host().is_none() { fresh } else { 0 };
    if fresh != 0
        && let Some(host) = host()
    {
        const COPY_DEST: u32 = 0x400;
        crate::list::ensure_state(list, resource, COPY_DEST);
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        for level in (0..u32::from(d.MipLevels).min(32)).filter(|&level| fresh & (1u32 << level) != 0) {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut bytes = 0u64;
            // SAFETY: outputs for one subresource.
            unsafe {
                host.device
                    .GetCopyableFootprints(&d, level, 1, 0, Some(&mut footprint), None, None, Some(&mut bytes));
            }
            let Some((buffer, data)) = list.upload(host, bytes) else {
                // (With the levels that share its tiles, if it is one of
                // the small ones.)
                unzeroed |= tiled.with_level(level);
                continue;
            };
            // SAFETY: a mapped buffer of `bytes` bytes, just made.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: level },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above; the list holds the buffer until it is reset.
                pResource: unsafe { std::mem::transmute_copy(&buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
    // A new level without its zeros gets no tiles from this list: the
    // card's write into it is lost (the level reads zeros, as before the
    // write), which is less wrong than a part write over what the tiles'
    // last owner left. The next list that writes it claims it again.
    unzeroed &= fresh;
    if unzeroed != 0 {
        tiled.unclaim(unzeroed);
    }
    let levels = levels & !unzeroed;
    if levels == 0 {
        return;
    }
    let memory = crate::resource::texture_memory(resource).map_or(0, |(memory, _)| memory as u64);
    let step = Claimed {
        on_demand,
        fresh: fresh & !unzeroed,
        ran: std::sync::atomic::AtomicBool::new(false),
    };
    list.defer_host(move || {
        step.ran.store(true, std::sync::atomic::Ordering::Relaxed);
        step.on_demand.card_wrote(levels, memory);
    });
}

impl Staging {
    /// Levels on demand: what says, beside the mapping, which levels of
    /// the texture are the title's now. First the lowest level a live view
    /// of the texture shows (0 without a view that says): the title's own
    /// word, a texture it holds from level 3 on is viewed from level 3.
    /// Then where the next texture placed in this one's span starts, in
    /// bytes from this one's start (`u64::MAX`: none does): for a texture
    /// viewed from level 0 although a neighbour sits where its large
    /// levels would be.
    fn judgement(&self) -> [u64; 2] {
        let start = self.memory as u64;
        let first = crate::descriptor::host::first_viewed(start).map_or(0, u64::from);
        let limit = crate::descriptor::host::next_start(start, start.saturating_add(self.layout.size))
            .map_or(u64::MAX, |at| at - start);
        [first, limit]
    }

    /// What [`Staging::judgement`] said at the last detiling.
    fn judged(&self) -> [u64; 2] {
        use std::sync::atomic::Ordering::Relaxed;
        [self.judged[0].load(Relaxed), self.judged[1].load(Relaxed)]
    }

    /// Levels on demand: the levels that are the title's now, a bit a
    /// level. A level is held if no view starts above it, its bytes end
    /// before the next texture starts, and all of them are mapped. The
    /// smallest levels share the texture's first block and are held
    /// together. (The console layout: that block first, then the other
    /// levels from the smallest up, level 0 last:
    /// `leonida_formats::texture::Layout`.) A texture this cannot tell
    /// the levels of holds them all.
    fn held_levels(&self, [first, limit]: [u64; 2]) -> u32 {
        let mips = &self.layout.mips;
        if self.layout.slices != 1 || mips.is_empty() || mips.len() > 32 {
            return u32::MAX;
        }
        let tail = (self.layout.first_tail_mip as usize).min(mips.len());
        let there = |from: u64, to: u64| {
            to > from && to <= limit && committed(self.memory.wrapping_add(from as usize), (to - from) as usize)
        };
        let mut held = 0u32;
        for (level, m) in mips.iter().enumerate().take(tail) {
            let end = if level == 0 { self.layout.slice_size } else { mips[level - 1].offset };
            if level as u64 >= first && there(m.offset, end) {
                held |= 1 << level;
            }
        }
        if tail < mips.len() && there(0, self.layout.alignment.min(self.layout.slice_size)) {
            for level in tail..mips.len() {
                if level as u64 >= first {
                    held |= 1 << level;
                }
            }
        }
        held
    }

    /// Forgets what the staging buffer was last filled from: the next
    /// refresh detiles anew, whether the memory changed or not.
    fn forget(&self) {
        *self.last.lock().unwrap_or_else(|e| e.into_inner()) = Last::default();
    }

    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.read)
    }

    /// The title's level and the array slice of the staging buffer's part
    /// `i`.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// The host copy holds what the staging buffer was filled from
    /// ([`unchanged`]).
    fn note_held(&self) {
        let hash = self.last.lock().unwrap_or_else(|e| e.into_inner()).hash;
        *self.holds.lock().unwrap_or_else(|e| e.into_inner()) = hash.map(|hash| (self.first, hash));
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let _texture = crate::timeline::span("a texture's refresh");
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    fn movie_plane(&self) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM;
        let desc = &self.layout.desc;
        !self.on_demand
            && desc.dimension == leonida_formats::texture::Dimension::Tex2d
            && desc.swizzle.0 == 0
            && desc.depth == 1
            && desc.mips == 1
            && desc.samples == 1
            && self.footprints.len() == 1
            && self.footprints[0].Offset == 0
            && self.footprints[0].Footprint.Format == DXGI_FORMAT_R8_UNORM
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed();
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    fn refresh_timed(&self) -> usize {
        let size = self.read;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        let exact = self.exact.swap(false, std::sync::atomic::Ordering::Relaxed);
        let alone = self.once.load(std::sync::atomic::Ordering::Relaxed);
        if alone && !exact && last.hash.is_some() {
            return 0;
        }
        if !alone && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, false)) {
            if !exact && last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                return 0;
            }
            last.asked = now;
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                self.detile(read);
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `LEONIDA_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // The guard saw no write: a change the hash finds came another way.
        let mut blind = false;
        // The guard saw a write since the last check ([`partial_written`]).
        let mut seen = false;
        if !alone
            && self.guard_view
            && *GUARD.get_or_init(|| std::env::var_os("LEONIDA_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, true))
        {
            const HASH_EVERY: u64 = 8;
            let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
            last.asked = now;
            let frame = crate::frame::current();
            let turn = frame
                .wrapping_add((start >> 16) as u64)
                .is_multiple_of(HASH_EVERY);
            // A texture starts hot: one written that way from its first
            // frames on changes before the hash has ever caught it.
            if last.hot_until == 0 {
                last.hot_until = frame + HOT_FRAMES;
            }
            let hot = hot_textures() && frame < last.hot_until;
            // A quiet texture takes one of its turns in N ([`hash_backoff`]).
            let skipped = turn
                && !hot
                && hash_backoff()
                && turn_skipped(frame, start, last.quiet, backoff_after(), backoff_every(), HASH_EVERY);
            if !exact && unwritten && (!turn || skipped) && !hot {
                return 0;
            }
            if !unwritten {
                last.quiet = 0;
            }
            blind = unwritten;
            seen = !unwritten && partial_written();
        }
        // A change the guard did not see: hashed at every check for a while.
        let found_blind = |last: &mut Last| {
            last.quiet = 0;
            if blind && hot_textures() {
                last.hot_until = crate::frame::current() + blind_hot_frames();
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHot, 1);
            }
        };
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() && !exact {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                return self.refresh_unlocked(last, size);
            };
            crate::watch::RangeReading::Whole(mapped)
        } else {
            // Only a change of mapping that touches this texture's memory is
            // waited for (`LEONIDA_REMAP_SPANS=0`: every change, as before).
            waited(2, || crate::watch::title_memory_reading_range(self.memory as usize, size))
        };
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames while the guards
            // see no write ([`partial_due`]; reading around unmapped pages is
            // slow): a change they miss shows up to 30 frames late.
            let frame = crate::frame::current();
            if !exact && !partial_due(last.partial, frame, seen) {
                if seen {
                    // Read in the next frame: the write is not forgotten.
                    last.asked = 0;
                }
                return 0;
            }
            last.partial = Some(frame);
            // (A partly mapped texture is not quiet: [`hash_backoff`].)
            last.quiet = 0;
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                let hash = digest(read);
                if last.hash == Some(hash) {
                    return false;
                }
                last.hash = Some(hash);
                if read.iter().all(|&b| b == 0) {
                    return false;
                }
                self.detile(read);
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            if changed {
                found_blind(last);
            }
            return size;
        }
        if through_copy() {
            return with_title(self.memory, size, |tiled| {
                let hash = digest(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash == Some(hash) {
                    if blind {
                        last.quiet = last.quiet.saturating_add(1);
                    }
                    return size;
                }
                last.hash = Some(hash);
                found_blind(last);
                self.detile(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = digest(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        if last.hash == Some(hash) {
            if blind {
                last.quiet = last.quiet.saturating_add(1);
            }
            return size;
        }
        last.hash = Some(hash);
        found_blind(last);
        self.detile(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        size
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then a staging buffer that was filled
    /// before keeps what it holds and the texture is looked at again at its
    /// next refresh (what was learnt about writes to it is forgotten, so
    /// that it is not passed over as unwritten); one never filled takes the
    /// pages that are there ([`Staging::fill`]). Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            let hash = digest(read);
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                self.detile(read);
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            size
        } else if last.hash.is_none() && fill_unlocked() {
            self.fill(last, size)
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            0
        }
    }

    /// The first filling of the staging buffer while the runtime is
    /// remapping title memory, of a texture not all of which can be read:
    /// with the pages that are there, zeros for the others, as a partly
    /// mapped texture is filled under the lock. Pages that are away only
    /// for the moment of a change (the runtime unmaps the rest of a view to
    /// change one page of it) are read when that change is over. If less
    /// was read than was mapped when the upload was recorded, or is mapped
    /// now, the texture's slots are looked at again.
    fn fill(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let start = self.memory as u64;
        let mut there = 0;
        let got = with_read(size, |read| {
            let mut got = 0;
            for _ in 0..4 {
                got = crate::host::read_there(self.memory, read) as u64;
                there = mapped_bytes(self.memory, size);
                if got >= there.max(self.expected.load(Relaxed)) {
                    break;
                }
                crate::watch::change_over();
            }
            if got != 0 {
                last.hash = Some(digest(read));
                self.detile(read);
            }
            got
        });
        last.partial = Some(crate::frame::current());
        UNLOCKED[2].fetch_add(1, Relaxed);
        if got < there.max(self.expected.load(Relaxed)) {
            UNLOCKED[3].fetch_add(1, Relaxed);
            last.asked = 0;
            crate::descriptor::host::read_short(start);
        } else {
            crate::descriptor::host::read_all(start);
        }
        size
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        // Levels on demand: which levels are the title's is judged here,
        // once, for what the staging buffer holds from now on. The step
        // that gives levels their memory goes by this answer.
        let held = if self.on_demand {
            use std::sync::atomic::Ordering::Relaxed;
            let judged = self.judgement();
            self.judged[0].store(judged[0], Relaxed);
            self.judged[1].store(judged[1], Relaxed);
            let held = self.held_levels(judged);
            self.detiled.store(held, Relaxed);
            held
        } else {
            u32::MAX
        };
        #[cfg(feature = "diagnostics")]
        if tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            // The last row of the last subresource is not padded to its pitch
            // (Leonida 4fc9d70): to the end of the buffer at most, where a
            // block of the pool goes on with another texture's.
            let len = (pitch * rows as usize * f.Depth as usize)
                .min(self.bytes.saturating_sub(footprint.Offset) as usize);
            // SAFETY: the subresource's part of the mapped staging buffer.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(self.data.add(footprint.Offset as usize), len)
            };
            if mip < 32 && held & (1 << mip) == 0 {
                // Not the title's: zeros, not what lies in that memory.
                linear.fill(0);
                continue;
            }
            if let Err(e) =
                self.layout
                    .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
            {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return;
            }
        }
    }
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// Leonida: how many more places of a texture's memory [`fingerprint`] reads,
/// 256 bytes each, spread over its 64 KiB steps
/// (`LEONIDA_HEAP_PRINT_SPREAD=<places>`, `1`: 64; unset or 0: none, as
/// before).
///
/// The three windows of [`fingerprint`] are 48 KiB of a texture: of one of
/// 2 MiB with all its levels, the smallest levels, and the largest twice (its
/// middle and its end). The level between them (a fifth of the bytes) and
/// most of the largest are never looked at, so what the title writes there
/// after the upload with nothing to tell of it stays as it was on the card:
/// zeros (black squares, for the console lays a texture out in square tiles)
/// or what the memory held before. That such writes happen is counted: 200
/// and more textures a run are found changed by the three windows (of the
/// first 200 of run port15, 2026-11-27, about 2,000 frames: 95 within four
/// frames of their upload, 73 within sixteen, 18 more than 176 frames after).
/// How many only the spread places find is counted when this is on
/// ([`spread_alone`]).
///
/// The same hole other forks closed their way: the start of every level
/// (fxceless/victory-fork #559 by NickJBc, in Fayberr/Victory-United
/// 262625e3), or all of a texture of up to 4 MiB whose pages the title has
/// at another address too (kitty-core/Kitty6 ae3cce8, in LoverCatys/ruff-lab
/// d843417: "black and blocky" faces and hair), both GPL-3.0; neither is
/// ported, this reads less than the second and more evenly than the first.
///
/// Off unless asked for, as it has not run in the title yet. A look then
/// makes up to that many more calls into the kernel (a look at 2 MiB: 3.4 us
/// without, 6.4 us with its 32 places, in the test below), and every uploaded
/// slot is looked at five times and then every 300 frames. A texture the
/// title keeps repainting between the windows is then uploaded again at
/// every look, where it stood still before.
fn print_spread() -> usize {
    static SPREAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SPREAD.get_or_init(|| {
        match std::env::var("LEONIDA_HEAP_PRINT_SPREAD").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
            Some(1) => 64,
            Some(places) => places.min(1024),
            None => 0,
        }
    })
}

/// Bytes a spread place reads, and the step the places lie in.
const SPREAD_BYTES: usize = 256;
const SPREAD_STEP: usize = 64 << 10;

/// Where [`fingerprint`]'s spread places read in a span of `len` bytes: the
/// middle of each whole 64 KiB step, or of `most` steps at even distances
/// where there are more.
fn spread_places(len: usize, most: usize) -> impl Iterator<Item = usize> {
    let steps = len / SPREAD_STEP;
    let places = steps.min(most);
    (0..places).map(move |i| i * steps / places * SPREAD_STEP + SPREAD_STEP / 2)
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first), and of the
/// spread places if asked for ([`print_spread`]). Read through the kernel,
/// so pages not there count as zeros.
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    fingerprint_spread(at, len, print_spread())
}

/// [`fingerprint`] with up to `spread` spread places. With them the low half
/// is the three windows' and the high half the places' ([`spread_alone`]).
fn fingerprint_spread(at: u64, len: u64, spread: usize) -> u64 {
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    let mut print = 0u128;
    let mut wide = 0u128;
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(3 * WINDOW, 0);
        let mut take = |print: &mut u128, from: usize, bytes: usize| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
            *print = print.rotate_left(37) ^ digest(&read[..bytes]).0;
        };
        if len <= 3 * WINDOW {
            take(&mut print, 0, len);
        } else {
            take(&mut print, 0, WINDOW);
            take(&mut print, (len / 2) & !0xfff, WINDOW);
            take(&mut print, len - WINDOW, WINDOW);
            for from in spread_places(len, spread) {
                take(&mut wide, from, SPREAD_BYTES);
            }
        }
    });
    let fold = |print: u128| print as u64 ^ (print >> 64) as u64;
    if spread == 0 {
        fold(print) | 1
    } else {
        (fold(print) & 0xffff_ffff | fold(wide) << 32) | 1
    }
}

/// Whether two fingerprints of one texture differ in what the spread places
/// read alone ([`print_spread`]): a change the three windows did not see.
pub(crate) fn spread_alone(now: u64, then: u64) -> bool {
    print_spread() != 0 && spread_differs_alone(now, then)
}

fn spread_differs_alone(now: u64, then: u64) -> bool {
    now as u32 == then as u32 && now >> 32 != then >> 32
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

/// The first level a title texture's staging buffer holds; `u32::MAX`
/// without one.
fn staged_from(resource: This) -> u32 {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .and_then(|map| map.get(&(resource as usize)))
        .map_or(u32::MAX, |s| s.first)
}

/// Whether the levels from `first` on of `resource`'s host copy were filled
/// from the bytes title memory holds now: an upload would bring nothing new.
/// (Of 787 repeated uploads of a frame that streams 398 were equal in every
/// byte, and a texture uploaded again costs a staging buffer, a detiling and
/// a copy more than this look.) `LEONIDA_TEXTURE_SAME=0`: not asked.
pub(crate) fn unchanged(resource: This, first: u32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("LEONIDA_TEXTURE_SAME").is_none_or(|v| v != "0")) {
        return false;
    }
    let Some(copy) = crate::resource::made_copy(resource) else {
        return false;
    };
    let Some((from, held)) = *copy.holds.lock().unwrap_or_else(|e| e.into_inner()) else {
        return false;
    };
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else {
        return false;
    };
    let Some(layout) = crate::resource::texture_layout(&desc) else {
        return false;
    };
    let layout = &layout.planes[0].layout;
    if from > crate::resource::read_from(layout, first).max(copy.base) {
        return false;
    }
    let size = layout.bytes_from(from) as usize;
    with_read(size, |read| {
        if crate::host::read_there(memory, read) == 0 {
            return false;
        }
        digest(read) == held
    })
}

/// Where the levels from `first` on of a title texture are: address and
/// bytes.
pub(crate) fn title_span(resource: This, first: u32) -> Option<(u64, u64)> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    Some((memory as u64, layout.bytes_from(crate::resource::read_from(layout, first))))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
/// (Whether it is mapped is asked only if `ask`; else it counts as mapped.)
pub(crate) fn staged(resource: This, ask: bool) -> Option<(u64, bool)> {
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    Some((s.read as u64, !ask || committed(s.memory, s.read)))
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`LEONIDA_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let end = p + len;
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed, readable memory: all
/// of a texture that is there, some of one streaming in, none of one not
/// there. A streaming texture's first resident level can lie in the middle
/// of its memory, with neither its first nor its last page mapped yet: then
/// the host's regions are walked (one query a region, a few for a texture
/// that is away), so the pages between are counted. After TaynanGT's fix in
/// TaynanGT/Vice-Tay (af7a9ed).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    // Streamed textures lie in views of physical pages, of which the runtime
    // knows which are there: one look, where the host was asked for every
    // 64 KiB of the texture (and once more for each that is not there).
    // `LEONIDA_MAPPED_BY_VIEWS=0`: the host is asked, as before.
    static BY_VIEWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *BY_VIEWS.get_or_init(|| std::env::var_os("LEONIDA_MAPPED_BY_VIEWS").is_none_or(|v| v != "0"))
        && let Some(there) = crate::inplace::shown_bytes(start, len)
    {
        return there;
    }
    if !by_query() && committed(at, 1) {
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("LEONIDA_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `LEONIDA_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        let mut there = 0u64;
        let mut block = start & !(BLOCK - 1);
        while block < end {
            let (lo, hi) = (block.max(start), block.saturating_add(BLOCK).min(end));
            if readable(lo, 1, true).0 == 1 {
                there += (hi - lo) as u64;
            }
            block = block.saturating_add(BLOCK);
        }
        return there;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if info.State == MEM_COMMIT && info.Protect & (PAGE_GUARD | PAGE_NOACCESS) == 0 {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// The staging state of a title texture, made on first use.
fn staging(resource: This, copy: &crate::resource::HostTexture, first: u32) -> Option<Arc<Staging>> {
    let texture = &copy.texture;
    // Asked before the table is locked: the sweep lets go of a staging
    // buffer with its texture's host side locked, in that order.
    let on_demand = crate::resource::host_tiled(resource).is_some();
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(resource as usize))
        && s.first <= first.max(copy.base)
        && s.serial == copy.serial
    {
        return Some(s.clone());
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    // LOCAL (fxceless #489, "Fix stale frames in the opening video"): the
    // software-decoded movie's planes are linear single-level R8 textures
    // the decoder can write through another view of the same pages, which
    // the guard on the sampled view does not see: with a hash every eighth
    // frame the movie replayed its ring of three old frames (A, B, C, A, B,
    // C). Those are hashed at every check. `LEONIDA_VIDEO_PLANES=0`: as before.
    static PLANES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let guard_view = !(*PLANES.get_or_init(|| std::env::var_os("LEONIDA_VIDEO_PLANES").is_none_or(|v| v != "0"))
        && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM
        && d.MipLevels == 1
        && d.DepthOrArraySize == 1
        && layout.desc.swizzle == leonida_formats::texture::Swizzle::LINEAR);
    // Which one-level R8 textures count as video planes, to check the rule
    // against the title's (the first few only).
    if d.Format == windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8_UNORM && d.MipLevels == 1 {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
            tracing::info!(
                width = d.Width,
                height = d.Height,
                layers = d.DepthOrArraySize,
                swizzle = ?layout.desc.swizzle,
                video_plane = !guard_view,
                "a one-level R8 texture staged"
            );
        }
    }
    let level0 = copy.base;
    let mips = level0 + u32::from(d.MipLevels);
    let first = crate::resource::read_from(&layout, first).max(level0).min(mips - 1);
    let read = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips - first
    } else {
        (mips - first) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first - level0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let (piece, buffer, base, data) = match crate::pool::staging(host, total) {
        Some((piece, buffer, base, data)) => (Some(piece), buffer, base, data),
        None => {
            let speculative = PICKING.get().is_some() && !BAKING.get();
            if crate::residency::upload_refused()
                || (speculative && !crate::residency::allow_staging_growth(false))
            {
                crate::residency::note_staging_deferred();
                return None;
            }
            let (buffer, data) = host.upload_buffer(total)?;
            crate::host::name(&buffer, || {
                format!(
                    "staging of {resource:?} {}x{}x{} f{}",
                    d.Width, d.Height, d.DepthOrArraySize, d.Format.0
                )
            });
            (None, buffer, 0, data)
        }
    };
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    let s = Arc::new(Staging {
        buffer,
        base,
        _piece: piece,
        #[cfg(feature = "diagnostics")]
        size: total,
        data,
        footprints,
        rows,
        layout,
        mips,
        first,
        level0,
        read,
        serial: copy.serial,
        holds: copy.holds.clone(),
        once: std::sync::atomic::AtomicBool::new(once() && !on_demand && PICKING.get().is_some()),
        bytes: total,
        memory,
        guard_view,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        expected: std::sync::atomic::AtomicU64::new(0),
        on_demand,
        detiled: std::sync::atomic::AtomicU32::new(0),
        judged: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        waiting: std::sync::atomic::AtomicU64::new(0),
        exact: std::sync::atomic::AtomicBool::new(BAKING.get()),
    });
    map.insert(resource as usize, s.clone());
    Some(s)
}

#[cfg(test)]
mod prelude_upload_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering::Release};

    /// Only the pair the title's aliased views have is copied from texture to texture: a
    /// 32-bit integer texture read as R9G9B9E5. Any other pair keeps its buffer.
    #[test]
    fn only_r32_integers_read_as_shared_exponent_are_copied_directly() {
        assert!(direct_pair(42, 67));
        assert!(direct_pair(43, 67));
        // (the other way round, the same format, a float written, another 32-bit format read)
        assert!(!direct_pair(67, 42));
        assert!(!direct_pair(42, 42));
        assert!(!direct_pair(41, 67));
        assert!(!direct_pair(42, 28));
    }

    /// (After the tests of Belobug/VIctory-Belobug-AMD 5d6bd84.)
    #[test]
    fn a_buffer_is_copied_when_it_never_was_and_when_it_was_detiled_since() {
        let uploaded = AtomicBool::new(false);
        let dirty = AtomicBool::new(true);
        // The first list of the first submission, its check done.
        assert_eq!(claim_upload(&uploaded, &dirty), Some(true));
        // A second list of that submission, and one of the next with the
        // texture as it was: no copy.
        assert_eq!(claim_upload(&uploaded, &dirty), None);
        assert_eq!(claim_upload(&uploaded, &dirty), None);
        // A check found it changed: copied in the same submission, and so at
        // every change that follows.
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
        dirty.store(true, Release);
        assert_eq!(claim_upload(&uploaded, &dirty), Some(false));
        assert_eq!(claim_upload(&uploaded, &dirty), None);
    }

    /// A video's ring of three pictures, one of them held for a frame: none
    /// is shown as it was before its last change.
    #[test]
    fn a_ring_of_three_shows_no_picture_from_before() {
        let ring: [(AtomicBool, AtomicBool); 3] = std::array::from_fn(|_| (AtomicBool::new(false), AtomicBool::new(true)));
        let mut on_card = [0u32; 3];
        // (Slot, the picture in it, whether the check found it changed.)
        let frames = [
            (0, 1, true),
            (1, 2, true),
            (2, 3, true),
            (0, 4, true),
            (1, 5, true),
            (1, 5, false),
            (2, 6, true),
            (0, 7, true),
            (1, 8, true),
            (2, 9, true),
        ];
        for (slot, picture, changed) in frames {
            let (uploaded, dirty) = &ring[slot];
            if changed {
                dirty.store(true, Release);
            }
            if claim_upload(uploaded, dirty).is_some() {
                on_card[slot] = picture;
            }
            assert_eq!(on_card[slot], picture, "slot {slot}");
        }
    }

    /// On the host: lists recorded while the texture's memory held one thing,
    /// as a frame's lists are with `LEONIDA_THIN=1`, read what it holds when
    /// they are submitted; the first of a submission brings it, ahead of its
    /// own commands, and nothing is brought twice.
    #[test]
    fn a_list_recorded_before_a_change_reads_it_at_its_submission() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const COPY_SOURCE: u32 = 0x800;
        let Some(host) = crate::host::host() else { return };
        if !prelude_upload() {
            return;
        }
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        let paint = |seed: usize| {
            // SAFETY: the memory above.
            unsafe { (0..whole).for_each(|i| at.add(i).write((i * seed + i / 509 + seed) as u8)) };
        };
        paint(13);
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (1024usize, 64usize);
        // Level 0 as the layout says title memory has it now.
        let now = || {
            let mut level = vec![0u8; pitch * rows];
            // SAFETY: the memory above.
            let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
            layout.detile(tiled, 0, 0, &mut level, pitch, pitch * rows).unwrap();
            level
        };
        // A list that reads the texture as a title's copy from it does: level
        // 0 goes into a buffer of its own.
        let reader = || {
            let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
            let list = host.new_list().unwrap();
            upload_from(&list, texture, 0);
            crate::list::ensure_state(&list, texture, COPY_SOURCE);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(&back) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                            Width: 256,
                            Height: 256,
                            Depth: 1,
                            RowPitch: pitch as u32,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
            list.close();
            (list, back)
        };
        let read = |back: &ID3D12Resource| {
            let mut data = std::ptr::null_mut();
            // SAFETY: a read-back buffer of that size, whose list has run.
            unsafe {
                back.Map(0, None, Some(&mut data)).unwrap();
                let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows).to_vec();
                back.Unmap(0, None);
                seen
            }
        };
        // The first upload.
        let (first, back) = reader();
        assert_eq!(first.prelude_upload_count(), 1, "the copy is left to the prelude");
        let claimed = CLAIMED.get();
        host.execute(&[&first]);
        assert_eq!(CLAIMED.get(), claimed + 1);
        assert!(read(&back) == now(), "what the memory held at the submission");
        // (Once more with nothing changed: as before, a list recorded behind a
        // texture's first check copied it again, and only the lists recorded
        // after a check that found nothing left the copy out.)
        let (same, back) = reader();
        host.execute(&[&same]);
        assert_eq!(CLAIMED.get(), claimed + 1, "nothing changed: nothing is copied");
        assert!(read(&back) == now());
        // Three lists recorded with the memory as it was, and then it changes.
        let (a, back_a) = reader();
        let (b, back_b) = reader();
        let (c, back_c) = reader();
        let before = now();
        paint(29);
        assert!(before != now());
        host.execute(&[&a]);
        assert!(read(&back_a) == now(), "the list recorded before the change reads the change");
        // A change between two submissions is the later one's.
        paint(31);
        let third = now();
        host.execute(&[&b]);
        paint(37);
        host.execute(&[&c]);
        assert!(read(&back_b) == third && read(&back_c) == now());
        // In one submission the first list brings it for both.
        let (d, back_d) = reader();
        let (e, back_e) = reader();
        paint(41);
        let claimed = CLAIMED.get();
        host.execute(&[&d, &e]);
        assert_eq!(CLAIMED.get(), claimed + 1, "the first list of the submission brings it, the second finds it there");
        assert!(read(&back_d) == now() && read(&back_e) == now());
        // Nothing changed: nothing is copied, and the card still has it.
        let (f, back_f) = reader();
        host.execute(&[&f]);
        assert_eq!(CLAIMED.get(), claimed + 1, "a buffer that is on the card is not copied again");
        assert!(read(&back_f) == now());
    }

    /// Host writes as their lists' submissions note them: they leave out the
    /// prelude uploads of other lists, not those of the list that wrote the
    /// texture (its prelude runs ahead of its copy); once two lists wrote it,
    /// those of every list; a texture released starts anew.
    #[test]
    fn a_host_write_is_another_lists_until_the_texture_is_released() {
        // (Odd numbers, which no texture and no command list has.)
        let (texture, writer, reader) = (0x51, 0x53, 0x55);
        assert!(!written_by_another(texture, writer) && !written_by_another(texture, reader));
        note_written(texture, writer);
        assert!(!written_by_another(texture, writer), "the writer's own upload runs ahead of its copy");
        assert!(written_by_another(texture, reader));
        // The writer submitted again.
        note_written(texture, writer);
        assert!(!written_by_another(texture, writer) && written_by_another(texture, reader));
        // A second list writes it.
        note_written(texture, reader);
        assert!(written_by_another(texture, writer) && written_by_another(texture, reader));
        forget(texture);
        assert!(!written_by_another(texture, writer) && !written_by_another(texture, reader));
    }

    /// On the host: a list recorded a moment before another list's copy into
    /// a texture, as on another recording thread, and submitted after it,
    /// alone or behind it in one submission, reads what the copy wrote: its
    /// prelude's upload from title memory is left out. A list submitted ahead
    /// of the copy's, and the list that makes the copy itself, keep theirs; a
    /// texture released before the copy's list is submitted is not noted.
    #[test]
    fn a_list_submitted_after_a_host_write_reads_the_write() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let Some(host) = crate::host::host() else { return };
        if !prelude_upload() || !upload_guard() {
            return;
        }
        // 256x256 BC7, nine levels, as the decoration bake's make-up textures;
        // level 0 is 64 rows of 1,024 bytes.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        let (pitch, rows) = (1024usize, 64usize);
        let bytes = pitch * rows;
        // A title texture in memory of our own, of made-up bytes.
        let title_texture = |seed: usize| {
            // SAFETY: memory of our own that stays.
            let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            // SAFETY: the memory above.
            unsafe { (0..whole).for_each(|i| at.add(i).write((i * seed + i / 509 + seed) as u8)) };
            let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
            crate::resource::want_level(texture, 0);
            texture
        };
        // Level 0 of a host copy, and a buffer laid out as it.
        let level0 = |copy: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(copy) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let laid_out = |buffer: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                        Width: 256,
                        Height: 256,
                        Depth: 1,
                        RowPitch: pitch as u32,
                    },
                },
            },
        };
        // A list reads the texture, as a draw that samples it does: its
        // prelude uploads it, and level 0 goes into a buffer of its own.
        let reads = |list: &HostList, texture: This| {
            let copy = crate::resource::host_copy(texture).unwrap();
            let back = host.read_back_buffer(bytes as u64).unwrap();
            upload_from(list, texture, 0);
            crate::list::ensure_state(list, texture, COPY_SOURCE);
            // SAFETY: an open list and live resources.
            unsafe { list.list.CopyTextureRegion(&laid_out(&back), 0, 0, 0, &level0(&copy.texture), None) };
            back
        };
        // The bake's copy into level 0, of 0x5a bytes, noted as `crate::list`
        // notes a copy into a title texture.
        let bakes = |list: &HostList, texture: This| {
            let copy = crate::resource::host_copy(texture).unwrap();
            let (from, data) = host.upload_buffer(bytes as u64).unwrap();
            // SAFETY: the buffer's mapped bytes.
            unsafe { std::ptr::write_bytes(data, 0x5a, bytes) };
            crate::list::ensure_state(list, texture, COPY_DEST);
            // SAFETY: an open list and live resources.
            unsafe { list.list.CopyTextureRegion(&level0(&copy.texture), 0, 0, 0, &laid_out(&from), None) };
            host_written(texture);
            host_write_listed(list, texture, &copy.texture);
            from
        };
        let seen = |back: &ID3D12Resource| {
            let mut data = std::ptr::null_mut();
            // SAFETY: a read-back buffer of that size, whose list has run.
            unsafe {
                back.Map(0, None, Some(&mut data)).unwrap();
                let seen = std::slice::from_raw_parts(data.cast::<u8>(), bytes).to_vec();
                back.Unmap(0, None);
                seen
            }
        };
        let baked = vec![0x5au8; bytes];
        // Recorded a moment before the bake's list and submitted after it:
        // alone, then behind it in one submission.
        for together in [false, true] {
            let made_up = title_texture(13 + usize::from(together));
            let reader = host.new_list().unwrap();
            let back = reads(&reader, made_up);
            assert_eq!(reader.prelude_upload_count(), 1, "the copy is left to the prelude");
            reader.close();
            let baker = host.new_list().unwrap();
            let _from = bakes(&baker, made_up);
            baker.close();
            let (claimed, left_out) = (CLAIMED.get(), LEFT_OUT.get());
            if together {
                host.execute(&[&baker, &reader]);
            } else {
                host.execute(&[&baker]);
                host.execute(&[&reader]);
            }
            assert_eq!((CLAIMED.get(), LEFT_OUT.get()), (claimed, left_out + 1), "the upload is left out");
            assert!(seen(&back) == baked, "the list reads the bake");
        }
        let left_out = LEFT_OUT.get();
        // Ahead of the bake's list in one submission: its upload is made.
        let stubble = title_texture(29);
        let reader = host.new_list().unwrap();
        let _back = reads(&reader, stubble);
        reader.close();
        let baker = host.new_list().unwrap();
        let _from = bakes(&baker, stubble);
        baker.close();
        let claimed = CLAIMED.get();
        host.execute(&[&reader, &baker]);
        assert_eq!(CLAIMED.get(), claimed + 1, "the upload ahead of the bake is made");
        // The list that bakes reads the texture first: its prelude's upload is
        // made, and its own copy lies over it.
        let beard = title_texture(31);
        let both = host.new_list().unwrap();
        let back = reads(&both, beard);
        let _from = bakes(&both, beard);
        both.close();
        let claimed = CLAIMED.get();
        host.execute(&[&both]);
        assert_eq!(CLAIMED.get(), claimed + 1, "the writer's own upload is made");
        assert_eq!(LEFT_OUT.get(), left_out, "nothing else is left out");
        assert!(seen(&back) != baked, "read before the copy");
        // The title released a texture after the copy into it was recorded
        // and before that list was submitted: not noted, so a texture made at
        // its address later has the uploads of every list made. (0x55: no
        // list's.)
        let gone = title_texture(37);
        let baker = host.new_list().unwrap();
        let _from = bakes(&baker, gone);
        baker.close();
        forget(gone as usize);
        host.execute(&[&baker]);
        assert!(!written_by_another(gone as usize, 0x55), "a texture released before the submission is not noted");
    }
}

#[cfg(test)]
mod title_memory_tests {
    use super::with_title;

    /// A streamed texture whose first and last pages are not mapped can
    /// still have readable pages between them (its first resident level
    /// need not lie at the start of its memory): they are counted, and a
    /// page committed but not readable is not. After TaynanGT's fix in
    /// TaynanGT/Vice-Tay (af7a9ed).
    #[test]
    fn mapped_bytes_counts_readable_pages_between_unmapped_ends() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 4096;
        // SAFETY: every address is inside this test's own reservation.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let middle = base.add(2 * PAGE).cast();
            assert_eq!(VirtualAlloc(middle, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE), middle);
            let blocked = base.add(5 * PAGE).cast();
            assert_eq!(VirtualAlloc(blocked, PAGE, MEM_COMMIT, PAGE_NOACCESS), blocked);
            let resident = super::mapped_bytes(base.add(19), 7 * PAGE);
            let empty = super::mapped_bytes(base, 2 * PAGE);
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            assert_eq!(resident, (2 * PAGE) as u64, "the two readable pages in the middle");
            assert_eq!(empty, 0, "nothing mapped");
        }
    }

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }
}

/// How long this PC's card takes to make the allocations a staged texture needs, for
/// `cargo test -p leonida-gpu allocation_costs -- --ignored --nocapture`.
#[cfg(test)]
mod allocation_costs {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn texture(size: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size),
            Height: size,
            DepthOrArraySize: 1,
            MipLevels: 0,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    fn buffer(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        }
    }

    fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_HEAP_FLAGS, desc: &D3D12_RESOURCE_DESC) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let state = if kind == D3D12_HEAP_TYPE_UPLOAD { D3D12_RESOURCE_STATE_GENERIC_READ } else { D3D12_RESOURCE_STATE_COMMON };
        let mut out = None;
        // SAFETY: plain creation.
        unsafe { device.CreateCommittedResource(&heap, flags, desc, state, None, &mut out) }.expect("committed");
        out.unwrap()
    }

    fn timed(what: &str, n: usize, threads: usize, make: &(dyn Fn(usize) -> ID3D12Resource + Sync)) {
        let began = std::time::Instant::now();
        let all: Vec<_> = std::thread::scope(|s| {
            (0..threads)
                .map(|t| s.spawn(move || (t..n).step_by(threads).map(make).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let took = began.elapsed().as_secs_f64() * 1e3;
        println!("{what}, {threads} thread(s): {n} in {took:.1} ms, {:.0} us each", took * 1e3 / n as f64);
        drop(all);
    }

    /// What a look at how much of a texture is there costs: by questions to
    /// the host, and by the runtime's record of its views.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn look_costs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const BLOCK: usize = 64 << 10;
        for (name, blocks, there) in [("350 KB, all there", 6, 6), ("22 MB, all there", 350, 350), ("22 MB, 1 MB there", 350, 16)] {
            let make = || {
                // SAFETY: a reservation of our own, of which the first part
                // is committed and touched.
                unsafe {
                    let at = VirtualAlloc(std::ptr::null(), blocks * BLOCK, MEM_RESERVE, PAGE_READWRITE);
                    VirtualAlloc(at, there * BLOCK, MEM_COMMIT, PAGE_READWRITE);
                    std::ptr::write_bytes(at.cast::<u8>(), 1, there * BLOCK);
                    at as usize
                }
            };
            let (asked, noted) = (make(), make());
            for block in 0..there {
                crate::title_memory_view(noted + block * BLOCK, BLOCK, 9, 0);
            }
            for (how, at) in [("asking the host", asked), ("by the views", noted)] {
                const N: u32 = 200;
                let began = std::time::Instant::now();
                for _ in 0..N {
                    assert_eq!(super::mapped_bytes(at as *const u8, blocks * BLOCK), (there * BLOCK) as u64);
                }
                println!("{name}, {how}: {:.1} us a look", began.elapsed().as_secs_f64() * 1e6 / f64::from(N));
            }
            crate::inplace::views_gone(noted, blocks * BLOCK);
        }
    }

    /// The digest tells every length and every changed byte apart, zeros
    /// among them: the one `digest` takes, and each of its two versions.
    #[test]
    fn a_digest_tells_bytes_apart() {
        tells_bytes_apart(super::digest);
        tells_bytes_apart(super::digest_folded);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("aes") {
            // SAFETY: the processor has AES-NI.
            tells_bytes_apart(|bytes| unsafe { super::digest_aes(bytes) });
        }
    }

    fn tells_bytes_apart(digest: impl Fn(&[u8]) -> super::Digest) {
        let zeros = [0u8; 400];
        let mut seen: Vec<super::Digest> = (0..400).map(|n| digest(&zeros[..n])).collect();
        for at in 0..400 {
            for value in [1u8, 0x80, 0xff] {
                let mut bytes = zeros;
                bytes[at] = value;
                seen.push(digest(&bytes));
            }
        }
        let text: Vec<u8> = (0..400u32).map(|i| ((i * 37) >> 2) as u8).collect();
        for at in 0..399 {
            let mut bytes = text.clone();
            bytes.swap(at, at + 1);
            if bytes != text {
                seen.push(digest(&bytes));
            }
        }
        seen.push(digest(&text));
        let n = seen.len();
        seen.sort_unstable_by_key(|d| d.0);
        seen.dedup();
        assert_eq!(seen.len(), n);
        assert_eq!(digest(&text), digest(&text.clone()));
    }

    /// The digests of `base` with each one bit of `bits` turned over, and each two of them: how
    /// many of them are another's.
    #[cfg(target_arch = "x86_64")]
    fn collisions_among_flips(
        digest: &dyn Fn(&[u8]) -> super::Digest,
        base: &[u8],
        bits: &[usize],
    ) -> usize {
        let mut all = vec![digest(base).0];
        for (k, &a) in bits.iter().enumerate() {
            let mut once = base.to_vec();
            once[a / 8] ^= 1 << (a % 8);
            all.push(digest(&once).0);
            for &c in &bits[k + 1..] {
                let mut twice = once.clone();
                twice[c / 8] ^= 1 << (c % 8);
                all.push(digest(&twice).0);
            }
        }
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        n - all.len()
    }

    /// [`super::digest_aes`] with its lanes met by one round each, as it was first written: the
    /// negative control of `no_two_changes_cancel_in_the_aes_digest`.
    ///
    /// # Safety
    /// The processor has AES-NI and SSE2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "aes,sse2")]
    unsafe fn aes_digest_met_by_one_round(bytes: &[u8]) -> super::Digest {
        use std::arch::x86_64::{
            __m128i, _mm_aesenc_si128, _mm_loadu_si128, _mm_set_epi64x, _mm_storeu_si128,
        };
        // SAFETY: as in `digest_aes`.
        unsafe {
            let key = |i: u64| {
                _mm_set_epi64x(
                    (i.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ 0x9e37) as i64,
                    !i.wrapping_mul(0x9e37_79b9_7f4a_7c15) as i64,
                )
            };
            let mut lane: [__m128i; 8] = std::array::from_fn(|i| key(i as u64 + 1));
            let mut absorb = |block: &[u8; 128]| {
                let at = block.as_ptr().cast::<__m128i>();
                for (i, one) in lane.iter_mut().enumerate() {
                    *one = _mm_aesenc_si128(*one, _mm_loadu_si128(at.add(i)));
                }
            };
            let mut blocks = bytes.chunks_exact(128);
            for block in &mut blocks {
                absorb(block.try_into().unwrap_or(&[0; 128]));
            }
            let rest = blocks.remainder();
            let mut last = [0u8; 128];
            last[..rest.len()].copy_from_slice(rest);
            absorb(&last);
            let len = _mm_set_epi64x(bytes.len() as i64, !(bytes.len() as i64));
            let a = _mm_aesenc_si128(_mm_aesenc_si128(lane[0], lane[1]), key(20));
            let b = _mm_aesenc_si128(_mm_aesenc_si128(lane[2], lane[3]), len);
            let c = _mm_aesenc_si128(_mm_aesenc_si128(lane[4], lane[5]), key(21));
            let d = _mm_aesenc_si128(_mm_aesenc_si128(lane[6], lane[7]), key(22));
            let e = _mm_aesenc_si128(_mm_aesenc_si128(a, b), key(23));
            let f = _mm_aesenc_si128(_mm_aesenc_si128(c, d), key(24));
            let met = _mm_aesenc_si128(_mm_aesenc_si128(e, f), key(25));
            let mut out = [0u8; 16];
            _mm_storeu_si128(out.as_mut_ptr().cast(), met);
            super::Digest(u128::from_le_bytes(out))
        }
    }

    /// Pairs of one-bit changes, in 520 bytes of noise and of zeros (four 128-byte blocks and a
    /// tail, the places a lane's change meets another's) and in 4 KiB of both spread over its
    /// blocks: no two have the same digest, as with the folded one; the version whose lanes meet
    /// by one round has some (83 of them in this test; a first version with four lanes, 1,328 in a
    /// million pairs).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn no_two_changes_cancel_in_the_aes_digest() {
        if !std::arch::is_x86_feature_detected!("aes") {
            return;
        }
        let mut state = 0x1234_5678_9ABC_DEF1_u64;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state as u8
                })
                .collect()
        };
        // Every seventh bit of 520 bytes and the 64 of the last eight.
        let mut near: Vec<usize> = (0..520 * 8)
            .filter(|b| b % 7 == 0)
            .chain(4096..4160)
            .collect();
        near.sort_unstable();
        near.dedup();
        // A bit in each of eleven places of each of 32 blocks, and the end of 4 KiB.
        let mut spread: Vec<usize> = Vec::new();
        for block in 0..32 {
            for place in [0usize, 3, 4, 15, 16, 20, 31, 64, 67, 112, 127] {
                spread.push((block * 128 + place) * 8 + (block + place) % 8);
            }
        }
        spread.extend((4096 - 70..4096).map(|b| b * 8 + 1));
        spread.sort_unstable();
        spread.dedup();
        let real = |bytes: &[u8]| {
            // SAFETY: the processor has AES-NI.
            unsafe { super::digest_aes(bytes) }
        };
        let control = |bytes: &[u8]| {
            // SAFETY: the processor has AES-NI.
            unsafe { aes_digest_met_by_one_round(bytes) }
        };
        let (mut thin, mut thick) = (0, 0);
        for (base, bits) in [
            (noise(520), &near),
            (vec![0; 520], &near),
            (noise(4096), &spread),
            (vec![0; 4096], &spread),
        ] {
            assert_eq!(
                collisions_among_flips(&real, &base, bits),
                0,
                "{} bytes",
                base.len()
            );
            thin += collisions_among_flips(&control, &base, bits);
            if base.len() == 520 {
                thick += collisions_among_flips(&super::digest_folded, &base, bits);
            }
        }
        println!(
            "pairs of changes with one digest: folded {thick}, met by one round {thin}, real 0"
        );
        assert_eq!(thick, 0, "the folded digest");
        assert!(
            thin > 20,
            "the control has {thin} of them: the test could not tell it from the real one"
        );
    }

    /// The two versions of the digest, in GB/s over buffers of 16 KiB to 256 MiB (best of five):
    /// `cargo test --release -p leonida-gpu --lib digest_speeds -- --ignored --nocapture`.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "a measurement, not a check"]
    fn digest_speeds() {
        if !std::arch::is_x86_feature_detected!("aes") {
            return;
        }
        let versions: [(&str, &dyn Fn(&[u8]) -> super::Digest); 2] = [
            ("folded", &super::digest_folded),
            // SAFETY: the processor has AES-NI.
            ("aes", &|bytes| unsafe { super::digest_aes(bytes) }),
        ];
        for len in [16usize << 10, 256 << 10, 2 << 20, 32 << 20, 256 << 20] {
            let bytes: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect();
            let runs = ((1usize << 30) / len).max(4);
            for (name, digest) in versions {
                std::hint::black_box(digest(&bytes));
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let began = std::time::Instant::now();
                    for _ in 0..runs {
                        std::hint::black_box(digest(std::hint::black_box(&bytes)));
                    }
                    best = best.min(began.elapsed().as_secs_f64() / runs as f64);
                }
                println!(
                    "{name:>6} {:>7} KiB: {:6.1} GB/s",
                    len >> 10,
                    len as f64 / best / 1e9
                );
            }
        }
    }

    /// A change of one bit turns over half the 128 bits of the digest, on average, in a
    /// megabyte as in a short run, whichever lane it is in.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_changed_bit_turns_half_the_aes_digest_over() {
        if !std::arch::is_x86_feature_detected!("aes") {
            return;
        }
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let real = |bytes: &[u8]| {
            // SAFETY: the processor has AES-NI.
            unsafe { super::digest_aes(bytes) }
        };
        for len in [1usize, 15, 16, 127, 128, 129, 1000, 1 << 20] {
            let bytes: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            let was = real(&bytes).0;
            let flips = 300.min(len * 8);
            let mut turned = 0u32;
            let mut least = u32::MAX;
            for _ in 0..flips {
                let bit = (next() as usize) % (len * 8);
                let mut once = bytes.clone();
                once[bit / 8] ^= 1 << (bit % 8);
                let now = (real(&once).0 ^ was).count_ones();
                turned += now;
                least = least.min(now);
            }
            let mean = f64::from(turned) / flips as f64;
            assert!((60.0..68.0).contains(&mean), "{len} bytes: {mean}");
            assert!(least > 30, "{len} bytes: a flip turned over {least} bits");
        }
    }

    /// The spread places lie one in each whole 64 KiB step, inside the span,
    /// and no more of them than asked for.
    #[test]
    fn spread_places_lie_in_every_step_or_at_even_distances() {
        use super::{SPREAD_BYTES, SPREAD_STEP, spread_places};
        // Under one whole step: none (the three windows read 48 KiB of it).
        assert_eq!(spread_places(SPREAD_STEP - 1, 64).count(), 0);
        assert_eq!(spread_places(2 << 20, 0).count(), 0);
        // 2 MiB: 32 steps, one place in the middle of each.
        let places: Vec<usize> = spread_places(2 << 20, 64).collect();
        assert_eq!(places.len(), 32);
        for (step, &at) in places.iter().enumerate() {
            assert_eq!(at, step * SPREAD_STEP + SPREAD_STEP / 2);
        }
        // 22 MiB and a byte: 352 steps, 64 places, each in a step of its
        // own, the first in the first step, all inside the span.
        let len = (22 << 20) + 1;
        let places: Vec<usize> = spread_places(len, 64).collect();
        assert_eq!(places.len(), 64);
        assert_eq!(places[0], SPREAD_STEP / 2);
        assert!(places.windows(2).all(|w| w[1] >= w[0] + SPREAD_STEP));
        assert!(places.iter().all(|&at| at + SPREAD_BYTES <= len));
    }

    /// A byte the title writes after the upload outside the three windows of
    /// the fingerprint: not seen without the spread places, seen with them,
    /// and told apart from a change the windows see.
    #[test]
    fn a_change_between_the_windows_is_seen_by_the_spread_places() {
        use super::{SPREAD_STEP, fingerprint_spread, spread_differs_alone};
        // 2 MiB, as a 2048x1024 block-compressed texture's levels.
        let mut memory: Vec<u8> = (0..2usize << 20).map(|i| (i.wrapping_mul(2654435761) >> 11) as u8).collect();
        let (at, len) = (memory.as_ptr() as u64, memory.len() as u64);
        let (plain, spread) = (fingerprint_spread(at, len, 0), fingerprint_spread(at, len, 64));
        assert_ne!(plain, 0);
        assert_ne!(spread, 0);
        assert_eq!(fingerprint_spread(at, len, 64), spread);
        // The middle of the fifth 64 KiB step: in the level below the
        // largest, where none of the three windows reads.
        let place = 4 * SPREAD_STEP + SPREAD_STEP / 2 + 100;
        memory[place] ^= 0x40;
        assert_eq!(fingerprint_spread(at, len, 0), plain, "the three windows do not read there");
        let now = fingerprint_spread(at, len, 64);
        assert_ne!(now, spread);
        assert!(spread_differs_alone(now, spread));
        memory[place] ^= 0x40;
        assert_eq!(fingerprint_spread(at, len, 64), spread);
        // A change in the first window: seen either way, and not the spread
        // places' alone.
        memory[5] ^= 1;
        assert_ne!(fingerprint_spread(at, len, 0), plain);
        let now = fingerprint_spread(at, len, 64);
        assert_ne!(now, spread);
        assert!(!spread_differs_alone(now, spread));
        memory[5] ^= 1;
        // What a look costs with and without them (printed, not checked).
        for places in [0, 64] {
            const N: u32 = 2000;
            let began = std::time::Instant::now();
            for _ in 0..N {
                std::hint::black_box(fingerprint_spread(at, len, places));
            }
            println!(
                "a look at 2 MiB with {places} spread places: {:.1} us",
                began.elapsed().as_secs_f64() * 1e6 / f64::from(N)
            );
        }
    }

    /// What a texture met for the first time costs, by step, in
    /// milliseconds a megabyte on one thread: for whether a store of
    /// detiled copies on disk could be worth it (its key is a hash of the
    /// title's bytes, so reading and hashing them stay; `LEONIDA_BENCH_FILE`
    /// is a big file to read past the system's cache).
    #[test]
    #[ignore = "a measurement, not a check"]
    fn cold_texture_costs() {
        let Some(host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 1024, 0, 1024, 0xb_0001, 98, 1, 0, 0x105, 0, 0];
        // SAFETY: 56 bytes in the description's layout.
        let desc = unsafe { desc.as_ptr().cast::<crate::resource::ResourceDesc>().read_unaligned() };
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0].layout.clone();
        let size = layout.size as usize;
        let title: Vec<u8> = (0..size).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let (_buffer, up) = host.upload_buffer(2 * layout.size).unwrap();
        // SAFETY: the mapping.
        let up = unsafe { std::slice::from_raw_parts_mut(up, 2 * size) };
        let mut read = vec![0u8; size];
        const N: u32 = 200;
        let per_mb = |t: std::time::Duration| t.as_secs_f64() * 1e3 / (f64::from(N) * size as f64 / 1e6);
        let timed = |what: &str, f: &mut dyn FnMut()| {
            f();
            let started = std::time::Instant::now();
            (0..N).for_each(|_| f());
            println!("{what}: {:.3} ms/MB", per_mb(started.elapsed()));
        };
        timed("read through the kernel or a safe copy", &mut || {
            std::hint::black_box(crate::host::read_into(title.as_ptr(), &mut read));
        });
        timed("blake3", &mut || {
            std::hint::black_box(blake3::hash(&title));
        });
        timed("digest", &mut || {
            std::hint::black_box(super::digest(&title));
        });
        timed("detiled into upload memory", &mut || {
            let mut at = 0;
            for (mip, m) in layout.mips.iter().enumerate() {
                let pitch = (m.width as usize * 16).next_multiple_of(256);
                let len = pitch * m.height as usize;
                layout.detile(&title, mip as u32, 0, &mut up[at..at + len], pitch, len).unwrap();
                at += len.next_multiple_of(512);
            }
        });
        timed("copied into upload memory", &mut || up[..size].copy_from_slice(&title));
        if let Some(file) = std::env::var_os("LEONIDA_BENCH_FILE") {
            use std::os::windows::fs::{FileExt, OpenOptionsExt};
            const NO_BUFFERING: u32 = 0x2000_0000;
            let file = std::fs::OpenOptions::new().read(true).custom_flags(NO_BUFFERING).open(file).unwrap();
            let len = file.metadata().unwrap().len();
            let mut block = vec![0u8; size + 4096];
            let skew = block.as_ptr().align_offset(4096);
            let n = size / 4096 * 4096;
            let mut at = 0u64;
            timed("read from the disk, one request at a time", &mut || {
                at = (at + 7919 * 4096 * 64) % (len - n as u64) / 4096 * 4096;
                file.seek_read(&mut block[skew..skew + n], at).unwrap();
            });
        }
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn allocation_costs() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let not_zeroed = D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
        const N: usize = 1000;
        for size in [128u32, 512, 1024] {
            let (t, b) = (texture(size), buffer(u64::from(size * size) * 4 / 3 + 65536));
            println!("-- BC7 {size}x{size}");
            for threads in [1, 4, 8] {
                timed("texture committed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, &t));
                timed("texture committed not zeroed", N, threads, &|_| committed(device, D3D12_HEAP_TYPE_DEFAULT, not_zeroed, &t));
                let mapped = |flags| {
                    let b = &b;
                    move |_| {
                        let r = committed(device, D3D12_HEAP_TYPE_UPLOAD, flags, b);
                        let mut data = std::ptr::null_mut();
                        // SAFETY: a live upload buffer.
                        unsafe { r.Map(0, None, Some(&mut data)) }.unwrap();
                        // SAFETY: the first byte of the mapping (its first touch).
                        unsafe { data.cast::<u8>().write_volatile(1) };
                        r
                    }
                };
                timed("staging committed and mapped", N, threads, &mapped(D3D12_HEAP_FLAG_NONE));
                timed("staging committed and mapped, not zeroed", N, threads, &mapped(not_zeroed));
            }
            // SAFETY: plain query.
            let info = unsafe { device.GetResourceAllocationInfo(0, &[t]) };
            let per_heap = ((64u64 << 20) / info.SizeInBytes).max(1) as usize;
            let heaps: Vec<ID3D12Heap> = (0..N.div_ceil(per_heap))
                .map(|_| {
                    let desc = D3D12_HEAP_DESC {
                        SizeInBytes: per_heap as u64 * info.SizeInBytes,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | not_zeroed,
                        ..Default::default()
                    };
                    let mut heap = None;
                    // SAFETY: plain creation.
                    unsafe { device.CreateHeap(&desc, &mut heap) }.expect("heap");
                    heap.unwrap()
                })
                .collect();
            let place = |i: usize| {
                let mut out: Option<ID3D12Resource> = None;
                let at = (i % per_heap) as u64 * info.SizeInBytes;
                // SAFETY: a part of a live heap no other texture has.
                unsafe { device.CreatePlacedResource(&heaps[i / per_heap], at, &t, D3D12_RESOURCE_STATE_COMMON, None, &mut out) }.expect("placed");
                out.unwrap()
            };
            timed("texture placed in 64 MB heaps", N, 1, &place);
            timed("texture placed in 64 MB heaps", N, 8, &place);
        }
    }
}

#[cfg(all(test, windows))]
mod alias_cast_tests {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::s;

    use super::{TEST_ALIAS_CAST, TEST_ALIAS_COPIES, TEST_ALIAS_DIRECT};
    use crate::descriptor::View;
    use crate::descriptor::host::HostHeap;
    use crate::object::{This, guid};
    use leonida_shader::native::{ResourceType, RootType, UsedResource};
    use leonida_shader::resource::RootIndexedView;

    struct CastFlagGuard(Option<bool>, Option<bool>);

    impl CastFlagGuard {
        fn set(cast: Option<bool>, direct: Option<bool>) -> Self {
            let prev = (TEST_ALIAS_CAST.get(), TEST_ALIAS_DIRECT.get());
            TEST_ALIAS_CAST.set(cast);
            TEST_ALIAS_DIRECT.set(direct);
            Self(prev.0, prev.1)
        }
    }

    impl Drop for CastFlagGuard {
        fn drop(&mut self) {
            TEST_ALIAS_CAST.set(self.0);
            TEST_ALIAS_DIRECT.set(self.1);
        }
    }

    fn alloc_title_pages(bytes: usize) -> u64 {
        let layout = std::alloc::Layout::from_size_align(bytes.max(65536), 65536).unwrap();
        // SAFETY: non-zero aligned allocation kept alive for the test's title VA.
        unsafe { std::alloc::alloc_zeroed(layout) as u64 }
    }

    fn resource_iid() -> [u8; 16] {
        guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad])
    }

    fn tex_words(dim: u32, w: u32, h: u32, depth_or_layers: u16, mips: u16, fmt: u32, flags: u32) -> [u32; 14] {
        [
            dim,
            0,
            0,
            0,
            w,
            0,
            h,
            u32::from(depth_or_layers) | (u32::from(mips) << 16),
            fmt,
            1,
            0,
            0x105,
            flags,
            0,
        ]
    }

    #[repr(C, align(8))]
    struct AlignedWords([u32; 14]);

    fn make_source_at(address: u64, words: &[u32; 14]) -> This {
        let aligned = AlignedWords(*words);
        let iid = resource_iid();
        let mut out: This = std::ptr::null();
        let hr = crate::resource::create_at_address(
            std::ptr::null(),
            address,
            aligned.0.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(hr, 0, "create_at_address failed: {hr:#x}");
        out
    }

    #[derive(Clone, Copy)]
    enum RootSlot {
        SrvTable,
        UavTable,
        SrvUavTable,
        Uav(u32),
        Const(u32, u32),
    }

    fn serialize_root(
        device: &ID3D12Device,
        slots: &[RootSlot],
        point_sampler: bool,
    ) -> ID3D12RootSignature {
        let range = |kind, base, offset| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: 1,
            BaseShaderRegister: base,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: offset,
        };
        let r_srv = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0, 0)];
        let r_uav = [range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0, 0)];
        let r_srv_uav = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0, 1),
        ];
        let table = |ranges: &[D3D12_DESCRIPTOR_RANGE]| D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let params: Vec<D3D12_ROOT_PARAMETER> = slots
            .iter()
            .map(|&slot| match slot {
                RootSlot::SrvTable => table(&r_srv),
                RootSlot::UavTable => table(&r_uav),
                RootSlot::SrvUavTable => table(&r_srv_uav),
                RootSlot::Uav(reg) => D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 0 },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                RootSlot::Const(reg, count) => D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: reg,
                            RegisterSpace: 0,
                            Num32BitValues: count,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
            })
            .collect();
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: u32::from(point_sampler),
            pStaticSamplers: if point_sampler { &sampler } else { std::ptr::null() },
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let (mut blob, mut err): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
        // SAFETY: `params`, descriptor-range slices, and `sampler` live through serialization;
        // `blob` owns the serialized root-signature bytes while passed to `CreateRootSignature`.
        unsafe {
            if let Err(e) = D3D12SerializeRootSignature(
                &desc,
                D3D_ROOT_SIGNATURE_VERSION_1,
                &mut blob,
                Some(&mut err),
            ) {
                let msg = err.map_or_else(String::new, |b| {
                    String::from_utf8_lossy(std::slice::from_raw_parts(
                        b.GetBufferPointer().cast::<u8>(),
                        b.GetBufferSize(),
                    ))
                    .into_owned()
                });
                panic!("D3D12SerializeRootSignature failed ({e}): {msg}");
            }
            let blob = blob.unwrap();
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            device.CreateRootSignature(0, bytes).unwrap()
        }
    }

    fn compile_cs(
        hlsl: &str,
        slots: &[RootSlot],
        point_sampler: bool,
    ) -> (ID3D12RootSignature, ID3D12PipelineState) {
        let host = crate::host::host().unwrap();
        let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
        // SAFETY: valid HLSL slice and entry/target strings.
        let compiled = unsafe {
            D3DCompile(
                hlsl.as_ptr().cast(),
                hlsl.len(),
                s!("alias_cast_test"),
                None,
                None,
                s!("main"),
                s!("cs_5_0"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = compiled {
            let msg = errors.map_or_else(String::new, |b| unsafe {
                std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                    b.GetBufferPointer().cast::<u8>(),
                    b.GetBufferSize(),
                ))
                .to_owned()
            });
            panic!("D3DCompile failed ({e}): {msg}");
        }
        let code = code.unwrap();
        let root = serialize_root(&host.device, slots, point_sampler);
        // SAFETY: explicit `root` and live `code` bytecode outlive PSO creation.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            (root, pso)
        }
    }

    /// Packs exact integer mantissas `(r, g, b)` (`0..512`) with `E = 24` (`2^(24-24) = 1.0`),
    /// so `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` decodes to exact `[r as f32, g as f32, b as f32]`.
    fn pack_rgb9e5_unit(r: u32, g: u32, b: u32) -> u32 {
        (24u32 << 27) | (r & 0x1ff) | ((g & 0x1ff) << 9) | ((b & 0x1ff) << 18)
    }

    fn gpu_slot(heap: &HostHeap, slot: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: live shader-visible descriptor heap.
        unsafe {
            let host = crate::host::host().unwrap();
            let step = host
                .device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let start = heap.heap.GetGPUDescriptorHandleForHeapStart();
            D3D12_GPU_DESCRIPTOR_HANDLE { ptr: start.ptr + u64::from(slot) * u64::from(step) }
        }
    }

    /// Set LEONIDA_TEST_AGILITY_621_DIR to the SDK's x64 DLL directory and run this test alone.
    /// A second process with LEONIDA_NATIVE_DEPTH_UAV=0 exercises the same commands through twins.
    #[test]
    #[ignore = "requires an isolated process, Agility 1.621 and a depth UAV-capable GPU"]
    fn depth_uav_round_trip() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let _factory = crate::test_agility_621();
        let host = crate::host::host().expect("D3D12 device");
        let setting = std::env::var_os("LEONIDA_NATIVE_DEPTH_UAV");
        let writer = compile_cs(
            "RWTexture2D<float> depth : register(u0);
             [numthreads(1,1,1)] void main() { depth[uint2(0,0)] += 0.5; }",
            &[RootSlot::UavTable], false,
        );
        let integer_writer = compile_cs(
            "RWTexture2D<uint> depth : register(u0);
             [numthreads(1,1,1)] void main() {
                 depth[uint2(0,0)] = asuint(asfloat(depth[uint2(0,0)]) + 0.5);
             }",
            &[RootSlot::UavTable], false,
        );
        let reader = compile_cs(
            "Texture2D<float> depth : register(t0); RWByteAddressBuffer result : register(u0);
             [numthreads(1,1,1)] void main() {
                 result.Store2(0, asuint(float2(depth.Load(int3(0,0,0)), depth.Load(int3(1,0,0)))));
             }",
            &[RootSlot::SrvTable, RootSlot::Uav(0)], false,
        );
        let (output, mapped) = host.shared_buffer(4096).expect("mapped result");
        let heap = HostHeap::new(false, 4).unwrap();
        let slot = heap.dynamic(2).unwrap();
        // Keeping an aligned guest VA alive mirrors the allocation contract of the normal entry point.
        #[repr(align(65536))]
        struct Pages([u8; 65536]);
        let mut pages = Box::new(Pages([0; 65536]));
        for (guest, depth, plane, integer_alias) in [
            (55, DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_R16_UNORM, false),
            (40, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_FLOAT, false),
            (53, DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_R16_UNORM, false),
            (39, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_FLOAT, false),
            (39, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_FLOAT, true),
        ] {
            let native = match guest {
                53 | 39 => setting.as_deref().is_some_and(|v| v == "1"),
                _ => setting.as_deref().is_none_or(|v| v != "0"),
            };
            let resource = make_source_at(pages.0.as_mut_ptr() as u64, &tex_words(3, 4, 4, 1, 1, guest, 6));
            let texture = crate::resource::host_resource(resource).expect("guest depth resource");
            assert_eq!(crate::resource::native_depth_uav_format(texture), native.then_some(plane));
            let mut uav = View::Unordered(resource as usize, 0, Some([plane.0 as u32, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
            let srv = View::Shader(resource as usize, Some([plane.0 as u32, 4, 5768, 0, 0, 1, 0, 0, 0, 0]));
            heap.make_at(slot, &uav);
            heap.make_at(slot + 1, &srv);
            assert_eq!(crate::resource::twin(resource).is_some(), !native);
            let dsv = host.dsv(texture, Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: depth, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default()
            }));
            let list = host.new_list().unwrap();
            list.twin_use(resource, false, true);
            crate::list::ensure_state(&list, resource, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
            // SAFETY: descriptors, pipelines and resources stay live through synchronous execution.
            unsafe {
                mapped.cast::<[f32; 2]>().write([f32::NAN; 2]);
                list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.25, 0, None);
                if integer_alias {
                    // Only the guest's later integer view needs a twin. The clear must reach it.
                    uav = View::Unordered(resource as usize, 0, Some([DXGI_FORMAT_R32_UINT.0 as u32, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
                    heap.make_at(slot, &uav);
                    assert!(crate::resource::twin(resource).is_some());
                }
                let writer = if integer_alias { &integer_writer } else { &writer };
                list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                crate::draw::readable(&list, ResourceType::Uav, &uav);
                list.list.SetComputeRootSignature(&writer.0);
                list.list.SetPipelineState(&writer.1);
                list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slot));
                list.list.Dispatch(1, 1, 1);
                // The normal dispatch path publishes writes to colour twins before preparing the next SRV.
                list.twins_written();
                crate::draw::readable(&list, ResourceType::Srv, &srv);
                list.list.SetComputeRootSignature(&reader.0);
                list.list.SetPipelineState(&reader.1);
                list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slot + 1));
                list.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);
            // SAFETY: the queue has finished both GPU writes into this mapped buffer.
            let [changed, untouched] = unsafe { mapped.cast::<[f32; 2]>().read_volatile() };
            let epsilon = 2.0 / 65535.0;
            assert!((changed - 0.75).abs() < epsilon && (untouched - 0.25).abs() < epsilon,
                    "{depth:?} native={native} integer_alias={integer_alias}: read {changed}, {untouched}");
            crate::object::release(resource);
        }
        heap.release(slot, 2);
        if setting.as_deref().is_some_and(|v| v == "1") {
            crate::descriptor::host::check_mixed_depth_uav_table(host);
            check_depth_array_slices(host);
        }
    }

    /// Read/write disjoint slices in a dispatch, then check their values on another list.
    /// For the typeless case, first submit the clears and only then create the colour companion.
    fn check_depth_array_slices(host: &crate::host::Host) {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let copy = compile_cs(
            "Texture2DArray<float> src : register(t0); RWTexture2DArray<float> dst : register(u0);
             [numthreads(1,1,1)] void main() { dst[uint3(0,0,0)] = src.Load(int4(0,0,0,0)) + 0.5; }",
            &[RootSlot::SrvTable, RootSlot::UavTable], false,
        );
        let update = compile_cs(
            "RWTexture2DArray<float> dst : register(u0);
             [numthreads(1,1,1)] void main() { dst[uint3(0,0,0)] += 0.5; }",
            &[RootSlot::UavTable], false,
        );
        let read = compile_cs(
            "Texture2DArray<float> src : register(t0); RWByteAddressBuffer result : register(u0);
             [numthreads(1,1,1)] void main() {
                result.Store3(0, asuint(float3(src.Load(int4(0,0,0,0)), src.Load(int4(0,0,1,0)),
                                               src.Load(int4(1,0,1,0)))));
             }",
            &[RootSlot::SrvTable, RootSlot::Uav(0)], false,
        );
        let (output, mapped) = host.shared_buffer(4096).unwrap();
        let heap = HostHeap::new(false, 8).unwrap();
        let slot = heap.dynamic(3).unwrap();
        for (guest, depth, plane, deferred) in [
            (55, DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_R16_UNORM, false),
            (40, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_FLOAT, false),
            (53, DXGI_FORMAT_D16_UNORM, DXGI_FORMAT_R16_UNORM, true),
        ] {
            let resource = make_source_at(alloc_title_pages(256 << 10), &tex_words(3, 4, 4, 2, 1, guest, 6));
            let texture = crate::resource::host_resource(resource).expect("array depth texture");
            assert_eq!(crate::resource::native_depth_uav_format(texture), (!deferred).then_some(plane));
            let srv = |count| View::Shader(resource as usize, Some([plane.0 as u32, 5, 5768, 0, 0, 1, 0, count, 0, 0]));
            let source = srv(1);
            let both = srv(2);
            let dest = View::Unordered(resource as usize, 0, Some([plane.0 as u32, 5, 0, 1, 1, 0, 0, 0, 0, 0]));
            heap.make_at(slot, &source);
            heap.make_at(slot + 2, &both);
            assert!(crate::resource::twin(resource).is_none());
            let list = host.new_list().unwrap();
            for (slice, value) in [(0, 0.25), (1, 0.125)] {
                let desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: depth, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                    Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        FirstArraySlice: slice, ArraySize: 1, ..Default::default()
                    } }, ..Default::default()
                };
                let dsv = host.dsv(texture, Some(&desc));
                list.twin_use(resource, false, true);
                crate::list::ensure_depth_state(&list, resource, Some(&desc), D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32);
                // SAFETY: descriptor names a live slice in DEPTH_WRITE.
                unsafe { list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, value, 0, None) };
            }
            let list = if deferred {
                list.close();
                host.execute(&[&list]);
                assert!(crate::resource::twin(resource).is_none());
                host.new_list().unwrap()
            } else {
                crate::draw::readable(&list, ResourceType::Srv, &source);
                list
            };
            heap.make_at(slot + 1, &dest);
            assert_eq!(crate::resource::twin(resource).is_some(), deferred);
            crate::draw::readable(&list, ResourceType::Uav, &dest);
            // SAFETY: all resources and descriptors live until the queue finishes.
            unsafe {
                list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                if deferred {
                    list.list.SetComputeRootSignature(&update.0);
                    list.list.SetPipelineState(&update.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slot + 1));
                } else {
                    list.list.SetComputeRootSignature(&copy.0);
                    list.list.SetPipelineState(&copy.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slot));
                    list.list.SetComputeRootDescriptorTable(1, gpu_slot(&heap, slot + 1));
                }
                list.list.Dispatch(1, 1, 1);
            }
            list.twins_written();
            list.close();
            host.execute(&[&list]);
            let verify = host.new_list().unwrap();
            crate::draw::readable(&verify, ResourceType::Srv, &both);
            // SAFETY: the mapped output remains live through synchronous execution.
            unsafe {
                mapped.cast::<[f32; 3]>().write([f32::NAN; 3]);
                verify.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                verify.list.SetComputeRootSignature(&read.0);
                verify.list.SetPipelineState(&read.1);
                verify.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slot + 2));
                verify.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
                verify.list.Dispatch(1, 1, 1);
            }
            verify.close();
            host.execute(&[&verify]);
            // SAFETY: execute waits for the GPU writes into the mapped output.
            let actual = unsafe { mapped.cast::<[f32; 3]>().read_volatile() };
            let written = if deferred { 0.625 } else { 0.75 };
            for (found, wanted) in actual.into_iter().zip([0.25, written, 0.125]) {
                assert!((found - wanted).abs() < 2.0 / 65535.0, "{depth:?} guest={guest} read {actual:?}");
            }
            crate::object::release(resource);
        }
        heap.release(slot, 3);
    }

    /// Placed `R9G9B9E5_SHAREDEXP` views over shader-written `R32_UINT` and `R32_SINT` textures
    /// (2D, 4-mip 2D probe atlas, 6-layer cube sky cache, 3D volume, and `DXGI_FORMAT_UNKNOWN`
    /// default SRVs) read the live GPU-written texels in place with zero `alias` copies and zero
    /// host-texture allocations on the placed resource, matching the copy path bit-for-bit.
    #[test]
    fn castable_r9g9b9e5_views_sample_written_r32_uint_and_sint_without_copying() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::relaxed_format_casting(&host.device) {
            eprintln!("host lacks RelaxedFormatCastingSupported; skipping castable GPU test");
            return;
        }
        let heap = HostHeap::new(false, 64).unwrap();
        let (out_buf, out_ptr) = host.shared_buffer(4096).unwrap();
        // SAFETY: live buffer.
        let out_gpu = unsafe { out_buf.GetGPUVirtualAddress() };

        // 1. 2D R32_UINT & R32_SINT + DXGI_FORMAT_UNKNOWN (0) view format: compare cast=true vs cast=false.
        let write_2d_u = compile_cs(
            "RWTexture2D<uint> u : register(u0);\n\
             cbuffer C : register(b0) { uint packed_val; };\n\
             [numthreads(4, 4, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { u[id.xy] = packed_val; }",
            &[RootSlot::UavTable, RootSlot::Const(0, 1)],
            false,
        );
        let write_2d_s = compile_cs(
            "RWTexture2D<int> u : register(u0);\n\
             cbuffer C : register(b0) { uint packed_val; };\n\
             [numthreads(4, 4, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { u[id.xy] = asint(packed_val); }",
            &[RootSlot::UavTable, RootSlot::Const(0, 1)],
            false,
        );
        let read_2d = compile_cs(
            "Texture2D<float3> t : register(t0);\n\
             RWByteAddressBuffer o : register(u0);\n\
             cbuffer C : register(b0) { uint mip_level; };\n\
             [numthreads(1, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) {\n\
                 float3 v = t.Load(int3(1, 1, mip_level));\n\
                 o.Store3(mip_level * 12, asuint(v));\n\
             }",
            &[RootSlot::SrvTable, RootSlot::Uav(0), RootSlot::Const(0, 1)],
            false,
        );

        for (src_fmt, srv_fmt, writer) in [
            (42u32, 67u32, &write_2d_u),
            (43u32, 67u32, &write_2d_s),
            (42u32, 0u32, &write_2d_u),
        ] {
            let mut results = [[0.0f32; 3]; 2];
            for (mode_idx, cast_on) in [(0usize, false), (1usize, true)] {
                let _guard = CastFlagGuard::set(Some(cast_on), Some(true));
                let addr = alloc_title_pages(256 << 10);
                let source = make_source_at(addr, &tex_words(3, 16, 16, 1, 1, src_fmt, 4));
                let placed_res_words = tex_words(3, 16, 16, 1, 1, 67, 0);
                let mut placed_desc = [0u32; 16];
                placed_desc[..10].copy_from_slice(&[srv_fmt, 4, 5768, 0, 0, 1, 0, 0, 0, 0]);
                placed_desc[10] = addr as u32;
                placed_desc[11] = (addr >> 32) as u32;
                let uav_view = View::Unordered(source as usize, 0, Some([src_fmt, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
                let srv_view = View::Placed(false, placed_res_words, placed_desc);
                let placed_obj = match crate::descriptor::host::placed_texture(&srv_view).unwrap() {
                    View::Shader(r, _) => r as This,
                    _ => unreachable!(),
                };

                let base_slot = heap.dynamic(2).unwrap();
                heap.make_at(base_slot, &uav_view);
                heap.make_at(base_slot + 1, &srv_view);

                let copies_before = TEST_ALIAS_COPIES.get();
                let packed = pack_rgb9e5_unit(37 + src_fmt, 19, 105);
                let list = host.new_list().unwrap();
                crate::draw::readable(&list, ResourceType::Uav, &uav_view);
                // SAFETY: open command list and live descriptors/pipelines.
                unsafe {
                    list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                    list.list.SetComputeRootSignature(&writer.0);
                    list.list.SetPipelineState(&writer.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, base_slot));
                    list.list.SetComputeRoot32BitConstants(1, 1, (&raw const packed).cast(), 0);
                    list.list.Dispatch(4, 4, 1);
                }
                assert!(crate::draw::readable(&list, ResourceType::Srv, &srv_view));
                let mip0 = 0u32;
                unsafe {
                    list.list.SetComputeRootSignature(&read_2d.0);
                    list.list.SetPipelineState(&read_2d.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, base_slot + 1));
                    list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
                    list.list.SetComputeRoot32BitConstants(2, 1, (&raw const mip0).cast(), 0);
                    list.list.Dispatch(1, 1, 1);
                }
                list.close();
                host.execute(&[&list]);
                let copies_delta = TEST_ALIAS_COPIES.get() - copies_before;
                if cast_on {
                    assert_eq!(copies_delta, 0, "castable R9G9B9E5 view must record 0 alias copies");
                    assert!(
                        crate::resource::made_copy(placed_obj).is_none(),
                        "placed resource must not allocate its own HostTexture when cast-aliased"
                    );
                } else {
                    assert_eq!(copies_delta, 1, "fallback copy path must record 1 alias copy");
                }
                // SAFETY: completed GPU write into mapped shared buffer.
                results[mode_idx] = unsafe { out_ptr.cast::<[f32; 3]>().read_volatile() };
                heap.release(base_slot, 2);
                crate::object::release(source);
            }
            let want = [(37 + src_fmt) as f32, 19.0, 105.0];
            assert_eq!(results[1], want, "cast path exact RGB9E5 decode for fmt={src_fmt} srv={srv_fmt}");
            assert_eq!(results[1], results[0], "cast path must match copy path bit-for-bit");
        }

        // 2. 4-level mip-chain probe atlas (64x64, 4 mips): distinct RGB9E5 light per mip.
        {
            let _guard = CastFlagGuard::set(Some(true), Some(true));
            let addr = alloc_title_pages(512 << 10);
            let source = make_source_at(addr, &tex_words(3, 64, 64, 1, 4, 42, 4));
            let placed_res_words = tex_words(3, 64, 64, 1, 4, 67, 0);
            let mut placed_desc = [0u32; 16];
            placed_desc[..10].copy_from_slice(&[67, 4, 5768, 0, 0, 4, 0, 0, 0, 0]);
            placed_desc[10] = addr as u32;
            placed_desc[11] = (addr >> 32) as u32;
            let srv_view = View::Placed(false, placed_res_words, placed_desc);
            let base_slot = heap.dynamic(5).unwrap();
            for mip in 0..4u32 {
                let uav = View::Unordered(source as usize, 0, Some([42, 4, mip, 0, 0, 0, 0, 0, 0, 0]));
                heap.make_at(base_slot + mip, &uav);
            }
            heap.make_at(base_slot + 4, &srv_view);

            let copies_before = TEST_ALIAS_COPIES.get();
            let list = host.new_list().unwrap();
            let uav0 = View::Unordered(source as usize, 0, Some([42, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
            crate::draw::readable(&list, ResourceType::Uav, &uav0);
            unsafe {
                list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                list.list.SetComputeRootSignature(&write_2d_u.0);
                list.list.SetPipelineState(&write_2d_u.1);
                for mip in 0..4u32 {
                    let packed = pack_rgb9e5_unit(10 + mip * 20, 3 + mip * 7, 100 + mip);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, base_slot + mip));
                    list.list.SetComputeRoot32BitConstants(1, 1, (&raw const packed).cast(), 0);
                    list.list.Dispatch(16 >> mip, 16 >> mip, 1);
                }
                assert!(crate::draw::readable(&list, ResourceType::Srv, &srv_view));
                list.list.SetComputeRootSignature(&read_2d.0);
                list.list.SetPipelineState(&read_2d.1);
                list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, base_slot + 4));
                list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
                for mip in 0..4u32 {
                    list.list.SetComputeRoot32BitConstants(2, 1, (&raw const mip).cast(), 0);
                    list.list.Dispatch(1, 1, 1);
                }
            }
            list.close();
            host.execute(&[&list]);
            assert_eq!(TEST_ALIAS_COPIES.get() - copies_before, 0);
            for mip in 0..4u32 {
                let got = unsafe { out_ptr.add(mip as usize * 12).cast::<[f32; 3]>().read_volatile() };
                assert_eq!(got, [(10 + mip * 20) as f32, (3 + mip * 7) as f32, (100 + mip) as f32], "mip {mip}");
            }
            heap.release(base_slot, 5);
            crate::object::release(source);
        }

        // 3. 6-layer Cube (`TEXTURECUBE` = 6) & 3D Volume (`TEXTURE3D` = 8).
        {
            let _guard = CastFlagGuard::set(Some(true), Some(true));
            let write_arr = compile_cs(
                "RWTexture2DArray<uint> u : register(u0);\n\
                 [numthreads(4, 4, 1)]\n\
                 void main(uint3 id : SV_DispatchThreadID) {\n\
                     uint face = id.z;\n\
                     u[id] = (24u << 27) | (face * 10u + 1u) | ((face * 5u + 2u) << 9) | ((face + 3u) << 18);\n\
                 }",
                &[RootSlot::UavTable],
                false,
            );
            let read_cube = compile_cs(
                "TextureCube<float3> t : register(t0);\n\
                 SamplerState s : register(s0);\n\
                 RWByteAddressBuffer o : register(u0);\n\
                 [numthreads(1, 1, 1)]\n\
                 void main(uint3 id : SV_DispatchThreadID) {\n\
                     float3 dirs[6] = { float3(1,0,0), float3(-1,0,0), float3(0,1,0), float3(0,-1,0), float3(0,0,1), float3(0,0,-1) };\n\
                     [unroll] for (uint f = 0; f < 6; ++f) { o.Store3(f * 12, asuint(t.SampleLevel(s, dirs[f], 0))); }\n\
                 }",
                &[RootSlot::SrvTable, RootSlot::Uav(0)],
                true,
            );
            let addr = alloc_title_pages(512 << 10);
            let source = make_source_at(addr, &tex_words(3, 16, 16, 6, 1, 42, 4));
            let placed_res_words = tex_words(3, 16, 16, 6, 1, 67, 0);
            let mut placed_desc = [0u32; 16];
            // TEXTURECUBE = 9: MostDetailedMip=0, MipLevels=1
            placed_desc[..10].copy_from_slice(&[67, D3D12_SRV_DIMENSION_TEXTURECUBE.0 as u32, 5768, 0, 0, 1, 0, 0, 0, 0]);
            placed_desc[10] = addr as u32;
            placed_desc[11] = (addr >> 32) as u32;
            let uav = View::Unordered(source as usize, 0, Some([42, 5, 0, 0, 6, 0, 0, 0, 0, 0]));
            let srv = View::Placed(false, placed_res_words, placed_desc);
            let base_slot = heap.dynamic(2).unwrap();
            heap.make_at(base_slot, &uav);
            heap.make_at(base_slot + 1, &srv);
            let copies_before = TEST_ALIAS_COPIES.get();
            let list = host.new_list().unwrap();
            crate::draw::readable(&list, ResourceType::Uav, &uav);
            unsafe {
                list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                list.list.SetComputeRootSignature(&write_arr.0);
                list.list.SetPipelineState(&write_arr.1);
                list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, base_slot));
                list.list.Dispatch(4, 4, 6);
                assert!(crate::draw::readable(&list, ResourceType::Srv, &srv));
                list.list.SetComputeRootSignature(&read_cube.0);
                list.list.SetPipelineState(&read_cube.1);
                list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, base_slot + 1));
                list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);
            assert_eq!(TEST_ALIAS_COPIES.get() - copies_before, 0);
            for face in 0..6u32 {
                let got = unsafe { out_ptr.add(face as usize * 12).cast::<[f32; 3]>().read_volatile() };
                assert_eq!(got, [(face * 10 + 1) as f32, (face * 5 + 2) as f32, (face + 3) as f32], "cube face {face}");
            }
            heap.release(base_slot, 2);
            crate::object::release(source);

            // 3D Volume (`Dimension = 4`, `SRV_DIMENSION_TEXTURE3D = 8`, `UAV_DIMENSION_TEXTURE3D = 8`)
            let write_3d = compile_cs(
                "RWTexture3D<uint> u : register(u0);\n\
                 [numthreads(4, 4, 4)]\n\
                 void main(uint3 id : SV_DispatchThreadID) {\n\
                     u[id] = (24u << 27) | (id.x + 10u) | ((id.y + 20u) << 9) | ((id.z + 30u) << 18);\n\
                 }",
                &[RootSlot::UavTable],
                false,
            );
            let read_3d = compile_cs(
                "Texture3D<float3> t : register(t0);\n\
                 RWByteAddressBuffer o : register(u0);\n\
                 [numthreads(1, 1, 1)]\n\
                 void main(uint3 id : SV_DispatchThreadID) {\n\
                     o.Store3(0, asuint(t.Load(int4(3, 5, 7, 0))));\n\
                 }",
                &[RootSlot::SrvTable, RootSlot::Uav(0)],
                false,
            );
            let addr3d = alloc_title_pages(512 << 10);
            let source3d = make_source_at(addr3d, &tex_words(4, 8, 8, 8, 1, 42, 4));
            let placed_3d_words = tex_words(4, 8, 8, 8, 1, 67, 0);
            let mut placed_3d_desc = [0u32; 16];
            placed_3d_desc[..10].copy_from_slice(&[67, 8, 5768, 0, 0, 1, 0, 0, 0, 0]);
            placed_3d_desc[10] = addr3d as u32;
            placed_3d_desc[11] = (addr3d >> 32) as u32;
            let uav3d = View::Unordered(source3d as usize, 0, Some([42, 8, 0, 0, 8, 0, 0, 0, 0, 0]));
            let srv3d = View::Placed(false, placed_3d_words, placed_3d_desc);
            let base3d = heap.dynamic(2).unwrap();
            heap.make_at(base3d, &uav3d);
            heap.make_at(base3d + 1, &srv3d);
            let copies_before = TEST_ALIAS_COPIES.get();
            let list = host.new_list().unwrap();
            crate::draw::readable(&list, ResourceType::Uav, &uav3d);
            unsafe {
                list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                list.list.SetComputeRootSignature(&write_3d.0);
                list.list.SetPipelineState(&write_3d.1);
                list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, base3d));
                list.list.Dispatch(2, 2, 2);
                assert!(crate::draw::readable(&list, ResourceType::Srv, &srv3d));
                list.list.SetComputeRootSignature(&read_3d.0);
                list.list.SetPipelineState(&read_3d.1);
                list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, base3d + 1));
                list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);
            assert_eq!(TEST_ALIAS_COPIES.get() - copies_before, 0);
            let got3d = unsafe { out_ptr.cast::<[f32; 3]>().read_volatile() };
            assert_eq!(got3d, [13.0, 25.0, 37.0]);
            heap.release(base3d, 2);
            crate::object::release(source3d);
        }
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Toggling `LEONIDA_ALIAS_CAST` (`true -> false -> true`, as `LEONIDA_AB` does) and replacing
    /// the `R32_UINT` source texture at the same title virtual address without rewriting the title
    /// descriptor slot both refresh `HostHeap::mirror` and `HostHeap::make_listed` descriptors.
    #[test]
    fn cast_alias_switches_live_and_tracks_replaced_source_at_same_address() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::relaxed_format_casting(&host.device) {
            return;
        }
        let heap = HostHeap::new(false, 8).unwrap();
        let (out_buf, out_ptr) = host.shared_buffer(256).unwrap();
        let out_gpu = unsafe { out_buf.GetGPUVirtualAddress() };
        let write_cs = compile_cs(
            "RWTexture2D<uint> u : register(u0);\n\
             cbuffer C : register(b0) { uint packed_val; };\n\
             [numthreads(4, 4, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { u[id.xy] = packed_val; }",
            &[RootSlot::UavTable, RootSlot::Const(0, 1)],
            false,
        );
        let read_cs = compile_cs(
            "Texture2D<float3> t : register(t0);\n\
             RWByteAddressBuffer o : register(u0);\n\
             [numthreads(1, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { o.Store3(0, asuint(t.Load(int3(0, 0, 0)))); }",
            &[RootSlot::SrvTable, RootSlot::Uav(0)],
            false,
        );

        let addr = alloc_title_pages(256 << 10);
        let mut source = make_source_at(addr, &tex_words(3, 8, 8, 1, 1, 42, 4));
        let placed_res_words = tex_words(3, 8, 8, 1, 1, 67, 0);
        let mut placed_desc = [0u32; 16];
        placed_desc[..10].copy_from_slice(&[67, 4, 5768, 0, 0, 1, 0, 0, 0, 0]);
        placed_desc[10] = addr as u32;
        placed_desc[11] = (addr >> 32) as u32;
        let srv_view = View::Placed(false, placed_res_words, placed_desc);

        let mut slot_words = [0u32; 8];
        crate::descriptor::create_placed_srv(
            std::ptr::null(),
            &placed_res_words,
            &placed_desc,
            slot_words.as_mut_ptr() as u64,
        );
        let handle = slot_words.as_ptr() as u64;
        let rec = [slot_words[0], slot_words[1], slot_words[2]];
        let dyn_slots = heap.dynamic(2).unwrap();

        let check_phase = |cast_on: bool, src: This, r_val: u32, expect_copies: u64| {
            let _guard = CastFlagGuard::set(Some(cast_on), Some(true));
            let uav_view = View::Unordered(src as usize, 0, Some([42, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
            heap.make_at(dyn_slots, &uav_view);
            assert!(heap.mirror(0, handle, true).is_some());
            assert!(heap.make_listed(0x7777, rec, dyn_slots + 1).is_some());

            for srv_slot in [0u32, dyn_slots + 1] {
                let before = TEST_ALIAS_COPIES.get();
                let packed = pack_rgb9e5_unit(r_val + srv_slot, 12, 34);
                let list = host.new_list().unwrap();
                crate::draw::readable(&list, ResourceType::Uav, &uav_view);
                unsafe {
                    list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                    list.list.SetComputeRootSignature(&write_cs.0);
                    list.list.SetPipelineState(&write_cs.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, dyn_slots));
                    list.list.SetComputeRoot32BitConstants(1, 1, (&raw const packed).cast(), 0);
                    list.list.Dispatch(2, 2, 1);
                    assert!(crate::draw::readable(&list, ResourceType::Srv, &srv_view));
                    list.list.SetComputeRootSignature(&read_cs.0);
                    list.list.SetPipelineState(&read_cs.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, srv_slot));
                    list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
                    list.list.Dispatch(1, 1, 1);
                }
                list.close();
                host.execute(&[&list]);
                assert_eq!(TEST_ALIAS_COPIES.get() - before, expect_copies);
                let got = unsafe { out_ptr.cast::<[f32; 3]>().read_volatile() };
                assert_eq!(got, [(r_val + srv_slot) as f32, 12.0, 34.0]);
            }
        };

        check_phase(true, source, 40, 0);
        check_phase(false, source, 60, 1);
        check_phase(true, source, 80, 0);

        // Replace `source` at the exact same virtual address without touching `slot_words`.
        crate::object::release(source);
        source = make_source_at(addr, &tex_words(3, 8, 8, 1, 1, 42, 4));
        check_phase(true, source, 110, 0);

        // Multiple view heaps each track their own `last_cast_on` across `texture_views_remade`.
        let heap2 = HostHeap::new(false, 16).unwrap();
        {
            let _guard = CastFlagGuard::set(Some(true), Some(true));
            assert!(heap2.mirror(0, handle, true).is_some());
            let _ = heap.texture_views_remade();
            let _ = heap2.texture_views_remade();
        }
        {
            let _guard = CastFlagGuard::set(Some(false), Some(true));
            assert_eq!(heap.texture_views_remade(), 1);
            assert_eq!(heap2.texture_views_remade(), 1);
        }

        heap.release(dyn_slots, 2);
        crate::object::release(source);
    }

    /// When a single dispatch writes `source` (mip 1 UAV) and reads its placed `R9G9B9E5` view
    /// (mip 0 SRV) simultaneously, `WRITTEN_CAST_SOURCES` forces the safe copy fallback so
    /// `source` stays in `UNORDERED_ACCESS` and `placed` in `SHADER_RESOURCE`; the next read-only
    /// pass resumes zero-copy casting and reads the mip 1 result directly from `source`.
    #[test]
    fn same_dispatch_source_uav_and_aliased_srv_falls_back_to_copy_without_state_conflict() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::relaxed_format_casting(&host.device) {
            return;
        }
        let _guard = CastFlagGuard::set(Some(true), Some(true));
        let heap = HostHeap::new(false, 16).unwrap();
        let (out_buf, out_ptr) = host.shared_buffer(256).unwrap();
        let out_gpu = unsafe { out_buf.GetGPUVirtualAddress() };

        let seed_cs = compile_cs(
            "RWTexture2D<uint> u : register(u0);\n\
             cbuffer C : register(b0) { uint packed_val; };\n\
             [numthreads(4, 4, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { u[id.xy] = packed_val; }",
            &[RootSlot::UavTable, RootSlot::Const(0, 1)],
            false,
        );
        let downsample_cs = compile_cs(
            "Texture2D<float3> src : register(t0);\n\
             RWTexture2D<uint> dst : register(u0);\n\
             [numthreads(2, 2, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) {\n\
                 float3 c = src.Load(int3(id.xy * 2, 0)) * 2.0;\n\
                 uint r = (uint)round(c.r);\n\
                 uint g = (uint)round(c.g);\n\
                 uint b = (uint)round(c.b);\n\
                 dst[id.xy] = (24u << 27) | r | (g << 9) | (b << 18);\n\
             }",
            &[RootSlot::SrvUavTable],
            false,
        );
        let read_mip1_cs = compile_cs(
            "Texture2D<float3> t : register(t0);\n\
             RWByteAddressBuffer o : register(u0);\n\
             [numthreads(1, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { o.Store3(0, asuint(t.Load(int3(0, 0, 1)))); }",
            &[RootSlot::SrvTable, RootSlot::Uav(0)],
            false,
        );

        let addr = alloc_title_pages(256 << 10);
        let source = make_source_at(addr, &tex_words(3, 16, 16, 1, 2, 42, 4));
        let placed_res_words = tex_words(3, 16, 16, 1, 2, 67, 0);
        let mut mip0_desc = [0u32; 16];
        mip0_desc[..10].copy_from_slice(&[67, 4, 5768, 0, 0, 1, 0, 0, 0, 0]);
        mip0_desc[10] = addr as u32;
        mip0_desc[11] = (addr >> 32) as u32;
        let mut all_desc = mip0_desc;
        all_desc[5] = 2;

        let uav_mip0 = View::Unordered(source as usize, 0, Some([42, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
        let uav_mip1 = View::Unordered(source as usize, 0, Some([42, 4, 1, 0, 0, 0, 0, 0, 0, 0]));
        let srv_mip0 = View::Placed(false, placed_res_words, mip0_desc);
        let srv_all = View::Placed(false, placed_res_words, all_desc);
        let placed_obj = match crate::descriptor::host::placed_texture(&srv_mip0).unwrap() {
            View::Shader(r, _) => r as This,
            _ => unreachable!(),
        };

        let slots = heap.dynamic(4).unwrap();
        heap.make_at(slots, &uav_mip0);

        let list = host.new_list().unwrap();
        let packed = pack_rgb9e5_unit(15, 25, 35);
        crate::draw::readable(&list, ResourceType::Uav, &uav_mip0);
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            list.list.SetComputeRootSignature(&seed_cs.0);
            list.list.SetPipelineState(&seed_cs.1);
            list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots));
            list.list.SetComputeRoot32BitConstants(1, 1, (&raw const packed).cast(), 0);
            list.list.Dispatch(4, 4, 1);
        }

        // Simultaneous read (mip 0 SRV) + write (mip 1 UAV) on `source` in one dispatch.
        let before_conflict = TEST_ALIAS_COPIES.get();
        crate::draw::with_test_written_cast_source(source, || {
            assert!(crate::resource::cast_alias_of(placed_obj).is_none());
            heap.make_at(slots + 1, &srv_mip0);
            heap.make_at(slots + 2, &uav_mip1);
            crate::draw::readable(&list, ResourceType::Uav, &uav_mip1);
            crate::draw::readable(&list, ResourceType::Srv, &srv_mip0);
        });
        assert_eq!(TEST_ALIAS_COPIES.get() - before_conflict, 1);
        unsafe {
            list.list.SetComputeRootSignature(&downsample_cs.0);
            list.list.SetPipelineState(&downsample_cs.1);
            list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots + 1));
            list.list.Dispatch(4, 4, 1);
        }

        // Subsequent read-only pass resumes zero-copy casting and sees mip 1 = 2x mip 0.
        assert!(crate::resource::cast_alias_of(placed_obj).is_some());
        heap.make_at(slots + 3, &srv_all);
        let before_readonly = TEST_ALIAS_COPIES.get();
        crate::draw::readable(&list, ResourceType::Srv, &srv_all);
        assert_eq!(TEST_ALIAS_COPIES.get() - before_readonly, 0);
        unsafe {
            list.list.SetComputeRootSignature(&read_mip1_cs.0);
            list.list.SetPipelineState(&read_mip1_cs.1);
            list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots + 3));
            list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
            list.list.Dispatch(1, 1, 1);
        }
        list.close();
        host.execute(&[&list]);
        let got = unsafe { out_ptr.cast::<[f32; 3]>().read_volatile() };
        assert_eq!(got, [30.0, 50.0, 70.0]);
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        heap.release(slots, 4);
        crate::object::release(source);
    }

    /// `State::tables` (`fresh_tables` CBV-snapshotted tables) hashes the active `cast_serial`
    /// so mid-list console VA replacement (`source_1 -> source_2` at the same address without
    /// rewriting descriptor memory) and mid-list `LEONIDA_AB` / `TEST_ALIAS_CAST` flips
    /// (`true -> false -> true`) allocate/select the matching dynamic table and transition the
    /// active resource cleanly, and `HostHeap::make_listed` returns `None` (overwriting its
    /// cached slot with a null view) instead of copying a stale descriptor if a stale rebuild
    /// fails.
    #[test]
    fn state_tables_fresh_cache_tracks_mid_list_va_reuse_and_live_cast_flip() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::relaxed_format_casting(&host.device) {
            return;
        }
        let _guard = CastFlagGuard::set(Some(true), Some(true));

        let heap_iid = guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
        let heap_desc_words: [u32; 8] = [0, 16, 1, 0, 0, 0, 0, 0];
        let mut title_heap: This = std::ptr::null();
        assert_eq!(
            crate::descriptor::create_heap(
                std::ptr::null(),
                heap_desc_words.as_ptr().cast(),
                &heap_iid,
                &mut title_heap,
            ),
            0
        );
        let heap_ref = crate::descriptor::heap(title_heap);
        let host_heap = heap_ref.host().unwrap();
        let table_base = heap_ref.start;

        let cbv_mem = alloc_title_pages(65536);
        let cbv_desc = [cbv_mem as u32, (cbv_mem >> 32) as u32, 256u32, 0u32];
        crate::descriptor::create_cbv(std::ptr::null(), &cbv_desc, table_base);

        let addr = alloc_title_pages(256 << 10);
        let source_1 = make_source_at(addr, &tex_words(3, 8, 8, 1, 1, 42, 4));
        let placed_res_words = tex_words(3, 8, 8, 1, 1, 67, 0);
        let mut placed_desc = [0u32; 16];
        placed_desc[..10].copy_from_slice(&[67, 4, 5768, 0, 0, 1, 0, 0, 0, 0]);
        placed_desc[10] = addr as u32;
        placed_desc[11] = (addr >> 32) as u32;
        crate::descriptor::create_placed_srv(
            std::ptr::null(),
            &placed_res_words,
            &placed_desc,
            table_base + 32,
        );

        let plan = crate::draw::TablePlan::new(
            &[
                UsedResource {
                    kind: ResourceType::Cbv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
            ],
            &[],
        );
        let mut state = crate::draw::test_state_for_table(title_heap, table_base);

        let (out_buf, out_ptr) = host.shared_buffer(256).unwrap();
        let out_gpu = unsafe { out_buf.GetGPUVirtualAddress() };
        let write_cs = compile_cs(
            "RWTexture2D<uint> u : register(u0);\n\
             cbuffer C : register(b0) { uint packed_val; };\n\
             [numthreads(4, 4, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { u[id.xy] = packed_val; }",
            &[RootSlot::UavTable, RootSlot::Const(0, 1)],
            false,
        );
        let read_cs = compile_cs(
            "Texture2D<float3> t : register(t0);\n\
             RWByteAddressBuffer o : register(u0);\n\
             cbuffer C : register(b0) { uint byte_off; };\n\
             [numthreads(1, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { o.Store3(byte_off, asuint(t.Load(int3(0, 0, 0)))); }",
            &[RootSlot::SrvTable, RootSlot::Uav(0), RootSlot::Const(0, 1)],
            false,
        );

        let uav_slots = host_heap.dynamic(2).unwrap();
        let uav_1 = View::Unordered(source_1 as usize, 0, Some([42, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
        host_heap.make_at(uav_slots, &uav_1);

        let list = host.new_list().unwrap();
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(host_heap.heap.clone())]);
        }

        let record_write = |uav_view: &View, uav_slot: u32, r: u32, g: u32, b: u32| {
            let packed = pack_rgb9e5_unit(r, g, b);
            crate::draw::readable(&list, ResourceType::Uav, uav_view);
            unsafe {
                list.list.SetComputeRootSignature(&write_cs.0);
                list.list.SetPipelineState(&write_cs.1);
                list.list.SetComputeRootDescriptorTable(0, gpu_slot(host_heap, uav_slot));
                list.list.SetComputeRoot32BitConstants(1, 1, (&raw const packed).cast(), 0);
                list.list.Dispatch(2, 2, 1);
            }
        };
        let record_read = |srv_slot: u32, byte_off: u32| unsafe {
            list.list.SetComputeRootSignature(&read_cs.0);
            list.list.SetPipelineState(&read_cs.1);
            list.list.SetComputeRootDescriptorTable(0, gpu_slot(host_heap, srv_slot));
            list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
            list.list.SetComputeRoot32BitConstants(2, 1, (&raw const byte_off).cast(), 0);
            list.list.Dispatch(1, 1, 1);
        };

        // 1. Cold `fresh_tables` build + immediate `fresh_tables` cache hit on `source_1`.
        record_write(&uav_1, uav_slots, 45, 11, 22);
        let copies_0 = TEST_ALIAS_COPIES.get();
        let off_a = state.tables(&list, &plan, &[], true).to_vec()[0].1;
        let off_a_hit = state.tables(&list, &plan, &[], true).to_vec()[0].1;
        assert_eq!(off_a_hit, off_a, "unchanged source must hit fresh_tables");
        assert_eq!(TEST_ALIAS_COPIES.get() - copies_0, 0);
        record_read(off_a / 32 + 1, 0);

        // 2. Mid-list VA replacement at the exact same address without touching `table_base + 32`.
        crate::object::release(source_1);
        let source_2 = make_source_at(addr, &tex_words(3, 8, 8, 1, 1, 42, 4));
        let uav_2 = View::Unordered(source_2 as usize, 0, Some([42, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
        host_heap.make_at(uav_slots + 1, &uav_2);
        record_write(&uav_2, uav_slots + 1, 75, 22, 88);
        let copies_1 = TEST_ALIAS_COPIES.get();
        let off_b = state.tables(&list, &plan, &[], true).to_vec()[0].1;
        assert_ne!(off_b, off_a, "mid-list VA reuse must not reuse source_1's cached table");
        assert_eq!(TEST_ALIAS_COPIES.get() - copies_1, 0);
        record_read(off_b / 32 + 1, 16);

        // 3. Mid-list live flip `true -> false` in the same HostList.
        record_write(&uav_2, uav_slots + 1, 95, 33, 66);
        let off_c = {
            let _flip_off = CastFlagGuard::set(Some(false), Some(true));
            let copies_2 = TEST_ALIAS_COPIES.get();
            let off = state.tables(&list, &plan, &[], true).to_vec()[0].1;
            assert_ne!(off, off_b, "flipping alias_cast off must allocate a separate copy-mode table");
            assert_eq!(TEST_ALIAS_COPIES.get() - copies_2, 1);
            off
        };
        record_read(off_c / 32 + 1, 32);

        // 4. Mid-list live flip `false -> true` back to `source_2`'s cached zero-copy table.
        record_write(&uav_2, uav_slots + 1, 125, 44, 19);
        let copies_3 = TEST_ALIAS_COPIES.get();
        let off_d = state.tables(&list, &plan, &[], true).to_vec()[0].1;
        assert_eq!(off_d, off_b, "flipping alias_cast back on hits source_2's cast table and re-transitions it");
        assert_eq!(TEST_ALIAS_COPIES.get() - copies_3, 0);
        record_read(off_d / 32 + 1, 48);

        list.close();
        host.execute(&[&list]);
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        let expected = [
            [45.0f32, 11.0, 22.0],
            [75.0, 22.0, 88.0],
            [95.0, 33.0, 66.0],
            [125.0, 44.0, 19.0],
        ];
        for (i, want) in expected.iter().enumerate() {
            let got = unsafe { out_ptr.add(i * 16).cast::<[f32; 3]>().read_volatile() };
            assert_eq!(&got, want, "dispatch step {i}");
        }

        // 5. `make_listed` stale rebuild failure (`kept == None`) returns `None` instead of copying stale `s0`,
        // and retries cleanly in the same recording once `alias_cast` turns back on.
        let mut mismatch_desc = [0u32; 16];
        mismatch_desc[..10].copy_from_slice(&[42, 4, 5768, 0, 0, 1, 0, 0, 0, 0]);
        mismatch_desc[10] = addr as u32;
        mismatch_desc[11] = (addr >> 32) as u32;
        let mut mismatch_slot = [0u32; 8];
        crate::descriptor::create_placed_srv(
            std::ptr::null(),
            &placed_res_words,
            &mismatch_desc,
            mismatch_slot.as_mut_ptr() as u64,
        );
        let mismatch_rec = [mismatch_slot[0], mismatch_slot[1], mismatch_slot[2]];
        let check_slot = host_heap.dynamic(1).unwrap();
        assert!(host_heap.make_listed(0x8888, mismatch_rec, check_slot).is_some());
        {
            let _flip_off = CastFlagGuard::set(Some(false), Some(true));
            assert!(
                host_heap.make_listed(0x8888, mismatch_rec, check_slot).is_none(),
                "failed stale rebuild must return None instead of copying stale source descriptor"
            );
        }
        assert!(
            host_heap.make_listed(0x8888, mismatch_rec, check_slot).is_some(),
            "subsequent call in same recording must retry and succeed once cast is valid again"
        );

        // 6. Sentinel `0xFFFF_FFFF` root constant in `group.indexed` + out-of-bounds `plan.direct`
        // offset with active `WRITTEN_CAST_SOURCES` must be bounds-guarded without OOB reads.
        let oob_plan = crate::draw::TablePlan::new(
            &[
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0x1000_0000,
                    lower_bound: 1,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
            ],
            &[RootIndexedView {
                table_slot: 0,
                constant_slot: 1,
                constant_dword: 0,
                byte_offset: 0,
                shift: 5,
            }],
        );
        let oob_list = host.new_list().unwrap();
        crate::draw::with_test_written_cast_source(source_2, || {
            let _ = state.tables(&oob_list, &oob_plan, &[], true);
        });
        oob_list.close();

        host_heap.release(check_slot, 1);
        host_heap.release(uav_slots, 2);
        drop(state);
        crate::object::release(source_2);
        crate::object::release(title_heap);
    }

    /// Reproduces the `d3d12/docs/findings.md` waterside aliased-view frame workload (`59` views,
    /// `86` reads = `~390 MiB/frame`: 11x `2560x1440`, 8x `1280x720`, 1x `2048x2048`, cubes,
    /// 4-level probe atlases, and 3D volumes, with 32 interleaved `R32_UINT` shader writes) and
    /// compares D3D12 GPU timestamp time, CPU recording time, and extra VRAM across:
    /// 1. `cast=0, direct=0` (buffer-staged copies),
    /// 2. `cast=0, direct=1` (direct texture copies, launcher baseline),
    /// 3. `cast=1` (zero-copy `CreateCommittedResource3` castable `R9G9B9E5` views).
    ///
    /// Run with:
    /// `cargo test --release -p leonida-gpu waterside_alias_cast_vs_copy_gpu_benchmark -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, not a check"]
    fn waterside_alias_cast_vs_copy_gpu_benchmark() {
        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::relaxed_format_casting(&host.device) {
            println!("host lacks RelaxedFormatCastingSupported");
            return;
        }
        let freq = unsafe { host.queue().GetTimestampFrequency() }.unwrap_or(1_000_000_000);
        let mut qheap: Option<ID3D12QueryHeap> = None;
        unsafe {
            host.device.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC {
                    Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                    Count: 2,
                    NodeMask: 0,
                },
                &mut qheap,
            )
        }
        .unwrap();
        let qheap = qheap.unwrap();
        let qbuf = host.read_back_buffer(16).unwrap();

        let write_cs = compile_cs(
            "RWTexture2D<uint> u : register(u0);\n\
             cbuffer C : register(b0) { uint v; };\n\
             [numthreads(8, 8, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { u[id.xy] = v; }",
            &[RootSlot::UavTable, RootSlot::Const(0, 1)],
            false,
        );
        let read_cs = compile_cs(
            "Texture2D<float3> t : register(t0);\n\
             RWByteAddressBuffer o : register(u0);\n\
             [numthreads(1, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { o.Store3(0, asuint(t.Load(int3(0, 0, 0)))); }",
            &[RootSlot::SrvTable, RootSlot::Uav(0)],
            false,
        );
        let write_cube_cs = compile_cs(
            "RWTexture2DArray<uint> u : register(u0);\n\
             cbuffer C : register(b0) { uint v; };\n\
             [numthreads(8, 8, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { u[id] = v; }",
            &[RootSlot::UavTable, RootSlot::Const(0, 1)],
            false,
        );
        let read_cube_cs = compile_cs(
            "TextureCube<float3> t : register(t0);\n\
             SamplerState s : register(s0);\n\
             RWByteAddressBuffer o : register(u0);\n\
             [numthreads(1, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { o.Store3(0, asuint(t.SampleLevel(s, float3(1, 0, 0), 0))); }",
            &[RootSlot::SrvTable, RootSlot::Uav(0)],
            true,
        );

        // 59 views matching findings.md:764-775 (~390 MiB across 86 reads/frame):
        // (dim, width, height, layers, mips, reads_per_frame, writes_per_frame)
        let mut specs: Vec<(u32, u32, u32, u16, u16, u32, u32)> = Vec::with_capacity(59);
        for i in 0..11 {
            // 11x 2560x1440 (14.0625 MiB each): 2 read twice, 9 read once => 13 reads = 182.8 MiB
            let reads = if i < 2 { 2 } else { 1 };
            let writes = if i < 4 { 1 } else { 0 };
            specs.push((3, 2560, 1440, 1, 1, reads, writes));
        }
        // 1x 2048x2048 (16.0 MiB): 4 reads/frame => 64.0 MiB
        specs.push((3, 2048, 2048, 1, 1, 4, 1));
        for i in 0..8 {
            // 8x 1280x720 (3.5156 MiB each): 2 reads each => 16 reads = 56.25 MiB
            specs.push((3, 1280, 720, 1, 1, 2, u32::from(i < 5)));
        }
        for _ in 0..6 {
            // 6x 1024x1024 4-mip probe atlases (5.33 MiB each): 2 reads each => 12 reads = 64.0 MiB
            specs.push((3, 1024, 1024, 1, 4, 2, 1));
        }
        for _ in 0..8 {
            // 8x 256x256x6 sky cubes (1.5 MiB each): 1 read each => 8 reads = 12.0 MiB
            specs.push((3, 256, 256, 6, 1, 1, 1));
        }
        for i in 0..25 {
            // Remaining 25 smaller probe/LUT/volume 2D textures (512x256 = 0.5 MiB): 33 reads = 16.5 MiB
            let reads = if i < 8 { 2 } else { 1 };
            specs.push((3, 512, 256, 1, 1, reads, u32::from(i < 8)));
        }
        assert_eq!(specs.len(), 59);
        let total_reads: u32 = specs.iter().map(|s| s.5).sum();
        assert_eq!(total_reads, 86);

        let (sink_buf, _) = host.shared_buffer(256).unwrap();
        let sink_gpu = unsafe { sink_buf.GetGPUVirtualAddress() };

        // Allocate console-VA backing and the 59 shader-written R32_UINT source textures once,
        // then run CAST=1 first (before any duplicate placed textures or Through buffers exist)
        // followed by CAST=0 DIRECT=1 and CAST=0 DIRECT=0 to measure extra duplicate VRAM cleanly.
        let mut sources = Vec::with_capacity(59);
        {
            let _guard = CastFlagGuard::set(Some(true), Some(true));
            for (idx, &(dim, w, h, layers, mips, reads, writes)) in specs.iter().enumerate() {
                let est_bytes = (w as usize)
                    .saturating_mul(h as usize)
                    .saturating_mul(usize::from(layers))
                    .saturating_mul(8)
                    .max(65536);
                let addr = alloc_title_pages(est_bytes);
                let src = make_source_at(addr, &tex_words(dim, w, h, layers, mips, 42, 4));
                if crate::resource::host_resource(src).is_none() {
                    let vmem = host.video_memory();
                    let rem = unsafe { host.device.GetDeviceRemovedReason() };
                    panic!(
                        "host_resource(src) returned None at idx={idx} ({dim}, {w}x{h}, layers={layers}, mips={mips}), vmem={vmem:?}, removed={rem:?}, not_made_for_now={}",
                        crate::resource::NOT_MADE_FOR_NOW.load(Relaxed)
                    );
                }
                sources.push((addr, src, dim, w, h, layers, mips, reads, writes));
            }
        }
        let base_tex_vram = crate::resource::HOST_TEXTURES[1].load(Relaxed);
        let base_through_vram: u64 = super::THROUGH
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or(0, |m| {
                m.values()
                    .filter(|t| t.buffer.get().is_some_and(Option::is_some))
                    .map(|t| t.bytes)
                    .sum()
            });

        for (label, cast_on, direct_on) in [
            ("castable-zero-copy  (CAST=1)", true, true),
            ("copy-direct-texture (CAST=0, DIRECT=1)", false, true),
            ("copy-through-buffer (CAST=0, DIRECT=0)", false, false),
        ] {
            let _guard = CastFlagGuard::set(Some(cast_on), Some(direct_on));
            let heap = HostHeap::new(false, 256).unwrap();
            let slots = heap.dynamic(118).unwrap();
            let mut entries = Vec::with_capacity(59);

            for (idx, &(addr, src, dim, w, h, layers, mips, reads, writes)) in sources.iter().enumerate() {
                let placed_words = tex_words(dim, w, h, layers, mips, 67, 0);
                let srv_dim = if layers == 6 {
                    D3D12_SRV_DIMENSION_TEXTURECUBE.0 as u32
                } else {
                    4u32
                };
                let uav_dim = if layers > 1 { 5u32 } else { 4u32 };
                let mut placed_desc = [0u32; 16];
                placed_desc[..10].copy_from_slice(&[67, srv_dim, 5768, 0, 0, u32::from(mips), 0, 0, 0, 0]);
                placed_desc[10] = addr as u32;
                placed_desc[11] = (addr >> 32) as u32;
                let uav = View::Unordered(
                    src as usize,
                    0,
                    Some([42, uav_dim, 0, 0, u32::from(layers), 0, 0, 0, 0, 0]),
                );
                let srv = View::Placed(false, placed_words, placed_desc);
                let uav_slot = slots + (idx as u32) * 2;
                let srv_slot = uav_slot + 1;
                heap.make_at(uav_slot, &uav);
                heap.make_at(srv_slot, &srv);
                entries.push((uav, srv, uav_slot, srv_slot, layers, reads, writes));
            }

            // Warm up 5 frames (also allocates any lazy placed textures / Through buffers in copy modes).
            const WARMUP: usize = 5;
            const FRAMES: usize = 30;
            let mut gpu_ms_samples = Vec::with_capacity(FRAMES);
            let mut cpu_us_samples = Vec::with_capacity(FRAMES);
            let mut copies_per_frame = 0u64;

            for frame in 0..(WARMUP + FRAMES) {
                let copies_start = TEST_ALIAS_COPIES.get();
                let cpu_t0 = std::time::Instant::now();
                let list = host.new_list().unwrap_or_else(|e| {
                    crate::host::fail(format_args!("new_list failed at {label} frame={frame}: {e}"))
                });
                unsafe {
                    list.list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                }
                let val = pack_rgb9e5_unit(10 + (frame as u32 % 50), 20, 30);
                for (uav, srv, uav_slot, srv_slot, layers, reads, writes) in &entries {
                    for r in 0..*reads {
                        if r > 0 || *writes > 0 {
                            crate::draw::readable(&list, ResourceType::Uav, uav);
                            unsafe {
                                if *layers == 6 {
                                    list.list.SetComputeRootSignature(&write_cube_cs.0);
                                    list.list.SetPipelineState(&write_cube_cs.1);
                                } else {
                                    list.list.SetComputeRootSignature(&write_cs.0);
                                    list.list.SetPipelineState(&write_cs.1);
                                }
                                list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, *uav_slot));
                                list.list.SetComputeRoot32BitConstants(1, 1, (&raw const val).cast(), 0);
                                list.list.Dispatch(1, 1, 1);
                            }
                        }
                        crate::draw::readable(&list, ResourceType::Srv, srv);
                        unsafe {
                            if *layers == 6 {
                                list.list.SetComputeRootSignature(&read_cube_cs.0);
                                list.list.SetPipelineState(&read_cube_cs.1);
                            } else {
                                list.list.SetComputeRootSignature(&read_cs.0);
                                list.list.SetPipelineState(&read_cs.1);
                            }
                            list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, *srv_slot));
                            list.list.SetComputeRootUnorderedAccessView(1, sink_gpu);
                            list.list.Dispatch(1, 1, 1);
                        }
                    }
                }
                unsafe {
                    list.list.EndQuery(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    list.list.ResolveQueryData(&qheap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &qbuf, 0);
                }
                list.close();
                let cpu_us = cpu_t0.elapsed().as_secs_f64() * 1e6;
                host.execute(&[&list]);
                copies_per_frame = TEST_ALIAS_COPIES.get() - copies_start;
                if frame >= WARMUP {
                    let mut mapped = std::ptr::null_mut();
                    let ticks = unsafe {
                        qbuf.Map(0, None, Some(&mut mapped)).unwrap();
                        let pair = mapped.cast::<[u64; 2]>().read_unaligned();
                        qbuf.Unmap(0, None);
                        pair[1].saturating_sub(pair[0])
                    };
                    gpu_ms_samples.push(ticks as f64 * 1000.0 / freq as f64);
                    cpu_us_samples.push(cpu_us);
                }
            }

            let dup_tex_mib =
                crate::resource::HOST_TEXTURES[1].load(Relaxed).saturating_sub(base_tex_vram) as f64 / (1024.0 * 1024.0);
            let through_after: u64 = super::THROUGH
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map_or(0, |m| {
                    m.values()
                        .filter(|t| t.buffer.get().is_some_and(Option::is_some))
                        .map(|t| t.bytes)
                        .sum()
                });
            let stage_buf_mib = through_after.saturating_sub(base_through_vram) as f64 / (1024.0 * 1024.0);
            gpu_ms_samples.sort_by(f64::total_cmp);
            cpu_us_samples.sort_by(f64::total_cmp);
            let gpu_mean = gpu_ms_samples.iter().sum::<f64>() / FRAMES as f64;
            let gpu_med = gpu_ms_samples[FRAMES / 2];
            let cpu_med = cpu_us_samples[FRAMES / 2];
            println!(
                "{label}: gpu_mean={gpu_mean:.3} ms, gpu_median={gpu_med:.3} ms, cpu_record_median={cpu_med:.1} us, copies/frame={copies_per_frame}, dup_tex_vram={dup_tex_mib:.1} MiB, stage_buf_vram={stage_buf_mib:.1} MiB, extra_vram={:.1} MiB",
                dup_tex_mib + stage_buf_mib
            );

            heap.release(slots, 118);
        }

        for (_, src, ..) in sources {
            crate::object::release(src);
        }
    }

    /// Both committed (`CreateCommittedResource3`) and placed (`CreatePlacedResource2`, via
    /// `pool::texture_with_cast` and direct `ID3D12Heap` placement) `R32_UINT` 2D, 2D-array, and
    /// 3D textures start in `D3D12_BARRIER_LAYOUT_COMMON` (`state == 0`), write texels through
    /// UAVs after legacy `ResourceBarrier` transitions, transition with legacy `ensure_state` to
    /// `SHADER_RESOURCE`, and sample directly via `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` SRVs with zero
    /// `alias` copies.
    #[test]
    fn committed_and_placed_r32_uint_textures_cast_to_r9g9b9e5_under_legacy_barriers() {
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP, DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC,
        };

        struct PoolCastGuard(bool, bool);
        impl PoolCastGuard {
            fn new(pool_targets: bool) -> Self {
                let prev = (
                    super::TEST_POOL_CAST_TARGETS.get(),
                    crate::pool::TEST_POOL_FORCE.get(),
                );
                super::TEST_POOL_CAST_TARGETS.set(pool_targets);
                crate::pool::TEST_POOL_FORCE.set(pool_targets);
                Self(prev.0, prev.1)
            }
        }
        impl Drop for PoolCastGuard {
            fn drop(&mut self) {
                super::TEST_POOL_CAST_TARGETS.set(self.0);
                crate::pool::TEST_POOL_FORCE.set(self.1);
            }
        }

        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::relaxed_format_casting(&host.device) {
            eprintln!("host lacks RelaxedFormatCastingSupported; skipping committed+placed cast test");
            return;
        }
        let _cast_guard = CastFlagGuard::set(Some(true), Some(true));
        let heap = HostHeap::new(false, 32).unwrap();
        let (out_buf, out_ptr) = host.shared_buffer(1024).unwrap();
        // SAFETY: live buffer.
        let out_gpu = unsafe { out_buf.GetGPUVirtualAddress() };

        let write_2d = compile_cs(
            "RWTexture2D<uint> u : register(u0);\n\
             cbuffer C : register(b0) { uint packed_val; };\n\
             [numthreads(4, 4, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { u[id.xy] = packed_val; }",
            &[RootSlot::UavTable, RootSlot::Const(0, 1)],
            false,
        );
        let read_2d = compile_cs(
            "Texture2D<float3> t : register(t0);\n\
             SamplerState s : register(s0);\n\
             RWByteAddressBuffer o : register(u0);\n\
             [numthreads(1, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) {\n\
                 o.Store3(0, asuint(t.SampleLevel(s, float2(0.5, 0.5), 0.0)));\n\
                 o.Store3(12, asuint(t.SampleLevel(s, float2(0.5, 0.5), 1.0)));\n\
             }",
            &[RootSlot::SrvTable, RootSlot::Uav(0)],
            true,
        );
        let write_arr = compile_cs(
            "RWTexture2DArray<uint> u : register(u0);\n\
             cbuffer C : register(b0) { uint bias; };\n\
             [numthreads(4, 4, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) {\n\
                 uint s = id.z;\n\
                 u[id] = (24u << 27) | (bias + s * 11u) | ((bias + s * 7u + 3u) << 9) | ((bias + s * 5u + 9u) << 18);\n\
             }",
            &[RootSlot::UavTable, RootSlot::Const(0, 1)],
            false,
        );
        let read_arr = compile_cs(
            "Texture2DArray<float3> t : register(t0);\n\
             SamplerState s : register(s0);\n\
             RWByteAddressBuffer o : register(u0);\n\
             [numthreads(1, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) {\n\
                 [unroll] for (uint k = 0; k < 3; ++k) {\n\
                     o.Store3(k * 12, asuint(t.SampleLevel(s, float3(0.5, 0.5, k), 0.0)));\n\
                 }\n\
             }",
            &[RootSlot::SrvTable, RootSlot::Uav(0)],
            true,
        );
        let write_3d = compile_cs(
            "RWTexture3D<uint> u : register(u0);\n\
             cbuffer C : register(b0) { uint bias; };\n\
             [numthreads(4, 4, 4)]\n\
             void main(uint3 id : SV_DispatchThreadID) {\n\
                 u[id] = (24u << 27) | (bias + id.x) | ((bias + id.y + 10u) << 9) | ((bias + id.z + 20u) << 18);\n\
             }",
            &[RootSlot::UavTable, RootSlot::Const(0, 1)],
            false,
        );
        let read_3d = compile_cs(
            "Texture3D<float3> t : register(t0);\n\
             SamplerState s : register(s0);\n\
             RWByteAddressBuffer o : register(u0);\n\
             [numthreads(1, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) {\n\
                 o.Store3(0, asuint(t.SampleLevel(s, float3(2.5 / 8.0, 3.5 / 8.0, 1.5 / 4.0), 0.0)));\n\
             }",
            &[RootSlot::SrvTable, RootSlot::Uav(0)],
            true,
        );

        // Exercise both runtime paths: `CreateCommittedResource3` (`placed_pool == false`) and
        // `CreatePlacedResource2` via `pool::texture_with_cast` (`placed_pool == true`).
        for (mode_idx, placed_pool) in [(0u32, false), (1u32, true)] {
            let _pool_guard = PoolCastGuard::new(placed_pool);
            let bias = 20 + mode_idx * 40;

            // 1. 2D 2-mip R32_UINT texture
            {
                let addr = alloc_title_pages(256 << 10);
                let source = make_source_at(addr, &tex_words(3, 16, 16, 1, 2, 42, 4));
                let copy = crate::resource::host_copy(source).expect("source host copy");
                assert!(copy.castable_r9g9b9e5, "R32_UINT 2D must be castable (placed={placed_pool})");
                assert_eq!(copy.state.load(Relaxed), 0, "castable texture must start in legacy COMMON (0)");
                assert_eq!(crate::pool::fresh(&copy.texture), placed_pool, "pool placement mismatch");

                let placed_words = tex_words(3, 16, 16, 1, 2, 67, 0);
                let mut placed_desc = [0u32; 16];
                placed_desc[..10].copy_from_slice(&[67, 4, 5768, 0, 0, 2, 0, 0, 0, 0]);
                placed_desc[10] = addr as u32;
                placed_desc[11] = (addr >> 32) as u32;
                let uav0 = View::Unordered(source as usize, 0, Some([42, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
                let uav1 = View::Unordered(source as usize, 0, Some([42, 4, 1, 0, 0, 0, 0, 0, 0, 0]));
                let srv = View::Placed(false, placed_words, placed_desc);
                let placed_obj = match crate::descriptor::host::placed_texture(&srv).unwrap() {
                    View::Shader(r, _) => r as This,
                    _ => unreachable!(),
                };

                let slots = heap.dynamic(3).unwrap();
                heap.make_at(slots, &uav0);
                heap.make_at(slots + 1, &uav1);
                heap.make_at(slots + 2, &srv);

                let copies_before = TEST_ALIAS_COPIES.get();
                let list = host.new_list().unwrap();
                crate::draw::readable(&list, ResourceType::Uav, &uav0);
                let p0 = pack_rgb9e5_unit(bias + 1, bias + 2, bias + 3);
                let p1 = pack_rgb9e5_unit(bias + 11, bias + 12, bias + 13);
                unsafe {
                    list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                    list.list.SetComputeRootSignature(&write_2d.0);
                    list.list.SetPipelineState(&write_2d.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots));
                    list.list.SetComputeRoot32BitConstants(1, 1, (&raw const p0).cast(), 0);
                    list.list.Dispatch(4, 4, 1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots + 1));
                    list.list.SetComputeRoot32BitConstants(1, 1, (&raw const p1).cast(), 0);
                    list.list.Dispatch(2, 2, 1);

                    assert!(crate::draw::readable(&list, ResourceType::Srv, &srv));
                    list.list.SetComputeRootSignature(&read_2d.0);
                    list.list.SetPipelineState(&read_2d.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots + 2));
                    list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
                    list.list.Dispatch(1, 1, 1);
                }
                list.close();
                host.execute(&[&list]);
                assert_eq!(TEST_ALIAS_COPIES.get() - copies_before, 0, "0 alias copies (placed={placed_pool})");
                assert!(crate::resource::made_copy(placed_obj).is_none());
                let m0 = unsafe { out_ptr.cast::<[f32; 3]>().read_volatile() };
                let m1 = unsafe { out_ptr.add(12).cast::<[f32; 3]>().read_volatile() };
                assert_eq!(m0, [(bias + 1) as f32, (bias + 2) as f32, (bias + 3) as f32]);
                assert_eq!(m1, [(bias + 11) as f32, (bias + 12) as f32, (bias + 13) as f32]);
                heap.release(slots, 3);
                crate::object::release(source);
            }

            // 2. 2D Array (3 slices) R32_UINT texture
            {
                let addr = alloc_title_pages(256 << 10);
                let source = make_source_at(addr, &tex_words(3, 16, 16, 3, 1, 42, 4));
                let copy = crate::resource::host_copy(source).expect("array source host copy");
                assert!(copy.castable_r9g9b9e5);
                assert_eq!(crate::pool::fresh(&copy.texture), placed_pool);

                let placed_words = tex_words(3, 16, 16, 3, 1, 67, 0);
                let mut placed_desc = [0u32; 16];
                // TEXTURE2DARRAY = 5: MostDetailedMip=0, MipLevels=1, FirstArraySlice=0, ArraySize=3
                placed_desc[..10].copy_from_slice(&[67, 5, 5768, 0, 0, 1, 0, 3, 0, 0]);
                placed_desc[10] = addr as u32;
                placed_desc[11] = (addr >> 32) as u32;
                let uav = View::Unordered(source as usize, 0, Some([42, 5, 0, 0, 3, 0, 0, 0, 0, 0]));
                let srv = View::Placed(false, placed_words, placed_desc);

                let slots = heap.dynamic(2).unwrap();
                heap.make_at(slots, &uav);
                heap.make_at(slots + 1, &srv);
                let copies_before = TEST_ALIAS_COPIES.get();
                let list = host.new_list().unwrap();
                crate::draw::readable(&list, ResourceType::Uav, &uav);
                unsafe {
                    list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                    list.list.SetComputeRootSignature(&write_arr.0);
                    list.list.SetPipelineState(&write_arr.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots));
                    list.list.SetComputeRoot32BitConstants(1, 1, (&raw const bias).cast(), 0);
                    list.list.Dispatch(4, 4, 3);

                    assert!(crate::draw::readable(&list, ResourceType::Srv, &srv));
                    list.list.SetComputeRootSignature(&read_arr.0);
                    list.list.SetPipelineState(&read_arr.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots + 1));
                    list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
                    list.list.Dispatch(1, 1, 1);
                }
                list.close();
                host.execute(&[&list]);
                assert_eq!(TEST_ALIAS_COPIES.get() - copies_before, 0);
                for k in 0..3u32 {
                    let got = unsafe { out_ptr.add(k as usize * 12).cast::<[f32; 3]>().read_volatile() };
                    assert_eq!(
                        got,
                        [(bias + k * 11) as f32, (bias + k * 7 + 3) as f32, (bias + k * 5 + 9) as f32],
                        "placed={placed_pool} slice {k}"
                    );
                }
                heap.release(slots, 2);
                crate::object::release(source);
            }

            // 3. 3D Volume (`8x8x4`) R32_UINT texture
            {
                let addr = alloc_title_pages(256 << 10);
                let source = make_source_at(addr, &tex_words(4, 8, 8, 4, 1, 42, 4));
                let copy = crate::resource::host_copy(source).expect("3d source host copy");
                assert!(copy.castable_r9g9b9e5);
                assert_eq!(crate::pool::fresh(&copy.texture), placed_pool);

                let placed_words = tex_words(4, 8, 8, 4, 1, 67, 0);
                let mut placed_desc = [0u32; 16];
                placed_desc[..10].copy_from_slice(&[67, 8, 5768, 0, 0, 1, 0, 0, 0, 0]);
                placed_desc[10] = addr as u32;
                placed_desc[11] = (addr >> 32) as u32;
                let uav = View::Unordered(source as usize, 0, Some([42, 8, 0, 0, 4, 0, 0, 0, 0, 0]));
                let srv = View::Placed(false, placed_words, placed_desc);

                let slots = heap.dynamic(2).unwrap();
                heap.make_at(slots, &uav);
                heap.make_at(slots + 1, &srv);
                let copies_before = TEST_ALIAS_COPIES.get();
                let list = host.new_list().unwrap();
                crate::draw::readable(&list, ResourceType::Uav, &uav);
                unsafe {
                    list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                    list.list.SetComputeRootSignature(&write_3d.0);
                    list.list.SetPipelineState(&write_3d.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots));
                    list.list.SetComputeRoot32BitConstants(1, 1, (&raw const bias).cast(), 0);
                    list.list.Dispatch(2, 2, 1);

                    assert!(crate::draw::readable(&list, ResourceType::Srv, &srv));
                    list.list.SetComputeRootSignature(&read_3d.0);
                    list.list.SetPipelineState(&read_3d.1);
                    list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots + 1));
                    list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
                    list.list.Dispatch(1, 1, 1);
                }
                list.close();
                host.execute(&[&list]);
                assert_eq!(TEST_ALIAS_COPIES.get() - copies_before, 0);
                let got = unsafe { out_ptr.cast::<[f32; 3]>().read_volatile() };
                assert_eq!(got, [(bias + 2) as f32, (bias + 3 + 10) as f32, (bias + 1 + 20) as f32]);
                heap.release(slots, 2);
                crate::object::release(source);
            }
        }

        // Direct `create_placed_r9g9b9e5_or_legacy` at a non-zero `ID3D12Heap` offset: UAV write ->
        // legacy `ResourceBarrier` -> `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` SRV sample.
        {
            let mut desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: 8,
                Height: 8,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32_UINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            };
            let info = super::r9g9b9e5_placed_allocation_info(&host.device, &mut desc);
            let offset = info.Alignment.max(65536);
            let mut raw_heap: Option<ID3D12Heap> = None;
            unsafe {
                host.device
                    .CreateHeap(
                        &D3D12_HEAP_DESC {
                            SizeInBytes: offset + info.SizeInBytes.max(65536),
                            Properties: D3D12_HEAP_PROPERTIES {
                                Type: D3D12_HEAP_TYPE_DEFAULT,
                                ..Default::default()
                            },
                            Alignment: 0,
                            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                        },
                        &mut raw_heap,
                    )
                    .unwrap();
            }
            let raw_heap = raw_heap.unwrap();
            let (tex, castable) = unsafe {
                super::create_placed_r9g9b9e5_or_legacy(
                    &host.device,
                    &raw_heap,
                    offset,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    true,
                )
                .unwrap()
            };
            assert!(castable);
            let slots = heap.dynamic(2).unwrap();
            let step = unsafe {
                host.device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            } as usize;
            let cpu0 = unsafe { heap.heap.GetCPUDescriptorHandleForHeapStart() };
            unsafe {
                host.device.CreateUnorderedAccessView(
                    &tex,
                    None::<&ID3D12Resource>,
                    Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                        },
                    }),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + slots as usize * step },
                );
                host.device.CreateShaderResourceView(
                    &tex,
                    Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: 1,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    }),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + (slots as usize + 1) * step },
                );
            }
            let list = host.new_list().unwrap();
            let packed = pack_rgb9e5_unit(311, 212, 113);
            unsafe {
                list.list.ResourceBarrier(&[crate::host::transition(
                    &tex,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                list.list.SetComputeRootSignature(&write_2d.0);
                list.list.SetPipelineState(&write_2d.1);
                list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots));
                list.list.SetComputeRoot32BitConstants(1, 1, (&raw const packed).cast(), 0);
                list.list.Dispatch(2, 2, 1);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &tex,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
                list.list.SetComputeRootSignature(&read_2d.0);
                list.list.SetPipelineState(&read_2d.1);
                list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slots + 1));
                list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);
            let got = unsafe { out_ptr.cast::<[f32; 3]>().read_volatile() };
            assert_eq!(got, [311.0, 212.0, 113.0]);
            heap.release(slots, 2);
        }
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Under `batch_descriptors()` (`LEONIDA_BATCH_DESCRIPTORS=1`), calling `HostHeap::make_listed`
    /// for a stale `R9G9B9E5` descriptor `words` flushes any queued `LISTED_COPIES` referencing the
    /// previous `views.slot(at)` before overwriting it (preserving earlier slots' views while
    /// updating subsequent slots to the replacement texture or null on failure).
    #[test]
    fn make_listed_stale_rebuild_flushes_batched_copies_before_overwrite() {
        struct BatchGuard(Option<bool>);
        impl BatchGuard {
            fn set(on: bool) -> Self {
                let prev = crate::descriptor::host::TEST_BATCH_DESCRIPTORS.get();
                crate::descriptor::host::TEST_BATCH_DESCRIPTORS.set(Some(on));
                Self(prev)
            }
        }
        impl Drop for BatchGuard {
            fn drop(&mut self) {
                crate::descriptor::host::TEST_BATCH_DESCRIPTORS.set(self.0);
            }
        }

        let Some(host) = crate::host::host() else {
            return;
        };
        if !super::relaxed_format_casting(&host.device) {
            return;
        }
        let _cast_guard = CastFlagGuard::set(Some(true), Some(true));
        let _batch_guard = BatchGuard::set(true);

        let heap = HostHeap::new(false, 16).unwrap();
        let (out_buf, out_ptr) = host.shared_buffer(256).unwrap();
        // SAFETY: live buffer.
        let out_gpu = unsafe { out_buf.GetGPUVirtualAddress() };

        let write_cs = compile_cs(
            "RWTexture2D<uint> u : register(u0);\n\
             cbuffer C : register(b0) { uint packed_val; };\n\
             [numthreads(4, 4, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { u[id.xy] = packed_val; }",
            &[RootSlot::UavTable, RootSlot::Const(0, 1)],
            false,
        );
        let read_cs = compile_cs(
            "Texture2D<float3> t : register(t0);\n\
             RWByteAddressBuffer o : register(u0);\n\
             [numthreads(1, 1, 1)]\n\
             void main(uint3 id : SV_DispatchThreadID) { o.Store3(0, asuint(t.Load(int3(0, 0, 0)))); }",
            &[RootSlot::SrvTable, RootSlot::Uav(0)],
            false,
        );

        let addr = alloc_title_pages(256 << 10);
        let source1 = make_source_at(addr, &tex_words(3, 8, 8, 1, 1, 42, 4));
        let placed_res_words = tex_words(3, 8, 8, 1, 1, 67, 0);
        let mut placed_desc = [0u32; 16];
        placed_desc[..10].copy_from_slice(&[67, 4, 5768, 0, 0, 1, 0, 0, 0, 0]);
        placed_desc[10] = addr as u32;
        placed_desc[11] = (addr >> 32) as u32;
        let mut slot_words = [0u32; 8];
        crate::descriptor::create_placed_srv(
            std::ptr::null(),
            &placed_res_words,
            &placed_desc,
            slot_words.as_mut_ptr() as u64,
        );
        let rec = [slot_words[0], slot_words[1], slot_words[2]];

        let uav1 = View::Unordered(source1 as usize, 0, Some([42, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
        let dyn_slots = heap.dynamic(4).unwrap();
        heap.make_at(dyn_slots, &uav1);

        // Seed `source1` before building the same-recording descriptor batch.
        let seed_list = host.new_list().unwrap();
        crate::draw::readable(&seed_list, ResourceType::Uav, &uav1);
        let packed1 = pack_rgb9e5_unit(45, 55, 65);
        unsafe {
            seed_list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            seed_list.list.SetComputeRootSignature(&write_cs.0);
            seed_list.list.SetPipelineState(&write_cs.1);
            seed_list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, dyn_slots));
            seed_list.list.SetComputeRoot32BitConstants(1, 1, (&raw const packed1).cast(), 0);
            seed_list.list.Dispatch(2, 2, 1);
            seed_list.list.ResourceBarrier(&[crate::host::transition(
                crate::resource::host_resource(source1).unwrap(),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);
        }
        seed_list.close();
        host.execute(&[&seed_list]);

        let rec_id = 0x9999u64;
        // `k1` queues a deferred copy from `views.slot(at)` holding `source1`.
        assert!(heap.make_listed(rec_id, rec, dyn_slots + 1).is_some());

        // Mid-table VA reuse replaces `source1` with `source2` before `flush_listed()`.
        let source2 = make_source_at(addr, &tex_words(3, 8, 8, 1, 1, 42, 4));
        let uav2 = View::Unordered(source2 as usize, 0, Some([42, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
        heap.make_at(dyn_slots + 2, &uav2);
        let seed2 = host.new_list().unwrap();
        crate::draw::readable(&seed2, ResourceType::Uav, &uav2);
        let packed2 = pack_rgb9e5_unit(145, 155, 165);
        unsafe {
            seed2.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            seed2.list.SetComputeRootSignature(&write_cs.0);
            seed2.list.SetPipelineState(&write_cs.1);
            seed2.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, dyn_slots + 2));
            seed2.list.SetComputeRoot32BitConstants(1, 1, (&raw const packed2).cast(), 0);
            seed2.list.Dispatch(2, 2, 1);
            seed2.list.ResourceBarrier(&[crate::host::transition(
                crate::resource::host_resource(source2).unwrap(),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            )]);
        }
        seed2.close();
        host.execute(&[&seed2]);

        // `k2` triggers `stale_at`: must flush `k1`'s queued copy BEFORE overwriting `views.slot(at)`.
        assert!(heap.make_listed(rec_id, rec, dyn_slots + 3).is_some());
        crate::descriptor::host::flush_listed();

        for (slot, want) in [
            (dyn_slots + 1, [45.0f32, 55.0, 65.0]),
            (dyn_slots + 3, [145.0f32, 155.0, 165.0]),
        ] {
            let read_list = host.new_list().unwrap();
            unsafe {
                read_list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
                read_list.list.SetComputeRootSignature(&read_cs.0);
                read_list.list.SetPipelineState(&read_cs.1);
                read_list.list.SetComputeRootDescriptorTable(0, gpu_slot(&heap, slot));
                read_list.list.SetComputeRootUnorderedAccessView(1, out_gpu);
                read_list.list.Dispatch(1, 1, 1);
            }
            read_list.close();
            host.execute(&[&read_list]);
            let got = unsafe { out_ptr.cast::<[f32; 3]>().read_volatile() };
            assert_eq!(got, want, "slot {slot} lost its pre-overwrite batched descriptor");
        }

        heap.release(dyn_slots, 4);
        crate::object::release(source1);
        crate::object::release(source2);
    }
}

#[cfg(test)]
mod backoff_tests {
    use super::turn_skipped;

    /// A texture that is not quiet yet takes every turn; a quiet one takes one
    /// in `every`, whatever its address (the turns of different textures are
    /// spread over the frames as before).
    #[test]
    fn a_quiet_texture_takes_one_turn_in_n() {
        let (after, every, hash_every) = (4, 16, 8);
        for start in [0usize, 0x1_0000, 0x37_0000, 0x7ff3_0000] {
            let turns: Vec<u64> =
                (0..2048u64).filter(|f| f.wrapping_add((start >> 16) as u64).is_multiple_of(hash_every)).collect();
            assert_eq!(turns.len(), 256);
            assert!(turns.iter().all(|&f| !turn_skipped(f, start, after - 1, after, every, hash_every)));
            let taken: Vec<u64> =
                turns.iter().copied().filter(|&f| !turn_skipped(f, start, after, after, every, hash_every)).collect();
            assert_eq!(taken.len(), 16, "{start:#x}");
            // Evenly: one turn in `every`, so a missed write shows at most that many turns late.
            assert!(taken.windows(2).all(|w| w[1] - w[0] == every * hash_every), "{start:#x}");
        }
    }
}

#[cfg(test)]
mod partial_tests {
    use super::partial_due;

    /// A partly mapped texture read with the bytes its pages held before
    /// its texels landed is read again the frame after the guards see the
    /// write, not 30 frames later; with no write, every 30th frame.
    #[test]
    fn a_partly_mapped_texture_is_read_again_after_a_write() {
        assert!(partial_due(None, 100, false));
        assert!(partial_due(None, 100, true));
        assert!(!partial_due(Some(100), 100, true));
        assert!(partial_due(Some(100), 101, true));
        assert!(!partial_due(Some(100), 101, false));
        assert!(!partial_due(Some(100), 129, false));
        assert!(partial_due(Some(100), 130, false));
    }
}

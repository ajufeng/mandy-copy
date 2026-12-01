//! `LEONIDA_TARGET_BARRIERS=3` does to the host's textures what the title's
//! barriers and syncs behind draws into targets ask (1: named textures moved
//! to their read state, 2: waits for what was drawn; off by default).
//!
//! The title tells the console when what it drew into a target has to be
//! there for the shaders that read it next: with a texture barrier of its
//! enhanced barriers (`Barrier(group count, groups)`, a newer list's 0x490;
//! render target or depth write access before, shader resource after, or
//! only the layouts where it is the texture's first or last use among the
//! lists run together), and with pipeline syncs. The retail title also
//! records texture barriers that name no texture (measured for the Vulkan
//! layer: `docs/d3d12_vulkan.md`, "List slot 146: texture barrier with no
//! resource"), which that layer takes for barriers on all memory and all
//! work (`runtime/shims/d3d12_xs_device.cpp` `console_barrier_groups`, whose
//! `kMaxConsoleBarrierGroups` says the measured calls pass one group).
//!
//! The host records one wait for shader writes for any of them (an unordered
//! access barrier with no resource) and moves no texture: a host texture
//! changes state where the host sees it used, and a view a shader picks from
//! the heap by a number it computes is not seen (`host.rs`: "directly indexed
//! textures are not transitioned"). So what a draw wrote into a target is
//! read by such a shader with the texture still in its target state and with
//! no wait that names targets before it. D3D12 asks for the texture to leave
//! the target state first. Where that would show is a card that keeps what
//! it draws in a cache of its own, and a target's compression beside it,
//! until then (a hypothesis: not measured on one); an NVIDIA card has shown
//! nothing of it.
//!
//! With the switch, after monte-alt/vesper 7b7e556 (GPL-3.0, as this; its
//! `summarize_barrier_groups` and `classify_texture_direct_transition`,
//! which say "Bindless SRV reads ... never call `HostList::transition`, so
//! RTV/DSV <-> SRV texture barriers MUST remain ordered"), in two parts,
//! each a bit of it:
//!
//! - 1: a texture barrier that names a texture and leaves it to be read (by
//!   shaders, or as a copy's source after draws) moves the texture's host
//!   copy to that state ([`read_state`]), as a legacy transition barrier of
//!   the title's does (`super::host_barrier`); the draw that writes it next
//!   moves it back, as every draw does for its targets. Vesper takes the
//!   barriers that name the accesses on both sides; here also those that
//!   only name the layouts (a texture's first or last use among the lists
//!   run together: the idiom of the PC's enhanced barriers, whose layout
//!   words the title passes as the PC's, `legacy_state_for_layout` in
//!   `d3d12_xs_device.cpp`). All of a texture is moved, as for the legacy
//!   barriers: a barrier on some of its levels, slices or planes moves it
//!   only if it has no others, and else waits.
//! - 2: a barrier on all memory (a texture barrier that names none, a global
//!   one) and a pipeline sync that come after target writes
//!   ([`Global::waits`]) record a wait for everything in place of the one
//!   for shader writes (`crate::host::HostList::wait_for_everything`, the
//!   wait of the copies done at their place in a list), if the list drew
//!   anything since its last (`crate::draw::State::wait_for_targets`).
//!
//! Only towards reads: a barrier back to a target state at a list's first
//! use of the texture would be moved to the list's start
//! (`HostList::transition`), before the reads it comes after; and not from
//! unordered access or from any access, which a shader may have written
//! through a view the host does not see, behind that start.
//!
//! Off by default: that this is what #2770 and #2771 show (black patches of
//! ground on an RX 9070 XT and an RX 7800 XT, in a different place every
//! frame, which vesper does not show on the RX 9070 XT) is a hypothesis. No
//! such card was here, there is no report of them from an RX 6800, and what
//! the waits cost a frame is not measured. Read in the code and run on an
//! RTX 3090 and on WARP, where the tests below say what is recorded and that
//! it runs. The debug layer has not said that it is legal: it was not on the
//! machine (it needs the system's own SDK layers, also beside the Agility
//! SDK's).

use crate::object::This;
use windows::Win32::Graphics::Direct3D12 as d3d;

/// `D3D12_BARRIER_ACCESS` words, the console's as the PC's.
const COMMON: u32 = d3d::D3D12_BARRIER_ACCESS_COMMON.0 as u32;
const RENDER_TARGET: u32 = d3d::D3D12_BARRIER_ACCESS_RENDER_TARGET.0 as u32;
const DEPTH_WRITE: u32 = d3d::D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0 as u32;
const DEPTH_READ: u32 = d3d::D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32;
const SHADER_RESOURCE: u32 = d3d::D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32;
const COPY_DEST: u32 = d3d::D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32;
const COPY_SOURCE: u32 = d3d::D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32;
const RESOLVE_SOURCE: u32 = d3d::D3D12_BARRIER_ACCESS_RESOLVE_SOURCE.0 as u32;
const NO_ACCESS: u32 = d3d::D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;

/// `D3D12_BARRIER_SYNC`: the half of a split barrier that stands elsewhere.
const SYNC_SPLIT: u32 = d3d::D3D12_BARRIER_SYNC_SPLIT.0 as u32;

const fn layout(layout: d3d::D3D12_BARRIER_LAYOUT) -> u32 {
    layout.0 as u32
}

/// `D3D12_BARRIER_LAYOUT` words a texture is left in to be read: by shaders;
/// as depth and by shaders; by anything that reads; by any access that needs
/// no layout of its own (shaders and copies among them); as a copy's source.
/// And the one that says there is nothing in it to keep.
const SHADER_LAYOUTS: [u32; 3] = [
    layout(d3d::D3D12_BARRIER_LAYOUT_SHADER_RESOURCE),
    layout(d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE),
    layout(d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE),
];
const DEPTH_READ_LAYOUT: u32 = layout(d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ);
const READ_LAYOUTS: [u32; 3] = [
    layout(d3d::D3D12_BARRIER_LAYOUT_GENERIC_READ),
    layout(d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ),
    layout(d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ),
];
const COMMON_LAYOUTS: [u32; 3] = [
    layout(d3d::D3D12_BARRIER_LAYOUT_COMMON),
    layout(d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON),
    layout(d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON),
];
const COPY_LAYOUTS: [u32; 3] = [
    layout(d3d::D3D12_BARRIER_LAYOUT_COPY_SOURCE),
    layout(d3d::D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE),
    layout(d3d::D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE),
];
const UNDEFINED_LAYOUT: u32 = layout(d3d::D3D12_BARRIER_LAYOUT_UNDEFINED);

/// `D3D12_TEXTURE_BARRIER_FLAG_DISCARD`: what the texture holds is not kept.
const DISCARD: u32 = d3d::D3D12_TEXTURE_BARRIER_FLAG_DISCARD.0 as u32;

/// Host states (`D3D12_RESOURCE_STATES`) a texture is read in.
const HOST_DEPTH_READ: u32 = d3d::D3D12_RESOURCE_STATE_DEPTH_READ.0 as u32;
const HOST_SHADER_RESOURCE: u32 = d3d::D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32;
const HOST_COPY_SOURCE: u32 = d3d::D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32;
const HOST_RESOLVE_SOURCE: u32 = d3d::D3D12_RESOURCE_STATE_RESOLVE_SOURCE.0 as u32;

/// `D3D12_BARRIER_GROUP`: 16 bytes (`super::NEWER_METHODS` says where the
/// title builds them); `kind` 0 global, 1 texture, 2 buffer barriers.
#[repr(C)]
#[derive(Clone, Copy)]
struct Group {
    kind: u32,
    count: u32,
    barriers: *const u8,
}

/// The words every barrier begins with, and all of `D3D12_GLOBAL_BARRIER`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Global {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
}

/// `D3D12_TEXTURE_BARRIER`, 64 bytes: the words, the layouts before and after, the texture,
/// its subresources (`first_level` is all ones for all of them, else an index or a first mip
/// level of the range the next words give) and the flags.
#[repr(C)]
#[derive(Clone, Copy)]
struct Texture {
    global: Global,
    layout_before: u32,
    layout_after: u32,
    resource: This,
    first_level: u32,
    _range: [u32; 5],
    flags: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<Group>() == 16 && size_of::<Global>() == 16);
const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<Texture>() == size_of::<d3d::D3D12_TEXTURE_BARRIER>());
    assert!(offset_of!(Texture, resource) == offset_of!(d3d::D3D12_TEXTURE_BARRIER, pResource));
    assert!(offset_of!(Texture, first_level) == offset_of!(d3d::D3D12_TEXTURE_BARRIER, Subresources));
    assert!(offset_of!(Texture, flags) == offset_of!(d3d::D3D12_TEXTURE_BARRIER, Flags));
};

/// The most groups of a call and barriers of a group that are looked at
/// (the bounds of `console_barrier_groups` of the Vulkan layer); a call with
/// more waits as one that names no texture.
const MOST_GROUPS: u32 = 1024;
const MOST_BARRIERS: u32 = 65536;

/// The switch's name, and its bits: the textures the title's barriers name
/// are moved, and its barriers on all memory and its syncs wait for what
/// was drawn (the module's text).
const SWITCH: &str = "LEONIDA_TARGET_BARRIERS";
const MOVES: u8 = 1;
const WAITS: u8 = 2;

#[cfg(test)]
thread_local! {
    /// A test's choice for [`bits`], for its thread only.
    pub(crate) static TEST_BITS: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    /// The waits this thread recorded for the title's barriers and syncs (`super::wait`):
    /// for everything, and for shader writes alone.
    pub(crate) static TEST_WAITS: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// The bits `LEONIDA_TARGET_BARRIERS` set to `value` asks for: its number's
/// (1, 2, or 3 for both); none where it is not set or is no number.
fn bits_of(value: Option<&std::ffi::OsStr>) -> u8 {
    let number = value.and_then(|v| v.to_str()).and_then(|v| v.trim().parse::<u8>().ok());
    number.unwrap_or(0) & (MOVES | WAITS)
}

/// What of the title's barriers and syncs behind target writes is applied to
/// the host's textures ([`MOVES`], [`WAITS`]; the module's text): what
/// `LEONIDA_TARGET_BARRIERS` says, none where it is not set; both or none by
/// turns with `LEONIDA_AB` in a diagnostics build.
fn bits() -> u8 {
    #[cfg(test)]
    if let Some(bits) = TEST_BITS.get() {
        return bits;
    }
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit(SWITCH)) {
            return if crate::ab::on(bit) { MOVES | WAITS } else { 0 };
        }
    }
    static BITS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| {
        let set = std::env::var_os(SWITCH);
        let bits = bits_of(set.as_deref());
        if let Some(set) = set {
            // (Said once where it is set, also if it came to nothing: a log says which run it is.)
            tracing::info!(
                "LEONIDA_TARGET_BARRIERS={set:?} is taken as {bits}: 1 moves the textures the title's barriers leave to \
                 be read to that state, 2 waits for what was drawn into targets at its barriers on all memory and \
                 its pipeline syncs, 3 both, 0 neither (one wait for shader writes for each, as without it)"
            );
        }
        bits
    })
}

/// Whether a pipeline sync of the title's waits for what was drawn into
/// targets ([`WAITS`]).
pub(super) fn waits() -> bool {
    bits() & WAITS != 0
}

impl Global {
    /// The first half of a split barrier: its second half is the barrier.
    fn begins(self) -> bool {
        self.sync_after == SYNC_SPLIT
    }

    /// It names no access before it: the memory's first use among the lists
    /// run together. (By the access alone: a barrier that names one is taken
    /// by it, also where it says that no work comes before.)
    fn first(self) -> bool {
        self.access_before == NO_ACCESS
    }

    /// It names no access after it: the memory's last use among the lists
    /// run together.
    fn last(self) -> bool {
        self.access_after == NO_ACCESS
    }

    /// It comes after draws into the memory it names.
    fn drawn(self) -> bool {
        self.access_before & (RENDER_TARGET | DEPTH_WRITE) != 0
    }

    /// Whether what was drawn into targets is waited for at this barrier:
    /// it comes after draws; or, where it is for all memory (`all`: a global
    /// barrier, or a texture barrier that names no texture), after any access,
    /// or before reads with nothing of these lists before it (what the lists
    /// before them drew).
    fn waits(self, all: bool) -> bool {
        if self.begins() {
            false
        } else if self.first() {
            let a = self.access_after;
            all && !self.last() && (a == COMMON || a & SHADER_RESOURCE != 0)
        } else {
            self.drawn() || all && self.access_before == COMMON
        }
    }
}

/// The host state a texture barrier leaves its texture in for the shaders
/// or the copy that read it next, if it leaves it to be read only: by the
/// access after it, or, where it names none (the texture's last use among
/// the lists run together, or any access), by the layout after it.
///
/// Only behind draws into it, a copy into it, or no access among these
/// lists: a list's first move of a texture is done before the list
/// (`HostList::transition`). Draws and copies come ahead of that because the
/// host sees them; a shader's write through a view it picks from the heap
/// would not, so nothing is moved behind unordered access, nor behind any
/// access (which may be that), nor behind reads.
fn read_state(b: &Texture) -> Option<u32> {
    let g = b.global;
    if g.begins() {
        return None;
    }
    let target = g.drawn() && g.access_before & !(RENDER_TARGET | DEPTH_WRITE | DEPTH_READ) == 0;
    let copied = g.access_before == COPY_DEST;
    if !(g.first() || target || copied) {
        return None;
    }
    if !g.last() && g.access_after != COMMON {
        let a = g.access_after;
        if a & SHADER_RESOURCE != 0 && a & !(SHADER_RESOURCE | DEPTH_READ | COPY_SOURCE | RESOLVE_SOURCE) == 0 {
            let also = |access: u32, state: u32| if a & access != 0 { state } else { 0 };
            return Some(
                HOST_SHADER_RESOURCE
                    | also(DEPTH_READ, HOST_DEPTH_READ)
                    | also(COPY_SOURCE, HOST_COPY_SOURCE)
                    | also(RESOLVE_SOURCE, HOST_RESOLVE_SOURCE),
            );
        }
        return (target && a == COPY_SOURCE).then_some(HOST_COPY_SOURCE);
    }
    let l = b.layout_after;
    if SHADER_LAYOUTS.contains(&l) {
        Some(HOST_SHADER_RESOURCE)
    } else if l == DEPTH_READ_LAYOUT {
        Some(HOST_DEPTH_READ | HOST_SHADER_RESOURCE)
    } else if READ_LAYOUTS.contains(&l) || COMMON_LAYOUTS.contains(&l) && (target || copied) {
        Some(HOST_SHADER_RESOURCE | HOST_COPY_SOURCE)
    } else if COPY_LAYOUTS.contains(&l) && target {
        Some(HOST_COPY_SOURCE)
    } else {
        None
    }
}

/// In a texture's state word (no host state has these bits). [`DRAWN`]: its
/// barrier comes after draws into it, so where the host has no texture of
/// that name to move, what was drawn is waited for. [`PART`]: its barrier
/// names some of its subresources, not all.
pub(super) const DRAWN: u32 = 0x8000_0000;
pub(super) const PART: u32 = 0x4000_0000;

/// What a call of the title's enhanced barriers asks of targets. With
/// `moves`, `named` is given each texture a barrier leaves to be read and
/// its host state ([`read_state`]) with [`DRAWN`] and [`PART`]. The answer
/// is whether any other barrier waits for what was drawn ([`Global::waits`]).
///
/// # Safety
/// `groups` is null or the title's `count` groups, each with its barriers.
unsafe fn asked(count: u32, groups: *const u8, moves: bool, mut named: impl FnMut(This, u32)) -> bool {
    if groups.is_null() {
        return false;
    }
    let mut every = count > MOST_GROUPS;
    for g in 0..count.min(MOST_GROUPS) as usize {
        // SAFETY: one of the caller's groups.
        let group = unsafe { groups.cast::<Group>().add(g).read_unaligned() };
        if group.barriers.is_null() || group.kind > 1 {
            continue;
        }
        every |= group.count > MOST_BARRIERS;
        for i in 0..group.count.min(MOST_BARRIERS) as usize {
            if group.kind == 0 {
                // SAFETY: one of the group's global barriers.
                let b = unsafe { group.barriers.cast::<Global>().add(i).read_unaligned() };
                every |= b.waits(true);
                continue;
            }
            // SAFETY: one of the group's texture barriers.
            let b = unsafe { group.barriers.cast::<Texture>().add(i).read_unaligned() };
            let none = b.resource.is_null();
            match read_state(&b) {
                Some(state) if moves && !none => {
                    let drawn = if b.global.drawn() { DRAWN } else { 0 };
                    let part = if b.first_level != u32::MAX { PART } else { 0 };
                    named(b.resource, state | drawn | part);
                }
                // (Nothing of a texture whose first use says it holds nothing to keep.)
                _ if b.global.first() && (b.layout_before == UNDEFINED_LAYOUT || b.flags & DISCARD != 0) => {}
                _ => every |= b.global.waits(none),
            }
        }
    }
    every
}

/// The textures a call may move by name.
const NAMED: usize = 31;

/// The words a call is at most ([`words`]).
pub(super) const WORDS: usize = 2 + 2 * NAMED;

/// In the second word: a wait for every target.
pub(super) const EVERY: u64 = 1;

/// A call of the title's enhanced barriers as it is written down and done
/// ([`super::barrier_groups_words`]; a list whose calls are only written
/// down keeps no pointer of the title's): the group count; then, with the
/// switch on ([`bits`]), [`EVERY`] or 0 and a texture and its host state
/// (with [`DRAWN`] and [`PART`]) for each the call moves. How many words:
/// one with the switch off, as before it was there.
///
/// # Safety
/// `groups` is null or the title's `count` groups, each with its barriers.
pub(super) unsafe fn words(count: u32, groups: *const u8) -> ([u64; WORDS], usize) {
    let mut w = [0u64; WORDS];
    let mut len = 1;
    w[0] = u64::from(count);
    let bits = if count > 0 { bits() } else { 0 };
    if bits != 0 {
        len = 2;
        let waits = bits & WAITS != 0;
        // (A call that names more textures than fit: the rest are not moved, and every target
        // is waited for instead, where that is on.)
        let mut left_out = false;
        // SAFETY: the caller's.
        let every = unsafe {
            asked(count, groups, bits & MOVES != 0, |resource, state| {
                if len + 2 <= WORDS {
                    // (What was drawn is only waited for with that part on.)
                    let state = if waits { state } else { state & !DRAWN };
                    (w[len], w[len + 1]) = (resource as u64, u64::from(state));
                    len += 2;
                } else {
                    left_out = true;
                }
            })
        };
        if left_out {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    "a barrier call of the title's leaves more than {NAMED} textures to be read: the others are not \
                     moved to that state (LEONIDA_TARGET_BARRIERS; with its 2, every target is waited for instead)"
                );
            });
        }
        w[1] = if waits && (every || left_out) { EVERY } else { 0 };
    }
    (w, len)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// `D3D12_BARRIER_SYNC` words: no work, the work a draw does, that of its colour targets,
    /// of its depth target, of every shader, of a copy. And unordered access.
    const SYNC_NONE: u32 = d3d::D3D12_BARRIER_SYNC_NONE.0 as u32;
    const SYNC_DRAW: u32 = d3d::D3D12_BARRIER_SYNC_DRAW.0 as u32;
    const SYNC_RENDER_TARGET: u32 = d3d::D3D12_BARRIER_SYNC_RENDER_TARGET.0 as u32;
    const SYNC_DEPTH: u32 = d3d::D3D12_BARRIER_SYNC_DEPTH_STENCIL.0 as u32;
    const SYNC_ALL_SHADING: u32 = d3d::D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32;
    const SYNC_COPY: u32 = d3d::D3D12_BARRIER_SYNC_COPY.0 as u32;
    const UNORDERED: u32 = d3d::D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32;
    /// `D3D12_BARRIER_LAYOUT` words: a colour target, unordered access, a depth target, a
    /// shader resource, a copy's source and its destination.
    const TARGET_LAYOUT: u32 = layout(d3d::D3D12_BARRIER_LAYOUT_RENDER_TARGET);
    const UNORDERED_LAYOUT: u32 = layout(d3d::D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    const DEPTH_LAYOUT: u32 = layout(d3d::D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE);
    const SHADER_LAYOUT: u32 = layout(d3d::D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    const COPY_SOURCE_LAYOUT: u32 = layout(d3d::D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    const COPY_DEST_LAYOUT: u32 = layout(d3d::D3D12_BARRIER_LAYOUT_COPY_DEST);
    /// The host states of a colour and of a depth target that is drawn into.
    pub(in crate::list) const TARGET: u32 = d3d::D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32;
    const DEPTH_TARGET: u32 = d3d::D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32;

    fn b(sync_before: u32, sync_after: u32, access_before: u32, access_after: u32) -> Global {
        Global { sync_before, sync_after, access_before, access_after }
    }

    /// A texture barrier with these words on all of `resource`, from one layout to the other.
    fn texture(global: Global, layouts: [u32; 2], resource: This) -> Texture {
        Texture {
            global,
            layout_before: layouts[0],
            layout_after: layouts[1],
            resource,
            first_level: u32::MAX,
            _range: [0; 5],
            flags: 0,
            _pad: 0,
        }
    }

    /// [`texture`] from a colour target that was drawn into to shader reads.
    fn drawn(resource: This) -> Texture {
        let words = b(SYNC_RENDER_TARGET, SYNC_ALL_SHADING, RENDER_TARGET, SHADER_RESOURCE);
        texture(words, [TARGET_LAYOUT, SHADER_LAYOUT], resource)
    }

    /// A test's choice of the switch's bits on its thread, until it is dropped.
    pub(in crate::list) struct Bits(Option<u8>);

    impl Bits {
        pub(in crate::list) fn set(bits: u8) -> Self {
            Self(TEST_BITS.replace(Some(bits)))
        }
    }

    impl Drop for Bits {
        fn drop(&mut self) {
            TEST_BITS.set(self.0);
        }
    }

    /// The card, for a test that records into the host list of a title list: not without
    /// one, nor where a title list has none (`LEONIDA_THIN=1`).
    pub(in crate::list) fn card() -> Option<&'static crate::host::Host> {
        crate::host::host().filter(|_| !crate::list::thin::on())
    }

    /// A title list of its own allocator, open: the allocator and the list.
    pub(in crate::list) fn title_list() -> (This, This) {
        use crate::list::{ALLOCATOR_IIDS, LIST_IIDS, create_allocator, create_list};
        let null = std::ptr::null();
        let (mut allocator, mut list) = (null, null);
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), 0);
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), 0);
        (allocator, list)
    }

    /// A title texture of 64 by 64 texels the host can draw into, of `levels` mip levels: a
    /// colour target, or with `depth` a depth one.
    pub(in crate::list) fn title_target(depth: bool, levels: u32) -> This {
        // R8G8B8A8_UNORM (28) that allows render targets (flag 1), or R32_TYPELESS (39) that
        // allows depth (flag 2).
        let (format, flags) = if depth { (39, 2) } else { (28, 1) };
        title_texture(format, flags, levels, 1)
    }

    /// A title texture of 64 by 64 texels, `levels` mip levels and `samples` samples a texel,
    /// of DXGI format `format` with the resource flags `flags`.
    fn title_texture(format: u32, flags: u32, levels: u32, samples: u32) -> This {
        #[repr(C, align(8))]
        struct Words([u32; 14]);
        // The words of its description: a 2D texture.
        let words = Words([3, 0, 0, 0, 64, 0, 64, 1 | levels << 16, format, samples, 0, 0x105, flags, 0]);
        let layout = std::alloc::Layout::from_size_align(1 << 20, 65536).unwrap();
        // SAFETY: memory that stands for the title's, kept as long as the process.
        let address = unsafe { std::alloc::alloc_zeroed(layout) } as u64;
        let iid = crate::object::guid(0x696442be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]);
        let mut out: This = std::ptr::null();
        let hr = crate::resource::create_at_address(
            std::ptr::null(),
            address,
            words.0.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(hr, 0, "a title texture");
        out
    }

    /// One group with the one texture barrier `barrier`, as the title passes them: the
    /// group's words, and the barrier's they point to.
    fn one(barrier: Texture) -> Box<([u64; 2], [u64; 8])> {
        // SAFETY: plain words of the same size (the barrier has no byte that is not a field's).
        let mut both = Box::new(([0u64; 2], unsafe { std::mem::transmute::<Texture, [u64; 8]>(barrier) }));
        let group = Group { kind: 1, count: 1, barriers: both.1.as_ptr().cast() };
        // SAFETY: as above.
        both.0 = unsafe { std::mem::transmute::<Group, [u64; 2]>(group) };
        both
    }

    /// [`one`] from a colour target that was drawn into to shader reads.
    pub(in crate::list) fn drawn_then_read(resource: This) -> Box<([u64; 2], [u64; 8])> {
        one(drawn(resource))
    }

    /// One group with `count` texture barriers as [`drawn_then_read`]'s, each on `resource`:
    /// the group's words, and the barriers' they point to.
    pub(in crate::list) fn many_drawn_then_read(resource: This, count: usize) -> ([u64; 2], Vec<[u64; 8]>) {
        // SAFETY: plain words of the same size (the barrier has no byte that is not a field's).
        let barriers = vec![unsafe { std::mem::transmute::<Texture, [u64; 8]>(drawn(resource)) }; count];
        let group = Group { kind: 1, count: count as u32, barriers: barriers.as_ptr().cast() };
        // SAFETY: as above.
        (unsafe { std::mem::transmute::<Group, [u64; 2]>(group) }, barriers)
    }

    /// The title's call with one group (of [`one`]) on `list`.
    fn call(list: This, groups: &([u64; 2], [u64; 8])) {
        crate::list::barrier_groups(list, 1, groups.0.as_ptr().cast());
    }

    /// Moves `resource` to host state `to` in `list` as `ensure_state` does (the barrier is
    /// recorded, so the list stays true): the state it left, if that was another.
    pub(in crate::list) fn left(list: &crate::host::HostList, resource: This, to: u32) -> Option<u32> {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
        let (texture, before) = list.transition(resource, to)?;
        let barrier = crate::host::transition(texture, State(before as i32), State(to as i32));
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        Some(before)
    }

    /// Closes title lists and runs what they recorded in one submission, each behind what
    /// its first uses ask of the textures it names (the submission's own doing): the card
    /// took all of it (and the debug layer, where there is one in a diagnostics build with
    /// `LEONIDA_D3D12_DEBUG=1`, had nothing against it). Then the lists are reset, to record
    /// again.
    pub(in crate::list) fn run(host: &crate::host::Host, lists: &[(This, This)]) {
        use crate::object::slot;
        for &(_, list) in lists {
            assert_eq!(slot::<extern "system" fn(This) -> i32>(list, 0x48)(list), 0);
        }
        let host_list = |&(_, list): &(This, This)| crate::list::host_list(list).expect("a host list");
        let recorded: Vec<_> = lists.iter().map(host_list).collect();
        host.execute(&recorded);
        // SAFETY: a plain query.
        unsafe { host.device.GetDeviceRemovedReason() }.expect("the card ran what the lists recorded");
        assert_eq!(host.log_messages(), None);
        for &(allocator, list) in lists {
            assert_eq!(crate::list::reset(list, allocator, std::ptr::null()), 0);
        }
    }

    /// Lets a title list and its allocator go.
    pub(in crate::list) fn release((allocator, list): (This, This)) {
        for object in [list, allocator] {
            assert_eq!(crate::object::slot::<extern "system" fn(This) -> u32>(object, 0x10)(object), 0);
        }
    }

    /// What [`asked`] says of `groups` with the textures moved: those it names with their
    /// state words, and whether every target is waited for.
    fn of(groups: &[Group]) -> (Vec<(usize, u32)>, bool) {
        let mut named = Vec::new();
        // SAFETY: groups of this test, each with its barriers.
        let every =
            unsafe { asked(groups.len() as u32, groups.as_ptr().cast(), true, |r, s| named.push((r as usize, s))) };
        (named, every)
    }

    /// What the switch's value asks for: nothing where it is not set or is no number, else
    /// the two low bits of its number.
    #[test]
    fn the_switch_is_off_unless_it_is_a_number() {
        let of = |value: &str| bits_of(Some(std::ffi::OsStr::new(value)));
        assert_eq!(bits_of(None), 0);
        assert_eq!([of("0"), of("1"), of("2"), of("3"), of(" 3 "), of("7")], [0, MOVES, WAITS, 3, 3, 3]);
        assert_eq!([of(""), of("yes"), of("off"), of("-1"), of("4")], [0; 5]);
    }

    /// Behind draws into it (or a copy into it, or nothing among these lists) and before
    /// shader reads: the state its readers need, with the other reads the barrier names
    /// beside it; a copy's source behind draws. Where the barrier names no access after it,
    /// by the layout it leaves the texture in.
    #[test]
    fn a_barrier_that_leaves_a_texture_to_be_read_names_its_read_state() {
        let (draw, depth, shade) = (SYNC_RENDER_TARGET, SYNC_DEPTH, SYNC_ALL_SHADING);
        let layouts = [TARGET_LAYOUT, SHADER_LAYOUT];
        let depths = [DEPTH_LAYOUT, DEPTH_READ_LAYOUT];
        let of = |words: Global, layouts: [u32; 2]| read_state(&texture(words, layouts, 0x1000 as This));
        let read = Some(HOST_SHADER_RESOURCE);
        let depth_read = Some(HOST_DEPTH_READ | HOST_SHADER_RESOURCE);
        assert_eq!(of(b(draw, shade, RENDER_TARGET, SHADER_RESOURCE), layouts), read);
        assert_eq!(of(b(depth, shade, DEPTH_WRITE, SHADER_RESOURCE), [DEPTH_LAYOUT, SHADER_LAYOUT]), read);
        assert_eq!(of(b(depth, depth | shade, DEPTH_WRITE, SHADER_RESOURCE | DEPTH_READ), depths), depth_read);
        let both = b(depth, depth | shade, DEPTH_WRITE | DEPTH_READ, SHADER_RESOURCE | DEPTH_READ);
        assert_eq!(of(both, depths), depth_read);
        assert_eq!(
            of(b(draw, shade | SYNC_COPY, RENDER_TARGET, SHADER_RESOURCE | COPY_SOURCE | RESOLVE_SOURCE), layouts),
            Some(HOST_SHADER_RESOURCE | HOST_COPY_SOURCE | HOST_RESOLVE_SOURCE)
        );
        let copy = [TARGET_LAYOUT, COPY_SOURCE_LAYOUT];
        assert_eq!(of(b(draw, SYNC_COPY, RENDER_TARGET, COPY_SOURCE), copy), Some(HOST_COPY_SOURCE));
        assert_eq!(of(b(SYNC_COPY, shade, COPY_DEST, SHADER_RESOURCE), [COPY_DEST_LAYOUT, SHADER_LAYOUT]), read);
        // The second half of a split barrier is the barrier.
        assert_eq!(of(b(SYNC_SPLIT, shade, RENDER_TARGET, SHADER_RESOURCE), layouts), read);
        // The texture's first use among the lists run together: no access before.
        assert_eq!(of(b(SYNC_NONE, shade, NO_ACCESS, SHADER_RESOURCE), layouts), read);
        assert_eq!(of(b(SYNC_NONE, shade, NO_ACCESS, SHADER_RESOURCE), [UNORDERED_LAYOUT, SHADER_LAYOUT]), read);
        // (By the access it names, also where it says that no work comes before.)
        assert_eq!(of(b(SYNC_NONE, shade, RENDER_TARGET, SHADER_RESOURCE), layouts), read);
        // Its last: no access after, and the layout says what it is left for.
        assert_eq!(of(b(draw, SYNC_NONE, RENDER_TARGET, NO_ACCESS), layouts), read);
        assert_eq!(of(b(SYNC_NONE, SYNC_NONE, NO_ACCESS, NO_ACCESS), layouts), read);
        assert_eq!(of(b(depth, SYNC_NONE, DEPTH_WRITE, NO_ACCESS), depths), depth_read);
        let any = Some(HOST_SHADER_RESOURCE | HOST_COPY_SOURCE);
        for generic in READ_LAYOUTS {
            assert_eq!(of(b(draw, SYNC_NONE, RENDER_TARGET, NO_ACCESS), [TARGET_LAYOUT, generic]), any);
        }
        for (common, queue) in COMMON_LAYOUTS.into_iter().zip(SHADER_LAYOUTS) {
            // Any access after draws: shaders and copies may read it. After nothing: no move.
            assert_eq!(of(b(draw, shade, RENDER_TARGET, COMMON), [TARGET_LAYOUT, common]), any);
            assert_eq!(of(b(SYNC_NONE, shade, NO_ACCESS, COMMON), [UNDEFINED_LAYOUT, common]), None);
            assert_eq!(of(b(draw, SYNC_NONE, RENDER_TARGET, NO_ACCESS), [TARGET_LAYOUT, queue]), read);
        }
        for copy in COPY_LAYOUTS {
            assert_eq!(of(b(draw, SYNC_NONE, RENDER_TARGET, NO_ACCESS), [TARGET_LAYOUT, copy]), Some(HOST_COPY_SOURCE));
            assert_eq!(of(b(SYNC_COPY, SYNC_NONE, COPY_DEST, NO_ACCESS), [COPY_DEST_LAYOUT, copy]), None);
        }
    }

    /// Nothing else is a move: not back to a target, not to or from unordered access, not
    /// from any access (which may be unordered access) or from reads, also where the barrier
    /// says that no work comes before or after it; not the half of a split barrier that only
    /// begins, not a texture let go into a layout that is written, or with nothing kept.
    #[test]
    fn a_barrier_that_leaves_a_texture_to_be_written_names_no_state() {
        let (draw, depth, shade) = (SYNC_RENDER_TARGET, SYNC_DEPTH, SYNC_ALL_SHADING);
        let layouts = [TARGET_LAYOUT, SHADER_LAYOUT];
        for (words, layouts) in [
            (b(shade, draw, SHADER_RESOURCE, RENDER_TARGET), [SHADER_LAYOUT, TARGET_LAYOUT]),
            (b(SYNC_NONE, draw, NO_ACCESS, RENDER_TARGET), [UNDEFINED_LAYOUT, TARGET_LAYOUT]),
            (b(draw, shade, RENDER_TARGET, UNORDERED), [TARGET_LAYOUT, UNORDERED_LAYOUT]),
            (b(shade, shade, UNORDERED, SHADER_RESOURCE), [UNORDERED_LAYOUT, SHADER_LAYOUT]),
            (b(shade, SYNC_NONE, UNORDERED, NO_ACCESS), [UNORDERED_LAYOUT, SHADER_LAYOUT]),
            (b(shade, shade, COMMON, SHADER_RESOURCE), [0, SHADER_LAYOUT]),
            (b(shade, shade, COMMON, SHADER_RESOURCE), [UNORDERED_LAYOUT, SHADER_LAYOUT]),
            (b(draw | shade, shade, RENDER_TARGET | UNORDERED, SHADER_RESOURCE), layouts),
            (b(shade, SYNC_COPY, SHADER_RESOURCE, COPY_SOURCE), [SHADER_LAYOUT, COPY_SOURCE_LAYOUT]),
            (b(SYNC_COPY, SYNC_COPY, COPY_DEST, COPY_SOURCE), [COPY_DEST_LAYOUT, COPY_SOURCE_LAYOUT]),
            (b(draw, SYNC_SPLIT, RENDER_TARGET, SHADER_RESOURCE), layouts),
            (b(draw, shade, RENDER_TARGET, SHADER_RESOURCE | UNORDERED), layouts),
            (b(depth, depth, DEPTH_WRITE, DEPTH_READ), [DEPTH_LAYOUT, DEPTH_READ_LAYOUT]),
            (b(draw, SYNC_NONE, RENDER_TARGET, NO_ACCESS), [TARGET_LAYOUT, TARGET_LAYOUT]),
            (b(depth, SYNC_NONE, DEPTH_WRITE, NO_ACCESS), [DEPTH_LAYOUT, UNDEFINED_LAYOUT]),
            (b(draw, SYNC_NONE, RENDER_TARGET, NO_ACCESS), [TARGET_LAYOUT, UNORDERED_LAYOUT]),
            (b(SYNC_NONE, shade, COMMON, SHADER_RESOURCE), layouts),
            (b(SYNC_NONE, shade, UNORDERED, SHADER_RESOURCE), [UNORDERED_LAYOUT, SHADER_LAYOUT]),
            (b(draw, SYNC_NONE, RENDER_TARGET, UNORDERED), layouts),
        ] {
            let barrier = texture(words, layouts, 0x1000 as This);
            let (before, after) = (words.access_before, words.access_after);
            assert_eq!(read_state(&barrier), None, "{before:#x} to {after:#x}, {layouts:?}");
        }
    }

    /// A barrier behind draws waits for them, whatever follows, also as the memory's last use;
    /// one behind other writes does not. One on all memory also behind any access, and before
    /// reads with nothing of these lists before it.
    #[test]
    fn a_barrier_behind_target_writes_waits_for_them() {
        let (draw, depth, shade) = (SYNC_DRAW, SYNC_DEPTH, SYNC_ALL_SHADING);
        for all in [false, true] {
            assert!(b(draw, shade, RENDER_TARGET, SHADER_RESOURCE).waits(all));
            assert!(b(depth, shade, DEPTH_WRITE | DEPTH_READ, UNORDERED).waits(all));
            assert!(b(SYNC_SPLIT, shade, RENDER_TARGET, SHADER_RESOURCE).waits(all));
            assert!(b(draw, SYNC_NONE, RENDER_TARGET, NO_ACCESS).waits(all));
            assert!(!b(draw, SYNC_SPLIT, RENDER_TARGET, SHADER_RESOURCE).waits(all));
            assert!(!b(shade, shade, UNORDERED, SHADER_RESOURCE).waits(all));
            assert!(!b(shade, draw, SHADER_RESOURCE, RENDER_TARGET).waits(all));
            assert!(!b(SYNC_NONE, draw, NO_ACCESS, RENDER_TARGET).waits(all));
            assert!(!b(SYNC_NONE, SYNC_NONE, NO_ACCESS, NO_ACCESS).waits(all));
            assert_eq!(b(shade, shade, COMMON, SHADER_RESOURCE).waits(all), all);
            assert_eq!(b(0x1, 0x1, COMMON, COMMON).waits(all), all);
            assert_eq!(b(SYNC_NONE, shade, NO_ACCESS, SHADER_RESOURCE).waits(all), all);
            assert_eq!(b(SYNC_NONE, shade, NO_ACCESS, COMMON).waits(all), all);
            // (By the access it names, also where it says that no work comes before.)
            assert_eq!(b(SYNC_NONE, shade, COMMON, SHADER_RESOURCE).waits(all), all);
            assert!(!b(SYNC_NONE, shade, UNORDERED, SHADER_RESOURCE).waits(all));
        }
    }

    /// A call's groups: a named texture is moved, one that names none and a global barrier
    /// wait for every target, buffer barriers and barriers behind other writes ask nothing.
    #[test]
    fn a_calls_groups_say_what_moves_and_what_waits() {
        let (draw, depth, shade) = (SYNC_RENDER_TARGET, SYNC_DEPTH, SYNC_ALL_SHADING);
        let (colour, shadows) = (0x1000 as This, 0x2000 as This);
        let first = b(SYNC_NONE, shade, NO_ACCESS, SHADER_RESOURCE);
        let depth_read = b(depth, depth | shade, DEPTH_WRITE, SHADER_RESOURCE | DEPTH_READ);
        let mut named = [
            drawn(colour),
            // One slice of several, drawn into.
            texture(depth_read, [DEPTH_LAYOUT, DEPTH_READ_LAYOUT], shadows),
            // Back to a target: left to the draw that writes it.
            texture(b(shade, draw, SHADER_RESOURCE, RENDER_TARGET), [SHADER_LAYOUT, TARGET_LAYOUT], colour),
            // Its first use among these lists: moved, and not drawn into by them.
            texture(first, [TARGET_LAYOUT, SHADER_LAYOUT], colour),
        ];
        (named[1].first_level, named[1]._range) = (0, [1, 2, 1, 0, 1]);
        let group = |kind: u32, count: usize, barriers: *const u8| Group { kind, count: count as u32, barriers };
        let moves = [group(1, named.len(), named.as_ptr().cast())];
        let read = HOST_SHADER_RESOURCE;
        assert_eq!(
            of(&moves),
            (vec![(0x1000, read | DRAWN), (0x2000, HOST_DEPTH_READ | read | DRAWN | PART), (0x1000, read)], false)
        );
        // With the textures not moved (the switch's other bit alone) those drawn into wait.
        // SAFETY: groups of this test, each with its barriers.
        assert!(unsafe { asked(1, moves.as_ptr().cast(), false, |_, _| unreachable!()) });

        // The retail title's kind: a texture barrier with no resource.
        let none = [drawn(std::ptr::null()), texture(first, [TARGET_LAYOUT, SHADER_LAYOUT], std::ptr::null())];
        assert_eq!(of(&[group(1, 1, none.as_ptr().cast())]), (vec![], true));
        assert_eq!(of(&[group(1, 1, none[1..].as_ptr().cast())]), (vec![], true), "what the lists before drew");
        // A named one that moves nothing (to unordered access) waits too.
        let unordered = [texture(b(draw, shade, RENDER_TARGET, UNORDERED), [TARGET_LAYOUT, UNORDERED_LAYOUT], colour)];
        assert_eq!(of(&[group(1, 1, unordered.as_ptr().cast())]), (vec![], true));
        let globals = [b(shade, shade, UNORDERED, SHADER_RESOURCE), b(depth, shade, DEPTH_WRITE, SHADER_RESOURCE)];
        assert_eq!(of(&[group(0, 1, globals.as_ptr().cast())]), (vec![], false));
        assert_eq!(of(&[group(0, 2, globals.as_ptr().cast())]), (vec![], true));
        // Behind any access: a wait where the barrier is for all memory, nothing for one texture.
        let any = b(shade, shade, COMMON, SHADER_RESOURCE);
        let any = [texture(any, [0, SHADER_LAYOUT], std::ptr::null()), texture(any, [0, SHADER_LAYOUT], colour)];
        assert_eq!(of(&[group(1, 1, any.as_ptr().cast())]), (vec![], true));
        assert_eq!(of(&[group(1, 1, any[1..].as_ptr().cast())]), (vec![], false));
        assert_eq!(of(&[group(0, 1, any.as_ptr().cast())]), (vec![], true), "the words of a global barrier");
        // A texture taken up with nothing in it to keep: nothing to wait for.
        let mut fresh = [texture(first, [UNDEFINED_LAYOUT, UNORDERED_LAYOUT], std::ptr::null()); 2];
        (fresh[0].global.access_after, fresh[1].layout_before, fresh[1].flags) = (COMMON, TARGET_LAYOUT, DISCARD);
        assert_eq!(of(&[group(1, 2, fresh.as_ptr().cast())]), (vec![], false));

        // Buffer barriers (40 bytes each: not read), an unknown kind, a group with no barriers.
        let buffers = [0u8; 80];
        let others = [group(2, 2, buffers.as_ptr()), group(7, 1, buffers.as_ptr()), group(1, 3, std::ptr::null())];
        assert_eq!(of(&others), (vec![], false));
        // SAFETY: no groups at all.
        assert!(!unsafe { asked(3, std::ptr::null(), true, |_, _| unreachable!()) });
    }

    /// The words of a call: its group count alone with the switch off, as before it was
    /// there; the textures it moves with that part on, marked as drawn into where the other
    /// part may have to wait for them; and a wait for every target where a texture did not fit.
    #[test]
    fn a_call_is_written_down_as_its_moves_and_its_wait() {
        let many: Vec<Texture> = (1..=NAMED + 1).map(|i| drawn((i * 0x100) as This)).collect();
        // (Textures the lists before these drew into: their first use among these.)
        let first = b(SYNC_NONE, SYNC_ALL_SHADING, NO_ACCESS, SHADER_RESOURCE);
        let firsts = vec![texture(first, [TARGET_LAYOUT, SHADER_LAYOUT], 0x100 as This); NAMED + 1];
        let read = u64::from(HOST_SHADER_RESOURCE);
        let marked = read | u64::from(DRAWN);
        let of = |bits: u8, barriers: &[Texture]| {
            let _bits = Bits::set(bits);
            let group = [Group { kind: 1, count: barriers.len() as u32, barriers: barriers.as_ptr().cast() }];
            // SAFETY: a group of this test, with its barriers.
            let (w, len) = unsafe { words(1, group.as_ptr().cast()) };
            w[..len].to_vec()
        };
        assert_eq!(of(0, &many[..2]), [1]);
        assert_eq!(of(MOVES, &many[..2]), [1, 0, 0x100, read, 0x200, read]);
        assert_eq!(of(WAITS, &many[..2]), [1, EVERY], "not moved: waited for");
        assert_eq!(of(MOVES | WAITS, &many[..2]), [1, 0, 0x100, marked, 0x200, marked]);
        let full = of(MOVES | WAITS, &many[..NAMED]);
        assert_eq!((full.len(), full[1]), (WORDS, 0), "all of them fit");
        let over = of(MOVES | WAITS, &many);
        assert_eq!((over.len(), over[1], over[WORDS - 2]), (WORDS, EVERY, (NAMED * 0x100) as u64));
        assert_eq!(of(MOVES, &many)[1], 0, "no wait with that part off");
        assert_eq!(of(MOVES | WAITS, &firsts[..NAMED])[..4], [1, 0, 0x100, read], "not drawn into by these lists");
        assert_eq!(of(MOVES | WAITS, &firsts)[1], EVERY, "what the lists before drew into the one left out");
        let _bits = Bits::set(MOVES | WAITS);
        // SAFETY: no groups.
        let (w, len) = unsafe { words(0, std::ptr::null()) };
        assert_eq!(w[..len], [0]);
    }

    /// Through the list's own method, on the card: a texture the list drew into, which a
    /// barrier of the title's then names, is in the state its readers need (the next draw
    /// into it moves it back, as for any target); a depth texture too, still readable as depth.
    /// Without that part of the switch they stay targets, as before, and with the other part
    /// alone what was drawn is waited for instead. What was recorded runs.
    #[test]
    fn a_named_barrier_moves_the_texture_the_list_drew_into() {
        let Some(host) = card() else {
            return; // no host GPU here
        };
        for bits in [0, MOVES, WAITS, MOVES | WAITS] {
            let _bits = Bits::set(bits);
            let moved = bits & MOVES != 0;
            let title = title_list();
            let (colour, depth) = (title_target(false, 1), title_target(true, 1));
            let host_list = crate::list::host_list(title.1).expect("a host list");
            // As a draw does for its targets (`State::prepare_for`).
            crate::list::ensure_state(host_list, colour, TARGET);
            crate::list::ensure_state(host_list, depth, DEPTH_TARGET);
            let waits = TEST_WAITS.get();
            let depth_read = b(SYNC_DEPTH, SYNC_DEPTH | SYNC_ALL_SHADING, DEPTH_WRITE, SHADER_RESOURCE | DEPTH_READ);
            call(title.1, &drawn_then_read(colour));
            call(title.1, &one(texture(depth_read, [DEPTH_LAYOUT, DEPTH_READ_LAYOUT], depth)));
            // (With the waits alone the first of the two barriers finds the list's first wait due.)
            let all = u32::from(bits == WAITS);
            let recorded = TEST_WAITS.get();
            assert_eq!([recorded[0] - waits[0], recorded[1] - waits[1]], [all, 2 - all], "bits {bits}");
            assert_eq!(left(host_list, colour, TARGET), moved.then_some(HOST_SHADER_RESOURCE), "bits {bits}");
            assert_eq!(
                left(host_list, depth, DEPTH_TARGET),
                moved.then_some(HOST_DEPTH_READ | HOST_SHADER_RESOURCE),
                "bits {bits}"
            );
            run(host, &[title]);
            release(title);
        }
    }

    /// A barrier on one level of a texture that has several moves nothing (a host texture has
    /// one state, and the draw into its next level would move all of it back): what was drawn
    /// is waited for instead. So for the depth of a texture that has stencil beside it. On the
    /// one level of a texture that has no other it is a move.
    #[test]
    fn a_barrier_on_a_part_of_a_texture_moves_it_only_if_that_is_all_of_it() {
        let Some(host) = card() else {
            return; // no host GPU here
        };
        let _bits = Bits::set(MOVES | WAITS);
        let title = title_list();
        let (chain, single) = (title_target(false, 3), title_target(false, 1));
        // R24G8_TYPELESS (44) that allows depth (flag 2): two planes.
        let stencil = title_texture(44, 2, 1, 1);
        let host_list = crate::list::host_list(title.1).expect("a host list");
        for target in [chain, single] {
            crate::list::ensure_state(host_list, target, TARGET);
        }
        crate::list::ensure_state(host_list, stencil, DEPTH_TARGET);
        let made = crate::resource::made_copy(stencil).expect("the host's texture of it");
        // SAFETY: a plain query.
        let format = unsafe { made.texture.GetDesc() }.Format.0;
        assert!(matches!(format, 19..=22 | 44..=47), "a format of two planes: {format}");
        let depth_read = b(SYNC_DEPTH, SYNC_DEPTH | SYNC_ALL_SHADING, DEPTH_WRITE, SHADER_RESOURCE | DEPTH_READ);
        let depth_read = texture(depth_read, [DEPTH_LAYOUT, DEPTH_READ_LAYOUT], stencil);
        let waits = TEST_WAITS.get();
        let queries_before = crate::list::ONE_SUBRESOURCE_QUERIES.with(std::cell::Cell::get);
        // The first level, slice and plane of each.
        for mut part in [drawn(single), depth_read, drawn(chain)] {
            (part.first_level, part._range) = (0, [1, 0, 1, 0, 1]);
            call(title.1, &one(part));
        }
        let queries_first = crate::list::ONE_SUBRESOURCE_QUERIES.with(std::cell::Cell::get);
        assert_eq!(queries_first - queries_before, 3, "each host texture queried at most once");
        let recorded = TEST_WAITS.get();
        // (One wait for what was drawn: nothing was, between the two that ask for it.)
        assert_eq!([recorded[0] - waits[0], recorded[1] - waits[1]], [1, 2], "the one moved, the others waited for");
        assert_eq!(left(host_list, single, TARGET), Some(HOST_SHADER_RESOURCE));
        assert_eq!(left(host_list, chain, TARGET), None, "still a target");
        assert_eq!(left(host_list, stencil, DEPTH_TARGET), None, "still a target");
        // Repeated partial barriers hit the per-texture cache without querying the device again.
        for mut part in [drawn(single), depth_read, drawn(chain)] {
            (part.first_level, part._range) = (0, [1, 0, 1, 0, 1]);
            call(title.1, &one(part));
        }
        assert_eq!(
            crate::list::ONE_SUBRESOURCE_QUERIES.with(std::cell::Cell::get),
            queries_first,
            "second partial-barrier pass must hit the per-texture cache"
        );
        assert_eq!(left(host_list, single, TARGET), Some(HOST_SHADER_RESOURCE));
        // All of it: a move.
        call(title.1, &one(depth_read));
        assert_eq!(left(host_list, stencil, DEPTH_TARGET), Some(HOST_DEPTH_READ | HOST_SHADER_RESOURCE));
        run(host, &[title]);
        release(title);
    }

    /// A texture one list drew into, named by the first barrier of the next as it is where
    /// the lists are not run together (no work and no access before, only its layouts): the
    /// second list has it in the state its readers need from its start, and the first use
    /// of it there is brought about before the list runs; also where both are submitted at
    /// once.
    #[test]
    fn a_texture_another_list_drew_into_is_moved_at_its_first_barrier() {
        let Some(host) = card() else {
            return; // no host GPU here
        };
        for (bits, together) in [(0, false), (MOVES, false), (MOVES, true)] {
            let _bits = Bits::set(bits);
            let (drawing, reading) = (title_list(), title_list());
            let colour = title_target(false, 1);
            let host_list = |title: (This, This)| crate::list::host_list(title.1).expect("a host list");
            // The first list draws into it (`State::prepare_for`).
            crate::list::ensure_state(host_list(drawing), colour, TARGET);
            if !together {
                run(host, &[drawing]);
            }
            // The second names it before anything else.
            let first = b(SYNC_NONE, SYNC_ALL_SHADING, NO_ACCESS, SHADER_RESOURCE);
            call(reading.1, &one(texture(first, [TARGET_LAYOUT, SHADER_LAYOUT], colour)));
            // (Its next draw into it finds it read, and moves it back; without the move the
            // draw is the list's first use of it, and records nothing.)
            let read = (bits != 0).then_some(HOST_SHADER_RESOURCE);
            assert_eq!(left(host_list(reading), colour, TARGET), read, "bits {bits}, together {together}");
            if together {
                run(host, &[drawing, reading]);
            } else {
                run(host, &[reading]);
            }
            release(drawing);
            release(reading);
        }
    }

    /// A barrier that names no texture (the retail title's kind) after the list drew: a wait
    /// for everything is recorded in place of the one for shader writes, once; again only
    /// after the list drew, cleared or resolved into a target again. A texture drawn into
    /// that the host has no copy of waits the same way, one only taken up does not. Without
    /// that part of the switch there is the wait for shader writes each time, as before.
    #[test]
    fn a_barrier_that_names_no_texture_waits_for_what_was_drawn() {
        let Some(host) = card() else {
            return; // no host GPU here
        };
        for bits in [0, MOVES, WAITS, MOVES | WAITS] {
            let _bits = Bits::set(bits);
            let on = u32::from(bits & WAITS != 0);
            let title = title_list();
            let list = title.1;
            let none = drawn_then_read(std::ptr::null());
            let waits = TEST_WAITS.get();
            let mut calls = 0;
            let mut all = |groups: &([u64; 2], [u64; 8])| {
                call(list, groups);
                calls += 1;
                let now = TEST_WAITS.get();
                assert_eq!(now[0] - waits[0] + now[1] - waits[1], calls, "one wait or the other for each call");
                now[0] - waits[0]
            };
            // What ran before this list is not known to it: its first is recorded.
            assert_eq!(all(&none), on, "bits {bits}");
            assert_eq!(all(&none), on, "nothing drawn since");
            crate::list::with_state(list, |_, state| state.targets_written());
            assert_eq!(all(&none), 2 * on, "drawn into a target since");
            // A texture no host use has made a copy of: nothing of that name to move.
            let unused = title_target(false, 1);
            assert_eq!(all(&drawn_then_read(unused)), 2 * on, "nothing drawn since");
            crate::list::with_state(list, |_, state| state.targets_written());
            let first = b(SYNC_NONE, SYNC_ALL_SHADING, NO_ACCESS, SHADER_RESOURCE);
            let taken_up = one(texture(first, [TARGET_LAYOUT, SHADER_LAYOUT], unused));
            // (With the moves it would be moved if the host had it; a barrier on one texture
            // with nothing of these lists before it asks for no wait.)
            assert_eq!(all(&taken_up), 2 * on, "bits {bits}: only taken up");
            assert_eq!(all(&drawn_then_read(unused)), 3 * on, "bits {bits}: drawn into");
            assert!(crate::resource::made_copy(unused).is_none(), "and none is made for a barrier");
            run(host, &[title]);
            release(title);
        }
    }

    /// What the title's own clears write is waited for as what its draws write: a clear of a
    /// colour target and one of a depth target, through the list's methods, each make the
    /// next barrier that names no texture, and the next pipeline sync, a wait for everything.
    #[test]
    fn a_clear_into_a_target_is_waited_for_as_a_draw_is() {
        let Some(host) = card() else {
            return; // no host GPU here
        };
        let _bits = Bits::set(WAITS);
        let title = title_list();
        let list = title.1;
        let (colour, depth) = (title_target(false, 1), title_target(true, 1));
        // The title's views of them, a slot of descriptor memory each; the depth view as
        // D32_FLOAT (40) of the 2D texture (3), which is without a format of its own.
        let slots = Box::new([[0u64; 16]; 2]);
        let (colour_view, depth_view) = (slots[0].as_ptr() as u64, slots[1].as_ptr() as u64);
        crate::descriptor::create_rtv(std::ptr::null(), colour, std::ptr::null(), colour_view);
        crate::descriptor::create_dsv(std::ptr::null(), depth, &[40, 3, 0, 0, 0, 0], depth_view);
        let none = drawn_then_read(std::ptr::null());
        let waits = TEST_WAITS.get();
        let all = || TEST_WAITS.get()[0] - waits[0];
        call(list, &none);
        call(list, &none);
        assert_eq!(all(), 1, "the list's first, and nothing drawn since");
        crate::list::clear_rtv(list, colour_view, &[0.0, 0.5, 1.0, 1.0], 0, std::ptr::null());
        call(list, &none);
        call(list, &none);
        assert_eq!(all(), 2, "the colour target was cleared");
        crate::list::clear_dsv(list, depth_view, 1, 1.0, 0, 0, std::ptr::null());
        crate::list::sync(list, 0x1, 0, 0, 0);
        crate::list::sync(list, 0x1, 0, 0, 0);
        assert_eq!(all(), 3, "the depth target was cleared");
        run(host, &[title]);
        release(title);
    }

    /// So is a resolve into one, through the list's own method (the card resolves it).
    #[test]
    fn a_resolve_into_a_target_is_waited_for_as_a_draw_is() {
        let Some(host) = card() else {
            return; // no host GPU here
        };
        let _bits = Bits::set(WAITS);
        let title = title_list();
        let list = title.1;
        // Colour targets of R8G8B8A8_UNORM (28): one of 4 samples a texel, and the one it is
        // resolved into.
        let (samples, resolved) = (title_texture(28, 1, 1, 4), title_target(false, 1));
        let none = drawn_then_read(std::ptr::null());
        let waits = TEST_WAITS.get();
        let all = || TEST_WAITS.get()[0] - waits[0];
        call(list, &none);
        call(list, &none);
        assert_eq!(all(), 1, "the list's first, and nothing drawn since");
        crate::list::resolve(list, resolved, 0, samples, 0, 28);
        call(list, &none);
        call(list, &none);
        assert_eq!(all(), 2, "a target was resolved into");
        run(host, &[title]);
        release(title);
    }

    /// A pipeline sync after the list drew waits as a barrier that names no texture does.
    #[test]
    fn a_pipeline_sync_waits_for_what_was_drawn() {
        let Some(host) = card() else {
            return; // no host GPU here
        };
        for bits in [0, MOVES, WAITS, MOVES | WAITS] {
            let _bits = Bits::set(bits);
            let on = u32::from(bits & WAITS != 0);
            let title = title_list();
            let list = title.1;
            let waits = TEST_WAITS.get();
            let sync = || {
                crate::list::sync(list, 0x1, 0, 0, 0);
                let now = TEST_WAITS.get();
                [now[0] - waits[0], now[1] - waits[1]]
            };
            assert_eq!(sync(), [on, 1 - on], "bits {bits}");
            assert_eq!(sync(), [on, 2 - on], "nothing drawn since");
            crate::list::with_state(list, |_, state| state.targets_written());
            assert_eq!(sync(), [2 * on, 3 - 2 * on], "bits {bits}");
            run(host, &[title]);
            release(title);
        }
    }
}

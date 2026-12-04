//! The title's enhanced barrier groups, read as words, and the one host barrier that replaces the null
//! unordered access barrier (`LEONIDA_BARRIER_ENHANCED`).
//!
//! A group is 16 bytes: the kind (`u32`), the number of barriers (`u32`), a pointer to them. The kinds, and the
//! barrier layouts, are those of the public `d3d12.h` (`D3D12_BARRIER_GROUP`, `D3D12_GLOBAL_BARRIER`,
//! `D3D12_BUFFER_BARRIER`, `D3D12_TEXTURE_BARRIER`): every barrier starts with four words, the stages to finish
//! before, the stages to hold after, the accesses before and the accesses after; the barriers are 16 bytes
//! (global), 40 (buffer) and 64 (texture). The values of the words are those of the public `D3D12_BARRIER_SYNC`
//! and `D3D12_BARRIER_ACCESS`.
//!
//! What is read from the title's memory is read only here, and only the first four words of each barrier.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Group kinds (`D3D12_BARRIER_TYPE`).
const KIND_GLOBAL: u32 = 0;
const KIND_TEXTURE: u32 = 1;
const KIND_BUFFER: u32 = 2;

/// Bytes of a group, and of a barrier of each kind.
const GROUP_BYTES: usize = 16;
const GLOBAL_BYTES: usize = 16;
const BUFFER_BYTES: usize = 40;
const TEXTURE_BYTES: usize = 64;

/// More groups in a call, and more barriers in a group, than any title writes: such a call is left to the
/// null barrier rather than trusted.
const MAX_GROUPS: u32 = 1 << 10;
const MAX_BARRIERS: u32 = 1 << 16;

/// Stages (`D3D12_BARRIER_SYNC`).
pub(crate) const SYNC_COMPUTE_SHADING: u32 = 1 << 7;
pub(crate) const SYNC_COPY: u32 = 1 << 9;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 1 << 11;
/// The split barrier's half: not a stage, and not for a global barrier.
pub(crate) const SYNC_SPLIT: u32 = 1 << 31;

/// Accesses (`D3D12_BARRIER_ACCESS`).
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 1 << 4;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 1 << 7;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 1 << 9;
pub(crate) const ACCESS_COPY_DEST: u32 = 1 << 10;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 1 << 11;
/// Accesses that belong to textures and need a layout: a global barrier cannot express them. The public
/// specification of enhanced barriers says that "global barriers have no effect on texture layout" and "may not
/// be used in transitions that otherwise would require a layout change", for example render target to shader
/// resource (microsoft.github.io/DirectX-Specs/d3d/D3D12EnhancedBarriers.html, "Global Barriers"; the page
/// of `D3D12_BARRIER_TYPE` adds that they "DO NOT transition texture layouts or force any data
/// decompression"). It gives no list of the accesses, so the list is the accesses of `d3d12.h` that only a
/// texture has a layout for: render target, depth stencil write and read, resolve destination and source,
/// shading rate source and the video ones. The debug layer refuses a global barrier that has one on each side
/// with different layouts ("This would require a layout transition, which global barriers do not express").
/// Any of them in the words keeps the null barrier.
pub(crate) const ACCESS_TEXTURE_ONLY: u32 = (1 << 3)   // render target
    | (1 << 5)  // depth stencil write
    | (1 << 6)  // depth stencil read
    | (1 << 12) // resolve destination
    | (1 << 13) // resolve source
    | (1 << 16) // shading rate source
    | (1 << 17) // video decode read
    | (1 << 18) // video decode write
    | (1 << 19) // video process read
    | (1 << 20) // video process write
    | (1 << 21) // video encode read
    | (1 << 22); // video encode write
/// "No access": only valid alone, so it adds nothing to a merged word.
pub(crate) const ACCESS_NO_ACCESS: u32 = 1 << 31;

/// The four words of a barrier, or of several merged.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Words {
    pub(crate) sync_before: u32,
    pub(crate) sync_after: u32,
    pub(crate) access_before: u32,
    pub(crate) access_after: u32,
}

impl Words {
    /// The words of a barrier as the host's global barrier takes them: the split bit is taken from the stages and
    /// "no access" (bit 31 of the accesses, only valid alone) is no bit.
    pub(crate) fn of(sync_before: u32, sync_after: u32, access_before: u32, access_after: u32) -> Self {
        let access = |a: u32| a & !ACCESS_NO_ACCESS;
        Self {
            sync_before: sync_before & !SYNC_SPLIT,
            sync_after: sync_after & !SYNC_SPLIT,
            access_before: access(access_before),
            access_after: access(access_after),
        }
    }

    /// Both barriers in one: the stages and accesses of each word together.
    pub(crate) fn merge(self, other: Self) -> Self {
        Self {
            sync_before: self.sync_before | other.sync_before,
            sync_after: self.sync_after | other.sync_after,
            access_before: self.access_before | other.access_before,
            access_after: self.access_after | other.access_after,
        }
    }

    /// Whether the stages are compute alone before and after: what a title writes between two dispatches.
    pub(crate) fn compute_to_compute(self) -> bool {
        let compute_only = |s: u32| s != 0 && s & !SYNC_COMPUTE_SHADING == 0;
        compute_only(self.sync_before) && compute_only(self.sync_after)
    }

    /// With what the host's own passes that follow the barrier need (the clamp of an indirect execution's
    /// records, a dispatch; the copies behind alias views; the indirect execution itself): they read what the
    /// title wrote, as a shader resource or unordered access, as a copy source and as indirect arguments, and
    /// write as unordered access or copy destination, so the barrier holds their stages (compute, copy, indirect
    /// execution) and flushes those accesses. The stages before gain compute and copy and the accesses before
    /// unordered access and copy destination, the writes the host's own copies of the title's data make. Nothing
    /// of the pixel or vertex stages is added: those wait only if the title said so.
    pub(crate) fn with_host_passes(self) -> Self {
        self.merge(Self {
            sync_before: SYNC_COMPUTE_SHADING | SYNC_COPY,
            sync_after: SYNC_COMPUTE_SHADING | SYNC_COPY | SYNC_EXECUTE_INDIRECT,
            access_before: ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST,
            access_after: ACCESS_UNORDERED_ACCESS
                | ACCESS_SHADER_RESOURCE
                | ACCESS_COPY_DEST
                | ACCESS_COPY_SOURCE
                | ACCESS_INDIRECT_ARGUMENT,
        })
    }
}

/// What a call's groups hold.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Census {
    /// Every barrier of every group, merged.
    pub(crate) words: Words,
    /// Groups with at least one barrier, and those of them that are compute to compute (their own barriers merged).
    pub(crate) groups: u32,
    pub(crate) compute_to_compute: u32,
    /// Barriers read.
    pub(crate) barriers: u32,
}

/// The groups of a call as words, or `None` if they cannot be read as such: no pointer, a kind or a size that is
/// not the public one, no barrier at all, an access that is a texture's alone ([`ACCESS_TEXTURE_ONLY`]). The caller keeps the null barrier then.
///
/// # Safety
/// `groups` is null, or points at `count` groups of the title's, each with its pointer to as many barriers as it
/// says (the call's own contract); nothing is kept.
pub(crate) unsafe fn read(groups: *const u8, count: u32) -> Option<Census> {
    if groups.is_null() || count == 0 || count > MAX_GROUPS {
        return None;
    }
    let mut census = Census::default();
    for i in 0..count as usize {
        // SAFETY: the caller's; the group is 16 bytes.
        let (kind, number, barriers) = unsafe {
            let at = groups.add(i * GROUP_BYTES);
            (
                at.cast::<u32>().read_unaligned(),
                at.add(4).cast::<u32>().read_unaligned(),
                at.add(8).cast::<u64>().read_unaligned() as usize as *const u8,
            )
        };
        let stride = match kind {
            KIND_GLOBAL => GLOBAL_BYTES,
            KIND_BUFFER => BUFFER_BYTES,
            KIND_TEXTURE => TEXTURE_BYTES,
            _ => return None,
        };
        if number == 0 {
            continue;
        }
        if number > MAX_BARRIERS || barriers.is_null() {
            return None;
        }
        let mut group = Words::default();
        for j in 0..number as usize {
            // SAFETY: the caller's; the first four words of a barrier.
            let w = unsafe {
                let at = barriers.add(j * stride).cast::<u32>();
                [0, 1, 2, 3].map(|k| at.add(k).read_unaligned())
            };
            // An access of 0 (common: any access that fits) next to a stage is the worst case, which the words
            // cannot say: the null barrier stays.
            if (w[0] != 0 && w[2] == 0) || (w[1] != 0 && w[3] == 0) {
                return None;
            }
            group = group.merge(Words::of(w[0], w[1], w[2], w[3]));
        }
        census.words = census.words.merge(group);
        census.groups += 1;
        census.barriers += number;
        census.compute_to_compute += u32::from(group.compute_to_compute());
    }
    if census.words.access_before & ACCESS_TEXTURE_ONLY != 0 || census.words.access_after & ACCESS_TEXTURE_ONLY != 0 {
        return None;
    }
    (census.groups > 0).then_some(census)
}

/// The groups of a call, if they are to be read: with the switch on, or `LEONIDA_BARRIER_CENSUS=1` (off unless
/// set and not `0`; `LEONIDA_AB` can name it) for the count alone. Not read otherwise: the title's memory is
/// left alone.
///
/// # Safety
/// As [`read`].
pub(crate) unsafe fn read_asked(groups: *const u8, count: u32) -> Option<Census> {
    if !(wanted() || census_asked()) {
        return None;
    }
    // SAFETY: the caller's.
    unsafe { read(groups, count) }
}

/// Whether the groups are counted with the switch off.
fn census_asked() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("LEONIDA_BARRIER_CENSUS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("LEONIDA_BARRIER_CENSUS"))
}

/// What a census is in a list's stream (`thin`): `[present, sync words, access words, groups and compute to
/// compute, barriers]`, so that the replay has the words the title wrote and not its memory.
pub(crate) const PACKED: usize = 5;

/// The census as words of the stream.
pub(crate) fn pack(census: Option<Census>) -> [u64; PACKED] {
    let Some(c) = census else { return [0; PACKED] };
    let w = c.words;
    [
        1,
        u64::from(w.sync_before) | u64::from(w.sync_after) << 32,
        u64::from(w.access_before) | u64::from(w.access_after) << 32,
        u64::from(c.groups) | u64::from(c.compute_to_compute) << 32,
        u64::from(c.barriers),
    ]
}

/// The census from [`pack`]'s words.
pub(crate) fn unpack(w: &[u64]) -> Option<Census> {
    if w.len() < PACKED || w[0] == 0 {
        return None;
    }
    let low = |v: u64| v as u32;
    let high = |v: u64| (v >> 32) as u32;
    Some(Census {
        words: Words { sync_before: low(w[1]), sync_after: high(w[1]), access_before: low(w[2]), access_after: high(w[2]) },
        groups: low(w[3]),
        compute_to_compute: high(w[3]),
        barriers: low(w[4]),
    })
}

/// Whether the switch is on: off unless set and not `0`; `LEONIDA_AB` can name it.
pub(crate) fn wanted() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = crate::ab::pick("LEONIDA_BARRIER_ENHANCED") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("LEONIDA_BARRIER_ENHANCED"))
}

/// Since the last frame-rate line.
static GROUPS: AtomicU64 = AtomicU64::new(0);
static COMPUTE_TO_COMPUTE: AtomicU64 = AtomicU64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);
static ENHANCED: AtomicU64 = AtomicU64::new(0);

/// A call whose groups were read: its groups, and those of them that are compute to compute.
pub(crate) fn count(census: &Census) {
    CALLS.fetch_add(1, Relaxed);
    GROUPS.fetch_add(u64::from(census.groups), Relaxed);
    COMPUTE_TO_COMPUTE.fetch_add(u64::from(census.compute_to_compute), Relaxed);
}

/// A call that went to the host as an enhanced barrier.
#[cfg(windows)]
fn counted_enhanced() {
    ENHANCED.fetch_add(1, Relaxed);
}

/// For the frame-rate line: the title's barrier groups read, and how many are compute to compute.
pub(crate) fn line(frames: f64) {
    let [calls, groups, c2c, enhanced] =
        [&CALLS, &GROUPS, &COMPUTE_TO_COMPUTE, &ENHANCED].map(|c| c.swap(0, Relaxed) as f64 / frames);
    if groups > 0.0 {
        tracing::info!(
            "the title's enhanced barrier groups per frame (LEONIDA_BARRIER_ENHANCED={}): {groups:.0} in {calls:.0} calls, \
             {c2c:.0} of them compute to compute; {enhanced:.0} calls recorded as one enhanced barrier",
            u8::from(wanted())
        );
    }
}

/// Whether the host takes enhanced barriers on a list: the option reported, and a list of the level that has
/// them. The device is the list's own; asked once.
#[cfg(windows)]
fn supported(list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList) -> bool {
    use std::sync::OnceLock;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS12, D3D12_FEATURE_DATA_D3D12_OPTIONS12, ID3D12Device, ID3D12GraphicsCommandList7,
    };
    use windows::core::Interface;
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        // SAFETY: the list's own device; a feature structure of its size.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if list.GetDevice(&mut device).is_err() {
                return false;
            }
            let Some(device) = device else { return false };
            let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            let known = device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            );
            known.is_ok() && o.EnhancedBarriersSupported.as_bool() && list.cast::<ID3D12GraphicsCommandList7>().is_ok()
        }
    })
}

/// Records one global enhanced barrier with `words`; `false` (nothing recorded) where the host has none, and the
/// caller records the null unordered access barrier.
///
/// # Safety
/// An open list.
#[cfg(windows)]
pub(crate) unsafe fn emit(list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList, words: Words) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_SYNC, D3D12_BARRIER_TYPE_GLOBAL,
        D3D12_GLOBAL_BARRIER, ID3D12GraphicsCommandList7,
    };
    use windows::core::Interface;
    if !supported(list) {
        return false;
    }
    let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() else { return false };
    let barrier = [D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(words.sync_before as i32),
        SyncAfter: D3D12_BARRIER_SYNC(words.sync_after as i32),
        AccessBefore: D3D12_BARRIER_ACCESS(words.access_before as i32),
        AccessAfter: D3D12_BARRIER_ACCESS(words.access_after as i32),
    }];
    // SAFETY: the caller's; the barrier outlives the call.
    unsafe {
        list.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: barrier.as_ptr() },
        }]);
    }
    counted_enhanced();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: u32 = 1;
    const PIXEL: u32 = 1 << 4;

    /// The memory the groups point at, kept alive while they are read.
    type Keep = Vec<Vec<u8>>;

    fn barrier_bytes(kind: u32, w: [u32; 4]) -> Vec<u8> {
        let size = match kind {
            KIND_GLOBAL => GLOBAL_BYTES,
            KIND_BUFFER => BUFFER_BYTES,
            _ => TEXTURE_BYTES,
        };
        let mut v = vec![0xAA_u8; size];
        for (i, word) in w.iter().enumerate() {
            v[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        v
    }

    /// Groups of a kind over barriers (each as its four words), laid out as the title writes them.
    fn group_array(groups: &[(u32, Vec<[u32; 4]>)]) -> (Vec<u8>, Keep) {
        let bytes: Vec<Vec<u8>> =
            groups.iter().map(|(kind, bs)| bs.iter().flat_map(|w| barrier_bytes(*kind, *w)).collect()).collect();
        let mut out = Vec::new();
        for ((kind, bs), data) in groups.iter().zip(&bytes) {
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&(bs.len() as u32).to_le_bytes());
            let ptr = if bs.is_empty() { 0 } else { data.as_ptr() as usize as u64 };
            out.extend_from_slice(&ptr.to_le_bytes());
        }
        (out, bytes)
    }

    fn read_groups(groups: &[(u32, Vec<[u32; 4]>)]) -> Option<Census> {
        let (array, _keep) = group_array(groups);
        // SAFETY: the buffers built above, alive for the call.
        unsafe { read(array.as_ptr(), groups.len() as u32) }
    }

    #[test]
    fn the_split_bit_is_taken_from_the_stages_only() {
        let w = Words::of(SYNC_COMPUTE_SHADING | SYNC_SPLIT, SYNC_SPLIT | PIXEL, 0x10, 0x80);
        assert_eq!(w, Words { sync_before: SYNC_COMPUTE_SHADING, sync_after: PIXEL, access_before: 0x10, access_after: 0x80 });
        // The other high bits of the stages stay as they were.
        assert_eq!(Words::of(0x7fff_ffff, 0, 0, 0).sync_before, 0x7fff_ffff);
    }

    #[test]
    fn no_access_adds_nothing() {
        let w = Words::of(1, 1, ACCESS_NO_ACCESS, ACCESS_NO_ACCESS);
        assert_eq!((w.access_before, w.access_after), (0, 0));
        let merged = w.merge(Words::of(1, 1, ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE));
        assert_eq!((merged.access_before, merged.access_after), (0x10, 0x80));
        // The bit never reaches a word that has other accesses.
        assert_eq!(Words::of(0, 0, ACCESS_NO_ACCESS | 0x10, 0).access_before, 0x10);
    }

    #[test]
    fn merging_is_the_or_of_each_word() {
        let a = Words { sync_before: 0x80, sync_after: 0x10, access_before: 0x10, access_after: 0x2 };
        let b = Words { sync_before: 0x200, sync_after: 0x80, access_before: 0x400, access_after: 0x80 };
        assert_eq!(
            a.merge(b),
            Words { sync_before: 0x280, sync_after: 0x90, access_before: 0x410, access_after: 0x82 }
        );
        assert_eq!(a.merge(Words::default()), a);
        assert_eq!(a.merge(b), b.merge(a));
        assert_eq!(a.merge(a), a);
    }

    #[test]
    fn compute_to_compute_means_compute_stages_alone_on_both_sides() {
        let c2c = Words::of(SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING, 0x10, 0x80);
        assert!(c2c.compute_to_compute());
        assert!(!Words::of(SYNC_COMPUTE_SHADING, PIXEL | SYNC_COMPUTE_SHADING, 0, 0).compute_to_compute());
        assert!(!Words::of(ALL, SYNC_COMPUTE_SHADING, 0, 0).compute_to_compute());
        assert!(!Words::of(0, SYNC_COMPUTE_SHADING, 0, 0).compute_to_compute());
        assert!(!Words::default().compute_to_compute());
        // The split bit does not make a compute barrier something else.
        assert!(Words::of(SYNC_COMPUTE_SHADING | SYNC_SPLIT, SYNC_COMPUTE_SHADING, 0, 0).compute_to_compute());
    }

    #[test]
    fn the_host_passes_are_added_without_the_pixel_stages() {
        let title = Words::of(SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE);
        let w = title.with_host_passes();
        assert_eq!(w.sync_before, SYNC_COMPUTE_SHADING | SYNC_COPY);
        assert_eq!(w.sync_after, SYNC_COMPUTE_SHADING | SYNC_COPY | SYNC_EXECUTE_INDIRECT);
        assert_ne!(w.access_after & ACCESS_INDIRECT_ARGUMENT, 0);
        assert_ne!(w.access_after & ACCESS_COPY_SOURCE, 0);
        assert_eq!(w.sync_after & PIXEL, 0);
        assert_eq!(w.sync_before & PIXEL, 0);
        // What the title said stays, and "no access" never meets other bits.
        assert_eq!(w.merge(title), w);
        assert_eq!(Words::default().with_host_passes().access_before & ACCESS_NO_ACCESS, 0);
        assert_eq!(Words::default().with_host_passes().access_after & ACCESS_NO_ACCESS, 0);
        // A title stage outside the host's is kept.
        assert_ne!(Words::of(PIXEL, ALL, 0, 0).with_host_passes().sync_before & PIXEL, 0);
    }

    #[test]
    fn one_global_barrier_is_read_as_its_words() {
        let c = read_groups(&[(KIND_GLOBAL, vec![[SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_SPLIT, 0x10, 0x80]])]).unwrap();
        assert_eq!(c.groups, 1);
        assert_eq!(c.barriers, 1);
        assert_eq!(c.compute_to_compute, 1);
        assert_eq!(c.words, Words { sync_before: 0x80, sync_after: 0x80, access_before: 0x10, access_after: 0x80 });
    }

    #[test]
    fn buffer_and_texture_barriers_are_stepped_by_their_own_sizes() {
        // Two barriers of each: a wrong stride reads the padding (0xAA) of the first as the second's words.
        let c = read_groups(&[
            (KIND_BUFFER, vec![[0x80, 0x80, 0x10, 0x10], [0x200, 0x80, 0x400, 0x80]]),
            (KIND_TEXTURE, vec![[0x10, 0x10, 0x1, 0x80], [0x40, 0x10, 0x1, 0x80]]),
        ])
        .unwrap();
        assert_eq!(c.groups, 2);
        assert_eq!(c.barriers, 4);
        assert_eq!(
            c.words,
            Words { sync_before: 0x80 | 0x200 | 0x10 | 0x40, sync_after: 0x80 | 0x10, access_before: 0x10 | 0x400 | 0x1, access_after: 0x10 | 0x80 }
        );
        // The buffer group has a copy stage, so it is not compute to compute; the texture group is not either.
        assert_eq!(c.compute_to_compute, 0);
    }

    #[test]
    fn groups_are_counted_each_and_merged_into_one_word_set() {
        let c = read_groups(&[
            (KIND_GLOBAL, vec![[0x80, 0x80, 0x10, 0x80], [0x80, 0x80, 0x10, 0x10]]),
            (KIND_GLOBAL, vec![[ALL, ALL, 0x10, 0x10]]),
            (KIND_GLOBAL, vec![[0x80, 0x80, 0x10, 0x2]]),
        ])
        .unwrap();
        assert_eq!((c.groups, c.compute_to_compute, c.barriers), (3, 2, 4));
        assert_eq!(c.words.sync_before, 0x80 | ALL);
        assert_eq!(c.words.access_after, 0x80 | 0x10 | 0x2);
    }

    #[test]
    fn a_group_without_barriers_counts_for_nothing() {
        let c = read_groups(&[(KIND_GLOBAL, vec![]), (KIND_GLOBAL, vec![[0x80, 0x80, 0x10, 0x10]])]).unwrap();
        assert_eq!(c.groups, 1);
        assert!(read_groups(&[(KIND_GLOBAL, vec![])]).is_none());
    }

    #[test]
    fn what_cannot_be_read_is_left_to_the_null_barrier() {
        // SAFETY: no pointer is read in these.
        unsafe {
            assert!(read(std::ptr::null(), 1).is_none());
            assert!(read([0_u8; 16].as_ptr(), 0).is_none());
            assert!(read([0_u8; 16].as_ptr(), MAX_GROUPS + 1).is_none());
        }
        // A kind that is not in the header, and a group that names barriers without a pointer.
        assert!(read_groups(&[(7, vec![[0, 0, 0, 0]])]).is_none());
        assert!(read_groups(&[(KIND_GLOBAL, vec![[0x80, 0x80, 0x10, 0x10]]), (KIND_GLOBAL, vec![[0x80, 0x80, 0x10, 0]])]).is_none());
        let mut bad = Vec::new();
        bad.extend_from_slice(&KIND_GLOBAL.to_le_bytes());
        bad.extend_from_slice(&2_u32.to_le_bytes());
        bad.extend_from_slice(&0_u64.to_le_bytes());
        // SAFETY: the null pointer is refused before it is read.
        assert!(unsafe { read(bad.as_ptr(), 1) }.is_none());
    }

    #[test]
    fn an_access_of_zero_next_to_a_stage_is_the_worst_case() {
        // Before or after, in any kind: the null barrier stays.
        for kind in [KIND_GLOBAL, KIND_BUFFER, KIND_TEXTURE] {
            assert!(read_groups(&[(kind, vec![[0x80, 0x80, 0, 0x10]])]).is_none());
            assert!(read_groups(&[(kind, vec![[0x80, 0x80, 0x10, 0]])]).is_none());
            // Among others that are fine.
            assert!(read_groups(&[(kind, vec![[0x80, 0x80, 0x10, 0x10], [0x80, 0x80, 0, 0x10]])]).is_none());
        }
        // No stage, no access: nothing to order on that side.
        assert!(read_groups(&[(KIND_GLOBAL, vec![[0, 0x80, 0, 0x10]])]).is_some());
        assert!(read_groups(&[(KIND_GLOBAL, vec![[0x80, 0, 0x10, 0]])]).is_some());
    }

    #[test]
    fn the_words_go_through_a_stream_and_come_back() {
        let c = read_groups(&[
            (KIND_GLOBAL, vec![[SYNC_COMPUTE_SHADING | SYNC_SPLIT, SYNC_COMPUTE_SHADING, 0x10, 0x80]]),
            (KIND_BUFFER, vec![[PIXEL, ALL, 0x1, 0x2], [0x200, 0x80, 0x400, 0x80]]),
        ])
        .unwrap();
        assert_eq!(unpack(&pack(Some(c))), Some(c));
        assert_eq!(unpack(&pack(None)), None);
        assert_eq!(unpack(&[]), None);
    }

    #[test]
    fn a_texture_access_keeps_the_null_barrier() {
        // Each of them, before and after, in any kind, alone among accesses that are fine.
        for bit in (0..32).filter(|b| ACCESS_TEXTURE_ONLY >> b & 1 != 0) {
            for kind in [KIND_GLOBAL, KIND_BUFFER, KIND_TEXTURE] {
                assert!(read_groups(&[(kind, vec![[0x80, 0x80, 0x10 | 1 << bit, 0x10]])]).is_none(), "before, bit {bit}");
                assert!(read_groups(&[(kind, vec![[0x80, 0x80, 0x10, 0x80 | 1 << bit]])]).is_none(), "after, bit {bit}");
            }
        }
        // What the debug layer refused in the game run: render target, depth write and copy destination before,
        // and shader resource, indirect argument and copy source after.
        let refused = [0x80, 0x80, 0x8 | 0x10 | 0x20 | 0x400, 0x8 | 0x10 | 0x80 | 0x200 | 0x400 | 0x800];
        assert!(read_groups(&[(KIND_GLOBAL, vec![refused])]).is_none());
        // Buffer accesses only: still read.
        assert!(read_groups(&[(KIND_GLOBAL, vec![[0x80, 0x80, 0x10 | 0x400, 0x80 | 0x200 | 0x800]])]).is_some());
        // The accesses the host adds are not among them.
        assert_eq!(Words::default().with_host_passes().access_before & ACCESS_TEXTURE_ONLY, 0);
        assert_eq!(Words::default().with_host_passes().access_after & ACCESS_TEXTURE_ONLY, 0);
    }
}

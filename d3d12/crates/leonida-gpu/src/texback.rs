//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `LEONIDA_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `LEONIDA_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.
//!
//! Copies and resolves into textures the title fills go back the same way
//! (`LEONIDA_COPY_BACK`; `0`: they stay on the host, as before): the title
//! streams the small levels of a texture into memory by a copy, then samples
//! them through a view it places over that memory, and such a view's host
//! copy is filled from title memory, which the copy never reached (the "HERO
//! LEAD" warning of `crate::texture::placed_in_host_written`): faces in blocks
//! of colour, clothes in another texture's. Only the subresources a copy wrote
//! go back, and of them only the 4 KiB pages that change; a copy's write goes
//! into the memory whatever texture the title makes there or lets go after
//! it, as the console's, and only a change of mapping stops it. After
//! voidopcode/vilocity ee93826 (issue 13 there; GPL-3.0-or-later), measured
//! there in the opening on an RTX 5080: clothes in other textures' colours in
//! three of the runs without it, in none with it, the frame time alike.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let list = match std::env::var("LEONIDA_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (LEONIDA_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back, or a render
/// target laid out linearly ([`targets_back`]).
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    (!kinds.is_empty()
        && crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k)))
        || (targets_back() && crate::resource::linear_target(resource))
}

/// Whether what draws render into a render target laid out linearly in title
/// memory goes back into that memory (`LEONIDA_TARGET_BACK_LINEAR=0`: not, as
/// before). A title lays a target out linearly when its CPU reads it, as a
/// photo it encodes to an image file from title memory. Without this the
/// memory under such a target stayed zero, and those photos were saved black.
pub(crate) fn targets_back() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_TARGET_BACK_LINEAR").is_none_or(|v| v != "0"))
}

/// Whether copies and resolves into textures the title fills go back into
/// title memory (`LEONIDA_COPY_BACK=0`: not, as before; `LEONIDA_AB` can name
/// it).
pub(crate) fn copies_back() -> bool {
    crate::toggled!("LEONIDA_COPY_BACK")
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
    /// The write of a copy or resolve: the console's copy writes the memory
    /// whatever resource the title makes there or lets go after it, so only
    /// a change of mapping stops it.
    copy: bool,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize, copy: bool) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true), copy });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
        let Some(ticket) = weak.upgrade() else { return false };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| !ticket.copy && ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| !ticket.copy && ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: leonida_formats::texture::Layout,
    ticket: Arc<Ticket>,
    /// The subresources that go back, a bit each (all: every bit).
    subs: u64,
}

/// The bit of subresource `sub` (all: `None`, or one past the 64th).
fn sub_bits(sub: Option<u32>) -> u64 {
    sub.and_then(|s| 1u64.checked_shl(s)).unwrap_or(u64::MAX)
}

/// Whether subresource `i` is one of `subs` ([`Target::subs`]); past the
/// 64th, every one is.
fn has(subs: u64, i: usize) -> bool {
    u32::try_from(i).ok().and_then(|i| 1u64.checked_shl(i)).is_none_or(|bit| subs & bit != 0)
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        Self::make(resource, false, u64::MAX)
    }

    /// For a copy or resolve into `resource` that wrote its subresource
    /// `sub` (all of them: `None`).
    pub(crate) fn copied(resource: This, sub: Option<u32>) -> Option<Self> {
        Self::make(resource, true, sub_bits(sub))
    }

    /// The list also wrote subresource `sub` of it (all: `None`).
    pub(crate) fn also(&mut self, sub: Option<u32>) {
        self.subs |= sub_bits(sub);
    }

    fn make(resource: This, copy: bool, subs: u64) -> Option<Self> {
        // Keep the host copy independently of the title's resource lifetime.
        let host = crate::resource::host_copy(resource)?;
        // A host copy from a later level than the title's first has
        // subresources numbered otherwise than the title's.
        if host.base != 0 {
            return None;
        }
        let _mapping = crate::watch::title_memory_reading();
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end, copy);
        Some(Self { copy: host, layout, ticket, subs })
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }

    /// Whether the ticket is still valid: the texture's memory has not been
    /// reused or remapped since it was registered.
    pub(crate) fn fresh(&self) -> bool { self.ticket.valid.load(Ordering::Acquire) }
}

/// What a list does with a texture its shaders write again
/// ([`crate::host::HostList::texture_written`]), given whether it has a
/// read-back registered for the texture and whether that one's ticket is
/// still valid ([`Target::fresh`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Again {
    /// Registered and valid: nothing to do.
    Keep,
    /// Registered, but its ticket went stale (the title reused or remapped
    /// the memory the texture tiles into): registered anew, or the
    /// read-back would be dropped as one of memory the texture no longer
    /// holds, and the title would read what was there before (the sea's
    /// height under a boat).
    Renew,
    /// Not registered yet.
    Add,
}

/// [`Again`] for a texture with a registered read-back (`Some(fresh)`) or
/// none. `LEONIDA_BACK_RENEW=0`: a stale one is kept, as before.
///
/// From aki-gta6/aki-runtime d9d1341 (Aki-Developer; their port of
/// fxceless/victory-fork 86d446b, pull request 1376), GPL-3.0.
pub(crate) fn again(registered: Option<bool>, renew: bool) -> Again {
    match registered {
        None => Again::Add,
        Some(false) if renew => Again::Renew,
        Some(_) => Again::Keep,
    }
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: ID3D12Resource,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: leonida_formats::texture::Layout,
    ticket: Arc<Ticket>,
    /// The subresources it holds ([`Target::subs`]).
    subs: u64,
}

impl Back {
    /// Its read-back buffer, for the list that held it to give back when it
    /// is reset (`crate::host`, `read_back_pool`).
    pub(crate) fn into_buffer(self) -> ID3D12Resource {
        self.buffer
    }
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let buffer = host.read_back_buffer(total)?;
    for (i, footprint) in footprints.iter().enumerate() {
        if !has(target.subs, i) {
            continue;
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    Some(Back { buffer, footprints, rows, mips, layout: target.layout, ticket: target.ticket, subs: target.subs })
}

/// Whether texture read-backs are written into title memory by a thread of
/// their own (`LEONIDA_TEXBACK_ASYNC`; on unless `0`).
///
/// Writing one takes the lock against mapping changes
/// ([`crate::watch::title_memory_reading`]), and while the title streams the
/// world it changes mappings all the time: on the thread that lands
/// submissions the wait for that lock stood 100-400 ms in some frames
/// (run 5 of the 16 GB machine, RTX 3060: "textures shaders wrote" in the
/// read-backs line, two to ten 350 KB water maps a frame), and with it the
/// landing of everything else. Here the landing thread only copies the
/// texels out of the read-back buffer; the waiting, tiling and writing go to
/// [`writer`]. Of several copies of one texture waiting there only the newest
/// is written: the title reads the frame before at most, which it may on the
/// console too.
fn asynchronous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_TEXBACK_ASYNC").is_none_or(|v| v != "0"))
}

/// Whether read-backs go the light way (`LEONIDA_TEXBACK_LIGHT=0`: as
/// before): a read-back is tiled outside the tickets' lock, which is taken
/// for the write into title memory alone, into memory its thread keeps; and
/// of a list's read-backs of one texture only the last has its texels taken
/// out of its buffer ([`land_many`]).
///
/// The tickets' lock is what everyone waits for who lets a texture go,
/// replaces one or maps other memory where one lies ([`released`],
/// [`replaced`], [`remapped`]: the title's own threads) and who records a
/// read-back ([`Target::new`]); it was held while a texture was read out of
/// title memory and tiled, some hundred kilobytes each. A ticket made
/// invalid meanwhile is found so under the lock, before anything is
/// written, as before; mappings do not change while the texture is read
/// ([`crate::watch::title_memory_reading`]).
///
/// (After XaviFortes/VIctory-RDNA e4250eb. That commit also tiles a
/// flight's read-backs on several threads; here they have left the landing
/// thread already, [`asynchronous`].)
fn light() -> bool {
    crate::toggled!("LEONIDA_TEXBACK_LIGHT")
}

/// Of read-backs with these ranges and subresources, in order: those that
/// are landed, the last of each ([`light`]). A later read-back of the same
/// subresources of a texture leaves nothing of an earlier one.
fn last_of_each(ranges: &[((usize, usize), u64)]) -> Vec<usize> {
    (0..ranges.len()).filter(|&i| !ranges[i + 1..].contains(&ranges[i])).collect()
}

/// [`land`] for a list's read-backs, in order.
pub(crate) fn land_many(backs: &[Back]) {
    if backs.len() < 2 || !light() {
        backs.iter().for_each(land);
        return;
    }
    let ranges: Vec<((usize, usize), u64)> = backs.iter().map(|back| (back.range(), back.subs)).collect();
    for i in last_of_each(&ranges) {
        land(&backs[i]);
    }
}

/// A read-back's texels taken out of its buffer, to be tiled into title memory.
struct Landing {
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: leonida_formats::texture::Layout,
    ticket: Arc<Ticket>,
    /// The read-back buffer's bytes, from 0 to the end of its last subresource.
    data: Vec<u8>,
    /// The subresources it holds ([`Target::subs`]).
    subs: u64,
}

/// Once the list has run, tile its texels back into the same title allocation
/// (on [`writer`]'s thread when [`asynchronous`]).
pub(crate) fn land(back: &Back) {
    if !back.ticket.valid.load(Ordering::Acquire) {
        stale();
        return;
    }
    let len = back
        .footprints
        .iter()
        .zip(&back.rows)
        .map(|(f, &rows)| f.Offset as usize + f.Footprint.RowPitch as usize * rows as usize * f.Footprint.Depth as usize)
        .max()
        .unwrap_or(0);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: our read-back buffer, written by the list that has run; `len`
    // ends with its last subresource, which it holds.
    let data = unsafe {
        if back.buffer.Map(0, None, Some(&mut mapped)).is_err() || mapped.is_null() {
            return;
        }
        let data = std::slice::from_raw_parts(mapped.cast::<u8>().cast_const(), len).to_vec();
        back.buffer.Unmap(0, None);
        data
    };
    let landing = Landing {
        footprints: back.footprints.clone(),
        rows: back.rows.clone(),
        mips: back.mips,
        layout: back.layout.clone(),
        ticket: back.ticket.clone(),
        data,
        subs: back.subs,
    };
    match asynchronous().then(writer).flatten() {
        Some(writer) => writer.send(landing),
        None => write(&landing),
    }
}

fn stale() {
    static STALE: AtomicU64 = AtomicU64::new(0);
    let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
    if skipped.is_power_of_two() {
        tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
    }
}

/// Tiles a read-back's texels into its title allocation.
fn write(landing: &Landing) {
    use crate::land::{count, spent, stat};
    static COPIED: AtomicU64 = AtomicU64::new(0);
    thread_local! {
        /// The texture as it is tiled and its pre-tile snapshot (for `copy`
        /// page diffing), kept from one landing to the next ([`light`]).
        static SCRATCH: std::cell::RefCell<(Vec<u8>, Vec<u8>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    /// Memory kept for the next up to this size.
    const KEPT: usize = 32 << 20;
    let asked = std::time::Instant::now();
    let light = light();
    let _mapping = crate::watch::title_memory_reading();
    let _ticket_guard = (!light).then(|| TICKETS.lock().unwrap_or_else(|e| e.into_inner()));
    let working = spent(stat::TB_WAIT, asked);
    if !landing.ticket.valid.load(Ordering::Acquire) {
        stale();
        return;
    }
    let (at, end) = (landing.ticket.at, landing.ticket.end);
    let size = end - at;
    let copy = landing.ticket.copy;
    // The texture as it will be, in `tiled` (`size` bytes); whether it is.
    let tile = |tiled: &mut [u8], before: &mut Vec<u8>| {
        // Keep title bytes the subresources do not cover.
        if !crate::host::read_into(at as *const u8, tiled) {
            return false;
        }
        if copy {
            before.clear();
            before.extend_from_slice(tiled);
        }
        for (i, (footprint, &rows)) in landing.footprints.iter().zip(&landing.rows).enumerate() {
            if !has(landing.subs, i) {
                continue;
            }
            let (mip, slice) = (i as u32 % landing.mips, i as u32 / landing.mips);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let from = footprint.Offset as usize;
            let linear = &landing.data[from..from + pitch * rows as usize * f.Depth as usize];
            if let Err(e) = landing.layout.tile(tiled, mip, slice, linear, pitch, pitch * rows as usize) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
                return false;
            }
        }
        true
    };
    // Into title memory: all of it, or of a copy's the pages that change;
    // the bytes written.
    let put = |tiled: &[u8], before: &[u8]| -> usize {
        if !copy {
            crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), size, true);
            return size;
        }
        let mut put = 0;
        for (start, end) in changed_pages(before, tiled) {
            crate::host::copy_mapped((at + start) as *mut u8, tiled[start..].as_ptr(), end - start, true);
            put += end - start;
        }
        put
    };
    let bytes = if light {
        let written = SCRATCH.with_borrow_mut(|(kept, before)| {
            if kept.len() < size {
                kept.resize(size, 0);
            }
            let written = if tile(&mut kept[..size], before) {
                // The lock for the write alone: who lets the allocation go
                // or maps other memory there waits for a copy, not for the
                // tiling, and what it made invalid meanwhile is not written.
                let _tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
                if landing.ticket.valid.load(Ordering::Acquire) {
                    Some(put(&kept[..size], before))
                } else {
                    stale();
                    None
                }
            } else {
                None
            };
            if kept.capacity() > KEPT {
                *kept = Vec::new();
            }
            if before.capacity() > KEPT {
                *before = Vec::new();
            }
            written
        });
        let Some(bytes) = written else {
            return;
        };
        bytes
    } else {
        let mut tiled = vec![0u8; size];
        let mut before = Vec::new();
        if !tile(&mut tiled, &mut before) {
            return;
        }
        put(&tiled, &before)
    };
    spent(stat::TB_WORK, working);
    count(stat::TB_WRITTEN, 1);
    if copy {
        let copies = COPIES[0].fetch_add(1, Ordering::Relaxed) + 1;
        let total = COPIES[1].fetch_add(bytes as u64, Ordering::Relaxed) + bytes as u64;
        if copies.is_power_of_two() || copies.is_multiple_of(1024) {
            tracing::info!(
                copies,
                bytes = total,
                "copies into textures the title fills, put into title memory since the start (LEONIDA_COPY_BACK)"
            );
        }
        return;
    }
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(copied, bytes = size, "texture readback landed");
    }
}

/// Since the start: copies and resolves put into title memory
/// ([`copies_back`]), and the bytes of the pages they changed.
static COPIES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The runs of 4 KiB pages (from the texture's start) in which `new`
/// differs from `old`, as byte ranges; `old` shorter than `new`: all of it.
fn changed_pages(old: &[u8], new: &[u8]) -> Vec<(usize, usize)> {
    const PAGE: usize = 4096;
    if old.len() < new.len() {
        return if new.is_empty() { Vec::new() } else { vec![(0, new.len())] };
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, (a, b)) in old.chunks(PAGE).zip(new.chunks(PAGE)).enumerate() {
        if a == b {
            continue;
        }
        let (start, end) = (i * PAGE, i * PAGE + b.len());
        match runs.last_mut() {
            Some(last) if last.1 == start => last.1 = end,
            _ => runs.push((start, end)),
        }
    }
    runs
}

/// The thread that writes read-backs into title memory, and what waits for it.
struct Writer {
    /// By title address and subresources: the newest landing for them (one
    /// of other subresources of the same texture, a copy's, is another's).
    waiting: Mutex<std::collections::HashMap<(usize, u64), Landing>>,
    more: std::sync::Condvar,
}

impl Writer {
    fn send(&self, landing: Landing) {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        if waiting.insert((landing.ticket.at, landing.subs), landing).is_some() {
            crate::land::count(crate::land::stat::TB_REPLACED, 1);
        }
        drop(waiting);
        self.more.notify_one();
    }
}

/// The writer, if its thread could be started (if not, landings are written
/// where they are made, as before).
fn writer() -> Option<&'static Writer> {
    static WRITER: OnceLock<Option<&'static Writer>> = OnceLock::new();
    *WRITER.get_or_init(|| {
        let writer: &'static Writer =
            Box::leak(Box::new(Writer { waiting: Mutex::new(std::collections::HashMap::new()), more: std::sync::Condvar::new() }));
        let started = std::thread::Builder::new().name("texture read-backs".into()).spawn(move || loop {
            let batch: Vec<Landing> = {
                let mut waiting = writer.waiting.lock().unwrap_or_else(|e| e.into_inner());
                while waiting.is_empty() {
                    waiting = writer.more.wait(waiting).unwrap_or_else(|e| e.into_inner());
                }
                waiting.drain().map(|(_, landing)| landing).collect()
            };
            for landing in &batch {
                write(landing);
            }
        });
        match started {
            Ok(_) => Some(writer),
            Err(e) => {
                tracing::warn!(error = %e, "no thread for texture read-backs: they are written where they land");
                None
            }
        }
    })
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000, false);
        let next = track(92, 0x2000, 0x3000, false);
        let far = track(93, 0x4000, 0x5000, false);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000, false).valid.load(Ordering::Acquire));
    }

    /// A copy's write goes back whatever the title makes or lets go there,
    /// but not after a change of mapping.
    #[test]
    fn a_copy_goes_back_whatever_is_made_or_let_go_there_but_not_after_a_remap() {
        let copy = track(0x7e57_c0b1, 0xb000, 0xc000, true);
        released(0x7e57_c0b1);
        replaced(0xb000);
        assert!(copy.valid.load(Ordering::Acquire));
        remapped(0xb800, 0x100);
        assert!(!copy.valid.load(Ordering::Acquire));
    }

    #[test]
    fn only_changed_pages_go_back() {
        let old = vec![0u8; 4096 * 5 + 100];
        let mut new = old.clone();
        new[4096 + 7] = 1;
        new[4096 * 2] = 1;
        new[4096 * 5 + 99] = 1;
        assert_eq!(changed_pages(&old, &new), vec![(4096, 4096 * 3), (4096 * 5, 4096 * 5 + 100)]);
        assert!(changed_pages(&old, &old).is_empty());
        assert_eq!(changed_pages(&[], &new), vec![(0, new.len())]);
    }

    #[test]
    fn subresources_go_back_by_their_bits() {
        assert!(has(sub_bits(Some(3)), 3) && !has(sub_bits(Some(3)), 2));
        assert!(has(sub_bits(None), 0) && has(sub_bits(Some(70)), 5));
        // Past the 64th, every subresource goes back.
        assert!(has(sub_bits(Some(1)), 80));
        assert_eq!(sub_bits(Some(0)) | sub_bits(Some(2)), 0b101);
    }

    /// A list that writes a texture again registers its read-back anew only
    /// when the one it has went stale.
    #[test]
    fn a_stale_readback_is_registered_again() {
        assert_eq!(again(None, true), Again::Add);
        assert_eq!(again(Some(true), true), Again::Keep);
        assert_eq!(again(Some(false), true), Again::Renew);
        // The switch off: a stale one stays, as before.
        assert_eq!(again(Some(false), false), Again::Keep);
        assert_eq!(again(None, false), Again::Add);
        // What makes one stale: its memory mapped anew.
        let ticket = track(95, 0x9000, 0xa000, false);
        assert!(ticket.valid.load(Ordering::Acquire));
        remapped(0x9800, 0x100);
        assert!(!ticket.valid.load(Ordering::Acquire));
    }

    /// Of a list's read-backs of one texture the last is landed, the others
    /// each in their place.
    #[test]
    fn the_last_readback_of_each_texture_is_landed() {
        let all = u64::MAX;
        let (a, b, c) = (((0x1000, 0x2000), all), ((0x2000, 0x3000), all), ((0x1000, 0x1800), all));
        assert_eq!(last_of_each(&[]), [0usize; 0]);
        assert_eq!(last_of_each(&[a]), [0]);
        assert_eq!(last_of_each(&[a, b, a, c, b, b]), [2, 3, 5]);
        assert_eq!(last_of_each(&[a, c, b]), [0, 1, 2]);
        // A copy's read-back of one level is not another level's.
        let (one, two) = (((0x1000, 0x2000), 0b1), ((0x1000, 0x2000), 0b10));
        assert_eq!(last_of_each(&[one, two, one]), [1, 2]);
    }

    /// A read-back's texels are tiled into the title's allocation, the bytes
    /// no subresource covers staying; one whose allocation went meanwhile is
    /// not written.
    #[test]
    fn a_readback_is_written_unless_its_allocation_went() {
        use leonida_formats::texture::{Desc, Dimension, Layout, Swizzle};
        const OWNER: usize = 0x7e57_bac0;
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 16,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        // The title's texture, and some bytes behind it in the allocation.
        let size = layout.size as usize + 64;
        let mut title = vec![0xEEu8; size];
        let at = title.as_mut_ptr() as usize;
        // Rows of 256 bytes at a pitch of 320 in the read-back buffer.
        let (pitch, rows) = (320usize, 16u32);
        let texels = |seed: usize| -> Vec<u8> { (0..pitch * rows as usize).map(|i| (i * 7 + seed) as u8).collect() };
        let landing = |seed: usize| Landing {
            footprints: vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Width: 64, Height: 16, Depth: 1, RowPitch: pitch as u32, ..Default::default() },
            }],
            rows: vec![rows],
            mips: 1,
            layout: layout.clone(),
            ticket: track(OWNER, at, at + size, false),
            data: texels(seed),
            subs: u64::MAX,
        };
        let expected = |seed: usize, before: &[u8]| {
            let mut tiled = before.to_vec();
            layout.tile(&mut tiled, 0, 0, &texels(seed), pitch, pitch * rows as usize).unwrap();
            tiled
        };
        // (Written behind the vector's back: read the same way.)
        // SAFETY: the vector's bytes, which live to the end of the test.
        let now = || unsafe { std::slice::from_raw_parts(at as *const u8, size) }.to_vec();
        let before = now();
        let first = expected(1, &before);
        assert_ne!(first, before);
        assert_eq!(first[layout.size as usize..], [0xEE; 64], "the bytes behind the texture are no subresource's");
        write(&landing(1));
        assert_eq!(now(), first);
        // Again, into the memory the thread kept; then one whose texture was
        // let go before it is written.
        let second = expected(2, &first);
        assert_ne!(second, first);
        write(&landing(2));
        assert_eq!(now(), second);
        let late = landing(3);
        released(OWNER);
        write(&late);
        assert_eq!(now(), second, "a read-back was written into an allocation that went");
        drop(title);
    }

    #[test]
    fn copy_readbacks_write_changed_pages_across_reused_scratch() {
        use leonida_formats::texture::{Desc, Dimension, Layout, Swizzle};
        const OWNER: usize = 0x7e57_bac1;
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 32,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        })
        .unwrap();
        let size = layout.size as usize; // 8192 bytes (2 pages)
        let mut title = vec![0x11u8; size];
        let at = title.as_mut_ptr() as usize;
        let (pitch, rows) = (256usize, 32u32);
        let make_landing = |data: Vec<u8>| Landing {
            footprints: vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Width: 64, Height: 32, Depth: 1, RowPitch: pitch as u32, ..Default::default() },
            }],
            rows: vec![rows],
            mips: 1,
            layout: layout.clone(),
            ticket: track(OWNER, at, at + size, true),
            data,
            subs: u64::MAX,
        };
        // First copy modifies only page 1; page 0 stays 0x11.
        let mut d1 = vec![0x11u8; size];
        d1[4096..4128].fill(0x22);
        write(&make_landing(d1.clone()));
        // SAFETY: `title` stays live for the duration of the test.
        let snap1 = unsafe { std::slice::from_raw_parts(at as *const u8, size) }.to_vec();
        assert_eq!(snap1, d1);
        // Second copy (reusing thread-local `before`) modifies only page 0; page 1 stays as snap1.
        let mut d2 = d1;
        d2[0..32].fill(0x33);
        write(&make_landing(d2.clone()));
        let snap2 = unsafe { std::slice::from_raw_parts(at as *const u8, size) }.to_vec();
        assert_eq!(snap2, d2);
        drop(title);
    }
}

//! The title's writes into guarded view memory that do not go through a
//! fault that opens the block (`crate::watch`): its bytes are put in through
//! our own view of the same pages (`crate::inplace`), which no guard covers,
//! and the block is told as written (`crate::watch::put_beside`). The block
//! stays read-only, so neither this write nor the block's next taking changes
//! a protection.
//!
//! A change of protection is some 5 us in the game's process, one at a time
//! whoever asks; a frame had 590 write faults, and made as many blocks
//! read-only again (run faults-1). What faults is, by the time spent in it,
//! for a third the title's `memcpy`, and for most of the rest single stores
//! into objects that lie in memory some buffer's copy covers: a flag, a
//! reference count, the link of a free list.
//!
//! - [`import`]: the title's `memcpy`, `memmove` and `memset` are ours
//!   (`LEONIDA_COPY_BESIDE=1`; off unless asked for). They look at the bits
//!   of the blocks they write and go to the runtime's own, but for the parts
//!   that lie in guarded blocks.
//! - [`store`]: a store that faults is done here, and the thread goes on
//!   behind it (`LEONIDA_STORE_BESIDE=1`; off unless asked for). Nothing of
//!   the title's code is known ahead: the instruction is read where it
//!   faulted, and one that is not understood opens the block as before. So
//!   does a block's fifth store since it was taken, and one at a place in the
//!   code most of whose blocks come to that ([`SITES`]): code that fills a
//!   block would fault at every store.

mod decode;

use crate::watch::Beside;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Diagnostics, since the start: copies of the title's that put bytes beside
/// the guards, blocks they did so in, blocks they opened instead; stores done
/// beside the guards, faulting stores not understood, and blocks opened
/// because too many came; stores and parts of copies that left the memory as
/// it was, and were not made; descriptors copied onto themselves.
pub(crate) static DONE: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

fn add(what: usize) {
    DONE[what].fetch_add(1, Relaxed);
}

/// A switch that is off unless its variable is `1` (or `LEONIDA_AB` names it:
/// on and off while the title runs).
macro_rules! asked_for {
    ($name:literal) => {{
        static ASKED: std::sync::OnceLock<Result<bool, u32>> = std::sync::OnceLock::new();
        let asked = ASKED.get_or_init(|| {
            #[cfg(feature = "diagnostics")]
            if let Some(bit) = crate::ab::bit($name) {
                return Err(bit);
            }
            Ok(std::env::var_os($name).is_some_and(|v| v == "1"))
        });
        match *asked {
            Ok(on) => on,
            #[cfg(feature = "diagnostics")]
            Err(bit) => crate::ab::on(bit),
            #[cfg(not(feature = "diagnostics"))]
            Err(_) => false,
        }
    }};
}

fn copies_on() -> bool {
    #[cfg(test)]
    if ON_IN_TEST.get() {
        return true;
    }
    asked_for!("LEONIDA_COPY_BESIDE")
}

fn stores_on() -> bool {
    #[cfg(test)]
    if ON_IN_TEST.get() {
        return true;
    }
    asked_for!("LEONIDA_STORE_BESIDE")
}

#[cfg(test)]
thread_local! {
    /// Both, for this thread's writes.
    pub(crate) static ON_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The runtime's own `memcpy`, `memmove` and `memset`.
static REAL: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

type Copy = unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8;
type Set = unsafe extern "system-unwind" fn(*mut u8, i32, usize) -> *mut u8;

/// What the title's import of `name`, which the host has at `address`, is
/// bound to.
pub fn import(name: &str, address: usize) -> usize {
    let (which, ours) = match name {
        "memcpy" => (0, copy as *const () as usize),
        "memmove" => (1, shift as *const () as usize),
        "memset" => (2, set as *const () as usize),
        _ => return address,
    };
    #[cfg(feature = "diagnostics")]
    let on = crate::ab::bit("LEONIDA_COPY_BESIDE").is_some() || copies_on();
    #[cfg(not(feature = "diagnostics"))]
    let on = copies_on();
    if !on {
        return address;
    }
    REAL[which].store(address, Relaxed);
    ours
}

#[cfg(test)]
pub(crate) fn copy_for_test(real: usize) -> usize {
    REAL[0].store(real, Relaxed);
    copy as *const () as usize
}

/// The most a block takes of copies beside its guard before it is opened; a
/// store counts as [`A_STORE`].
pub(crate) const MOST: u32 = 32;
const A_STORE: u32 = 8;

unsafe extern "system-unwind" fn copy(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the title's copy, as it asked for it, by the function it asked.
    unsafe { copied(to, from, n, REAL[0].load(Relaxed)) }
}

unsafe extern "system-unwind" fn shift(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    // SAFETY: as above.
    unsafe { copied(to, from, n, REAL[1].load(Relaxed)) }
}

/// # Safety
/// `real` copies as `memcpy` (or `memmove`) does, `to`, `from` and `n` are
/// the title's.
#[inline]
unsafe fn copied(to: *mut u8, from: *const u8, n: usize, real: usize) -> *mut u8 {
    // SAFETY: the host's function, noted by `import` before the title ran.
    let real: Copy = unsafe { std::mem::transmute(real) };
    if n == 0 || !crate::watch::guards_any(to as usize, n) || !copies_on() || overlap(to as usize, from as usize, n) {
        // SAFETY: by the caller.
        return unsafe { real(to, from, n) };
    }
    let same = |at: usize, offset: usize, len: usize| {
        // SAFETY: both are the title's, the one read-only by our hand, the other read by it next.
        unsafe { std::slice::from_raw_parts(at as *const u8, len) == std::slice::from_raw_parts(from.add(offset), len) }
    };
    in_pieces(to as usize, n, same, |at, offset, len| {
        // SAFETY: a part of what the title asked for; or the same bytes at
        // our view of the pages.
        unsafe { real(at as *mut u8, from.add(offset), len) };
    });
    to
}

unsafe extern "system-unwind" fn set(to: *mut u8, byte: i32, n: usize) -> *mut u8 {
    // SAFETY: as in `copied`.
    let real: Set = unsafe { std::mem::transmute(REAL[2].load(Relaxed)) };
    if n == 0 || !crate::watch::guards_any(to as usize, n) || !copies_on() {
        // SAFETY: the title's, as it asked for it.
        return unsafe { real(to, byte, n) };
    }
    let same = |at: usize, _: usize, len: usize| {
        // SAFETY: the title's, read-only by our hand.
        unsafe { std::slice::from_raw_parts(at as *const u8, len) }.iter().all(|&there| there == byte as u8)
    };
    in_pieces(to as usize, n, same, |at, _, len| {
        // SAFETY: as in `copied`.
        unsafe { real(at as *mut u8, byte, len) };
    });
    to
}

/// Bytes of the title's that we put into its memory for it (a descriptor it
/// has copied): as a copy of its own, but what is there already is never
/// written (`LEONIDA_SAME_RECORDS=0`: always).
///
/// # Safety
/// `[from, from + n)` and `[to, to + n)` are the title's.
pub(crate) unsafe fn put(to: *mut u8, from: *const u8, n: usize) {
    // SAFETY: by the caller.
    unsafe {
        let there = || std::slice::from_raw_parts(to.cast_const(), n) == std::slice::from_raw_parts(from, n);
        if crate::toggled!("LEONIDA_SAME_RECORDS") && there() {
            add(8);
            return;
        }
        if n == 0 || !copies_on() || !crate::watch::guards_any(to as usize, n) || overlap(to as usize, from as usize, n) {
            std::ptr::copy(from, to, n);
            return;
        }
        in_pieces(to as usize, n, |_, _, _| false, |at, offset, len| std::ptr::copy_nonoverlapping(from.add(offset), at as *mut u8, len));
    }
}

/// Whether the two ranges meet, if only in a block (of which only one might
/// be written at another address).
fn overlap(to: usize, from: usize, n: usize) -> bool {
    const BLOCK: usize = crate::watch::PAGE;
    let (first, last) = (to / BLOCK * BLOCK, to.saturating_add(n).next_multiple_of(BLOCK));
    from < last && first < from.saturating_add(n)
}

/// Does `[to, to + n)` block by block: `put(at, offset, len)` with the
/// address to write at, the title's or ours.
///
/// What is there already (`same`, of a part in one guarded block) is not
/// written.
fn in_pieces(to: usize, n: usize, same: impl Fn(usize, usize, usize) -> bool, put: impl Fn(usize, usize, usize)) {
    const BLOCK: usize = crate::watch::PAGE;
    add(0);
    let mut offset = 0;
    while offset < n {
        let at = to + offset;
        let len = (BLOCK - at % BLOCK).min(n - offset);
        if crate::watch::guards_any(at, len) {
            if same(at, offset, len) {
                add(7);
                offset += len;
                continue;
            }
            match crate::watch::put_beside(at / BLOCK, 1, |delta| put(at.wrapping_add(delta), offset, len)) {
                Beside::Done => {
                    add(1);
                    offset += len;
                    continue;
                }
                // Opened with no fault: the next copies here are plain ones.
                _ => crate::watch::opened_for_writing(at),
            }
            add(2);
        }
        put(at, offset, len);
        offset += len;
    }
}

/// Places of the title's code whose stores faulted, by a hash of the address:
/// the stores done beside the guards (the low half) and the blocks that had
/// too many of them (the high half).
static SITES: [AtomicU64; 1 << 10] = [const { AtomicU64::new(0) }; 1 << 10];

fn site(rip: usize) -> &'static AtomicU64 {
    &SITES[(rip as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize >> 54 & 1023]
}

/// Whether a site's stores come one to a block, as far as is known.
fn sparse(counts: u64) -> bool {
    let (done, full) = (counts & 0xffff_ffff, counts >> 32);
    full < 4 || full * 12 < done
}

/// Faulting stores by their place in the title's code: the place, and how
/// many left the memory as it was (the low half) or did not (the high one).
static LEARNED: [(AtomicUsize, AtomicU64); 1 << 9] = [const { (AtomicUsize::new(0), AtomicU64::new(0)) }; 1 << 9];

/// A store at `rip` would leave the memory as it is, or not. With
/// `LEONIDA_WRITE_SITES=<file>`, a place that can be made to look first
/// (`can_look`) and mostly left it is written into that file behind the
/// executable's PE identity header, for the next start
/// (`leonida_loader::write_sites`).
fn learn(rip: usize, same: bool, can_look: bool) {
    let slot = &LEARNED[(rip as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize >> 55 & 511];
    let there = slot.0.compare_exchange(0, rip, Relaxed, Relaxed).unwrap_or_else(|there| there);
    if there != 0 && there != rip {
        return;
    }
    let counts = slot.1.fetch_add(if same { 1 } else { 1 << 32 }, Relaxed);
    let (stayed, changed) = (counts & 0xffff_ffff, counts >> 32);
    if !same || !can_look || stayed != 256 || changed * 4 > stayed {
        return;
    }
    let Some(file) = std::env::var_os("LEONIDA_WRITE_SITES") else {
        return;
    };
    // (Not here, under a fault of the title's.)
    std::thread::spawn(move || {
        let Some((image, offset, identity)) = place_and_identity(rip) else {
            return;
        };
        if matches!(record_site(std::path::Path::new(&file), &image, &identity, offset), Ok(true)) {
            tracing::info!(
                image,
                offset = format_args!("{offset:#x}"),
                stayed,
                changed,
                "a write of the title's that mostly changes nothing, noted"
            );
        }
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PeIdentity {
    timestamp: u32,
    size_of_image: u32,
    text_blake3: [u8; 32],
}

impl PeIdentity {
    fn from_pe_bytes(bytes: &[u8]) -> Option<Self> {
        const DOS_E_LFANEW: usize = 0x3c;
        const MACHINE_AMD64: u16 = 0x8664;
        const PE32_PLUS_MAGIC: u16 = 0x020b;
        const OPT_SIZE_OF_IMAGE: usize = 56;
        const SECTION_HEADER_SIZE: usize = 40;
        const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
        const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;

        let read_u16 = |b: &[u8], at: usize| -> Option<u16> {
            Some(u16::from_le_bytes(b.get(at..at.checked_add(2)?)?.try_into().ok()?))
        };
        let read_u32 = |b: &[u8], at: usize| -> Option<u32> {
            Some(u32::from_le_bytes(b.get(at..at.checked_add(4)?)?.try_into().ok()?))
        };

        if bytes.get(0..2) != Some(b"MZ") {
            return None;
        }
        let lfanew = read_u32(bytes, DOS_E_LFANEW)? as usize;
        if bytes.get(lfanew..lfanew.checked_add(4)?) != Some(b"PE\0\0") {
            return None;
        }
        let fh = lfanew.checked_add(4)?;
        if read_u16(bytes, fh)? != MACHINE_AMD64 {
            return None;
        }
        let num_sections = read_u16(bytes, fh.checked_add(2)?)? as usize;
        if num_sections == 0 || num_sections > 96 {
            return None;
        }
        let timestamp = read_u32(bytes, fh.checked_add(4)?)?;
        let opt_size = read_u16(bytes, fh.checked_add(16)?)? as usize;
        if opt_size < 112 {
            return None;
        }
        let opt = fh.checked_add(20)?;
        if read_u16(bytes, opt)? != PE32_PLUS_MAGIC {
            return None;
        }
        let size_of_image = read_u32(bytes, opt.checked_add(OPT_SIZE_OF_IMAGE)?)?;
        if size_of_image == 0 {
            return None;
        }
        let sec_table = opt.checked_add(opt_size)?;
        let mut hasher = blake3::Hasher::new();
        let mut code_sections = 0usize;
        for i in 0..num_sections {
            let sec_off = sec_table.checked_add(i.checked_mul(SECTION_HEADER_SIZE)?)?;
            let sec = bytes.get(sec_off..sec_off.checked_add(SECTION_HEADER_SIZE)?)?;
            let name = &sec[0..8];
            let virtual_size = read_u32(sec, 8)?;
            let virtual_address = read_u32(sec, 12)?;
            let size_of_raw_data = read_u32(sec, 16)?;
            let pointer_to_raw_data = read_u32(sec, 20)?;
            let characteristics = read_u32(sec, 36)?;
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
            let start = pointer_to_raw_data as usize;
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
        Some(Self {
            timestamp,
            size_of_image,
            text_blake3: *hasher.finalize().as_bytes(),
        })
    }

    fn header_line(&self, image: &str) -> String {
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

    fn parse_header_line(line: &str) -> Option<(String, Self)> {
        let parse_u32 = |s: &str| -> Option<u32> {
            let h = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
            (!h.is_empty() && h.len() <= 8).then(|| u32::from_str_radix(h, 16).ok())?
        };
        let mut words = line.split_whitespace();
        if words.next()? != "#" || words.next()? != "leonida-write-sites" || words.next()? != "v1" {
            return None;
        }
        let image = words.next()?;
        if image.is_empty() {
            return None;
        }
        let timestamp = parse_u32(words.next()?.strip_prefix("timestamp=")?)?;
        let size_of_image = parse_u32(words.next()?.strip_prefix("size=")?)?;
        if size_of_image == 0 {
            return None;
        }
        let hash_hex = words.next()?.strip_prefix("text_blake3=")?;
        if hash_hex.len() != 64 || words.next().is_some() {
            return None;
        }
        let mut text_blake3 = [0u8; 32];
        for (i, slot) in text_blake3.iter_mut().enumerate() {
            *slot = u8::from_str_radix(hash_hex.get(i * 2..i * 2 + 2)?, 16).ok()?;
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

fn record_site(
    path: &std::path::Path,
    image: &str,
    identity: &PeIdentity,
    offset: usize,
) -> std::io::Result<bool> {
    use std::sync::Mutex;
    static FILE_LOCK: Mutex<()> = Mutex::new(());
    struct ImageSection {
        image: String,
        identity: PeIdentity,
        offsets: Vec<usize>,
        valid: bool,
    }

    let is_hdr = |t: &str| {
        let mut w = t.split_whitespace();
        w.next() == Some("#") && w.next() == Some("leonida-write-sites")
    };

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
            if is_hdr(trimmed) {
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
                    None => corrupt_header_seen = true,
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

fn module_info(address: usize) -> Option<(usize, std::path::PathBuf, String)> {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    const FLAGS: u32 =
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    let mut module = std::ptr::null_mut();
    // SAFETY: queries the module containing `address` without changing its reference count.
    if unsafe { GetModuleHandleExW(FLAGS, address as *const u16, &mut module) } == 0 {
        return None;
    }
    let mut buf = vec![0u16; 1024];
    loop {
        // SAFETY: `module` is a live module handle and `buf` holds `buf.len()` writable `u16`s.
        let n = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if n == 0 {
            return None;
        }
        if n < buf.len() {
            let path = std::path::PathBuf::from(OsString::from_wide(&buf[..n]));
            let file = path.file_name()?.to_string_lossy().into_owned();
            return (!file.is_empty()).then_some((module as usize, path, file));
        }
        buf.resize(buf.len().checked_mul(2)?, 0);
    }
}

fn place_and_identity(address: usize) -> Option<(String, usize, PeIdentity)> {
    use std::sync::Mutex;
    static CACHE: Mutex<Vec<(usize, PeIdentity)>> = Mutex::new(Vec::new());
    let (base, path, file) = module_info(address)?;
    let offset = address.checked_sub(base)?;
    if let Some(&(_, id)) = CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|&&(b, _)| b == base)
    {
        return Some((file, offset, id));
    }
    let bytes = std::fs::read(path).ok()?;
    let id = PeIdentity::from_pe_bytes(&bytes)?;
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if !cache.iter().any(|&(b, _)| b == base) {
        cache.push((base, id));
    }
    Some((file, offset, id))
}

/// The file name of the image `address` is in, and where in it.
#[cfg(feature = "diagnostics")]
fn place(address: usize) -> Option<(String, usize)> {
    let (base, _, file) = module_info(address)?;
    Some((file, address.checked_sub(base)?))
}

/// The places with the most faulting stores, for the log: offset in its
/// image, how many left the memory as it was, how many did not.
#[cfg(feature = "diagnostics")]
pub(crate) fn busiest() -> String {
    let mut all: Vec<(u64, u64, usize)> = LEARNED
        .iter()
        .map(|(rip, counts)| (counts.load(Relaxed), rip.load(Relaxed)))
        .filter(|s| s.1 != 0)
        .map(|(counts, rip)| (counts & 0xffff_ffff, counts >> 32, rip))
        .collect();
    all.sort_unstable_by_key(|s| std::cmp::Reverse(s.0 + s.1));
    let of = |&(stayed, changed, rip): &(u64, u64, usize)| {
        let (image, offset) = place(rip).unwrap_or_default();
        format!("{}+{offset:x} {stayed}/{changed}", image.chars().skip(14).take(4).collect::<String>())
    };
    all.iter().take(16).map(of).collect::<Vec<_>>().join(", ")
}

/// Does the store that faulted at `at`, a byte of a guarded block, beside the
/// guards; `false` if it is to open the block (and nothing was done).
pub(crate) fn store(context: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, at: usize) -> bool {
    if !stores_on() {
        return false;
    }
    let rip = context.Rip as usize;
    let site = site(rip);
    let counts = site.load(Relaxed);
    let mut code = [0u8; 15];
    // (To the end of the page if the next is not there.)
    let left = 4096 - rip % 4096;
    let there = crate::host::read_into(rip as *const u8, &mut code) || {
        let n = left.min(15);
        n < 15 && crate::host::read_into(rip as *const u8, &mut code[..n])
    };
    let Some(store) = there.then(|| decode::store(&code, context)).flatten() else {
        add(4);
        return false;
    };
    const BLOCK: usize = crate::watch::PAGE;
    let end = store.at.wrapping_add(store.size);
    if !(store.at..end).contains(&at) || store.at / BLOCK != (end - 1) / BLOCK {
        add(4);
        return false;
    }
    // SAFETY: a guarded block's, which can be read.
    if let Some((same, flags)) = unsafe { store.same(context) } {
        learn(rip, same, store.can_look(&code));
        if same && crate::watch::nothing_put(store.at / BLOCK) {
            context.EFlags = flags;
            context.Rip += store.len as u64;
            add(6);
            return true;
        }
    }
    if !sparse(counts) {
        // Looked at anew some time.
        if site.fetch_add(1 << 32, Relaxed) >> 32 > 4096 {
            site.store(0, Relaxed);
        }
        return false;
    }
    let mut done = false;
    let put = crate::watch::put_beside(store.at / BLOCK, A_STORE, |delta| {
        // SAFETY: the bytes the title is storing to, at our view of them.
        done = unsafe { store.run(context, store.at.wrapping_add(delta)) };
    });
    if put != Beside::Done {
        if put == Beside::Full {
            site.fetch_add(1 << 32, Relaxed);
            add(5);
        }
        return false;
    }
    if !done {
        // (A locked one that is not aligned: told as written for nothing.)
        add(4);
        return false;
    }
    context.Rip += store.len as u64;
    site.fetch_add(1, Relaxed);
    add(3);
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Stored, rip, at / BLOCK, 0);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_pe_file(timestamp: u32, size_of_image: u32, code: &[u8]) -> Vec<u8> {
        const LFANEW: usize = 0x40;
        const OPT_SIZE: usize = 0xf0;
        const RAW_OFFSET: usize = 0x200;
        let raw_size = code.len().max(1).next_multiple_of(0x200);
        let mut file = vec![0u8; RAW_OFFSET + raw_size];
        file[0..2].copy_from_slice(b"MZ");
        file[0x3c..0x40].copy_from_slice(&(LFANEW as u32).to_le_bytes());
        file[LFANEW..LFANEW + 4].copy_from_slice(b"PE\0\0");
        let fh = LFANEW + 4;
        file[fh..fh + 2].copy_from_slice(&0x8664u16.to_le_bytes());
        file[fh + 2..fh + 4].copy_from_slice(&1u16.to_le_bytes());
        file[fh + 4..fh + 8].copy_from_slice(&timestamp.to_le_bytes());
        file[fh + 16..fh + 18].copy_from_slice(&(OPT_SIZE as u16).to_le_bytes());
        file[fh + 18..fh + 20].copy_from_slice(&0x0022u16.to_le_bytes());
        let opt = fh + 20;
        file[opt..opt + 2].copy_from_slice(&0x020bu16.to_le_bytes());
        file[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
        file[opt + 60..opt + 64].copy_from_slice(&(RAW_OFFSET as u32).to_le_bytes());
        let sec = opt + OPT_SIZE;
        file[sec..sec + 5].copy_from_slice(b".text");
        file[sec + 8..sec + 12].copy_from_slice(&(code.len() as u32).to_le_bytes());
        file[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        file[sec + 16..sec + 20].copy_from_slice(&(raw_size as u32).to_le_bytes());
        file[sec + 20..sec + 24].copy_from_slice(&(RAW_OFFSET as u32).to_le_bytes());
        file[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
        file[RAW_OFFSET..RAW_OFFSET + code.len()].copy_from_slice(code);
        file
    }

    #[test]
    fn sites_that_fill_blocks_are_told_from_others() {
        assert!(sparse(0) && sparse(1000) && sparse(3 << 32));
        assert!(!sparse(4 << 32 | 16) && sparse(4 << 32 | 60));
    }

    #[test]
    fn copies_that_meet_are_left_to_the_runtime() {
        const B: usize = crate::watch::PAGE;
        assert!(overlap(10 * B + 5, 10 * B + 900, 8), "in one block");
        assert!(!overlap(10 * B + 5, 12 * B, 8) && !overlap(10 * B, 9 * B, B));
        assert!(overlap(10 * B, 9 * B, B + 1));
    }

    #[test]
    fn recorded_sites_carry_pe_identity_and_replace_stale_headers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("write-sites.txt");
        let code_v1 = [0x49, 0x89, 0xc9, 0x41, 0x80, 0x49, 0x31, 0x80, 0xc3];
        let code_v2 = [0x49, 0x89, 0xc9, 0x41, 0x80, 0x49, 0x31, 0x40, 0xc3];
        let id_v1 = PeIdentity::from_pe_bytes(&synthetic_pe_file(0x65ab_cdef, 0x2000, &code_v1)).unwrap();
        let id_v2 = PeIdentity::from_pe_bytes(&synthetic_pe_file(0x65ab_cdf0, 0x2000, &code_v2)).unwrap();

        std::fs::write(&path, "sample.dll 1001\n").unwrap();
        assert!(record_site(&path, "sample.dll", &id_v1, 0x1003).unwrap());
        assert!(!record_site(&path, "sample.dll", &id_v1, 0x1003).unwrap());
        let first = std::fs::read_to_string(&path).unwrap();
        assert_eq!(first, format!("{}\nsample.dll 1003\n", id_v1.header_line("sample.dll")));

        assert!(record_site(&path, "sample.dll", &id_v2, 0x1008).unwrap());
        let second = std::fs::read_to_string(&path).unwrap();
        assert_eq!(second, format!("{}\nsample.dll 1008\n", id_v2.header_line("sample.dll")));
    }
}

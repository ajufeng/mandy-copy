//! Skipping the title's Bink movies on request (`LEONIDA_SKIP_BINK`).
//!
//! - unset, empty or `0`: nothing changes, and no import is bound anew;
//! - `1`: the movies that play once (logos, the intro) are skipped;
//! - `all`: the looping ones too (menu backgrounds, which then stay dark).
//!
//! The title's own Bink DLL still opens every movie. What changes is the
//! handful of exports a player loop calls on a movie that is open: for a
//! skipped movie they no longer reach the DLL, and the movie is put on its
//! last frame, so the title's own end-of-movie check closes it on the next
//! pass of its loop. Opening, closing, buffers, sound and the decoding
//! threads stay the DLL's.
//!
//! Every export wrapped takes the movie handle first and at most three more
//! integer or pointer arguments, so one wrapper shape passes the four
//! argument registers on unchanged. A movie is decided once, when one of
//! these is first called for it: by then `BinkSetWillLoop` has set its
//! looping flag for good.
//!
//! Imports the loader binds go through [`SkipMovies`]: the executable's and
//! its DLLs' at startup, and those of DLLs the title loads later. An export
//! the title looks up with `GetProcAddress` is not wrapped.
//!
//! The technique is from fxceless/victory-fork (pull request 613, by
//! C-GDev), as carried by trustno1-coder/VIctory-NVIDIA and
//! lobomfz/VIctory-xmem (`VICTORY_SKIP_BINK`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use leonida_loader::{ImportResolver, Provenance, Resolution};
use leonida_pe::ImportSymbol;

/// Which movies are skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Mode {
    Off,
    /// The movies that do not loop.
    Once,
    /// Every movie.
    All,
}

/// `LEONIDA_SKIP_BINK`'s value as a [`Mode`]; anything unknown is [`Mode::Off`].
fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("" | "0") => Mode::Off,
        Some("1") => Mode::Once,
        Some(v) if v.eq_ignore_ascii_case("all") => Mode::All,
        Some(v) => {
            tracing::warn!(
                value = v,
                "LEONIDA_SKIP_BINK: expected 1 or all; no movie is skipped"
            );
            Mode::Off
        }
    }
}

/// The first fields of the structure a Bink handle (`HBINK`) points at, as
/// the Bink SDK's public header lays them out.
#[repr(C)]
#[allow(dead_code)] // the layout: not every field is read
struct Head {
    width: u32,
    height: u32,
    frames: u32,
    /// The frame on show, counted from 1.
    frame_num: u32,
    last_frame_num: u32,
    frame_rate: u32,
    frame_rate_div: u32,
    read_error: u32,
    open_flags: u32,
}
const _: () = assert!(std::mem::offset_of!(Head, open_flags) == 0x20);

/// `open_flags` bit of a movie that starts again after its last frame
/// (`BINKWILLLOOP`).
const WILL_LOOP: u32 = 0x80;

type Export = extern "system" fn(*mut Head, usize, usize, usize) -> usize;

/// One wrapped export: its name and the wrapper bound in its place.
struct Wrapped {
    name: &'static str,
    wrapper: Export,
}

/// Slot of `BinkClose` in [`WRAPPED`], which forgets the movie.
const CLOSE: usize = 0;

/// The wrapped exports; a wrapper's slot here is the index its macro names.
const WRAPPED: [Wrapped; 9] = [
    Wrapped {
        name: "BinkClose",
        wrapper: close,
    },
    Wrapped {
        name: "BinkWait",
        wrapper: wait,
    },
    Wrapped {
        name: "BinkShouldSkip",
        wrapper: should_skip,
    },
    Wrapped {
        name: "BinkDoFrame",
        wrapper: do_frame,
    },
    Wrapped {
        name: "BinkDoFrameAsync",
        wrapper: do_frame_async,
    },
    Wrapped {
        name: "BinkDoFrameAsyncMulti",
        wrapper: do_frame_async_multi,
    },
    Wrapped {
        name: "BinkDoFrameAsyncWait",
        wrapper: do_frame_async_wait,
    },
    Wrapped {
        name: "BinkNextFrame",
        wrapper: next_frame,
    },
    Wrapped {
        name: "BinkGoto",
        wrapper: goto,
    },
];

/// The DLL's own address of each export in [`WRAPPED`]; 0 until bound.
static REAL: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];
/// The [`Mode`] the wrappers were bound with.
static BOUND_MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
/// The open movies seen so far, by handle, and whether each is skipped.
static SEEN: Mutex<Option<HashMap<usize, bool>>> = Mutex::new(None);

/// The address an import `dll!name` that resolved to `address` is bound to:
/// a wrapper when `LEONIDA_SKIP_BINK` asks for skipping and it is one of the
/// wrapped Bink exports, else `address` itself.
pub fn wrap(dll: &str, name: &str, address: usize) -> usize {
    static MODE: OnceLock<Mode> = OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("LEONIDA_SKIP_BINK").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(?mode, "Bink movies are skipped (LEONIDA_SKIP_BINK)");
        }
        mode
    });
    wrap_in(mode, dll, name, address)
}

fn wrap_in(mode: Mode, dll: &str, name: &str, address: usize) -> usize {
    let bink = dll.get(..4).is_some_and(|s| s.eq_ignore_ascii_case("bink"));
    if mode == Mode::Off || !bink || address == 0 {
        return address;
    }
    let Some(slot) = WRAPPED.iter().position(|w| w.name == name) else {
        return address;
    };
    // The wrappers forward to one DLL: the first one bound.
    let first = REAL[slot].compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
    if first.is_err_and(|kept| kept != address) {
        tracing::warn!(dll, name, "a second Bink DLL: its movies are not skipped");
        return address;
    }
    BOUND_MODE.store(mode as u8, Ordering::Relaxed);
    tracing::debug!(dll, name, "Bink export bound to the movie skipper");
    WRAPPED[slot].wrapper as usize
}

/// Calls the DLL's own export in slot `slot` of [`WRAPPED`].
fn real(slot: usize, movie: *mut Head, a: usize, b: usize, c: usize) -> usize {
    let address = REAL[slot].load(Ordering::Acquire);
    // SAFETY: a wrapper is bound only after its slot holds the DLL's export,
    // and every wrapped export has the `Export` shape (see the module
    // comment).
    let export = unsafe { std::mem::transmute::<usize, Export>(address) };
    export(movie, a, b, c)
}

fn seen() -> MutexGuard<'static, Option<HashMap<usize, bool>>> {
    SEEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether `movie` is skipped, decided when it is first seen. A skipped
/// movie is put (back) on its last frame.
fn skipped(movie: *mut Head) -> bool {
    if movie.is_null() {
        return false;
    }
    let mut seen = seen();
    let skip = *seen
        .get_or_insert_with(HashMap::new)
        .entry(movie as usize)
        .or_insert_with(|| {
            // SAFETY: the title passes the handle its Bink DLL opened, which
            // points at a structure that starts with `Head`.
            let head = unsafe { &*movie };
            let looping = head.open_flags & WILL_LOOP != 0;
            let skip = head.frames > 0
                && (!looping || BOUND_MODE.load(Ordering::Relaxed) == Mode::All as u8);
            tracing::info!(
                width = head.width,
                height = head.height,
                frames = head.frames,
                looping,
                skip,
                "Bink movie"
            );
            skip
        });
    if skip {
        // SAFETY: as above. The DLL no longer runs for this movie until it
        // is closed; the title reads these two fields.
        unsafe {
            let last = (*movie).frames;
            (*movie).frame_num = last;
            (*movie).last_frame_num = last;
        }
    }
    skip
}

extern "system" fn close(movie: *mut Head, a: usize, b: usize, c: usize) -> usize {
    if let Some(seen) = seen().as_mut() {
        seen.remove(&(movie as usize));
    }
    real(CLOSE, movie, a, b, c)
}

/// The wrapper of the export in slot `$slot`: `$answer` for a skipped movie,
/// the DLL's own result for any other.
macro_rules! skipping {
    ($name:ident, $slot:literal, $answer:literal) => {
        extern "system" fn $name(movie: *mut Head, a: usize, b: usize, c: usize) -> usize {
            if skipped(movie) {
                return $answer;
            }
            real($slot, movie, a, b, c)
        }
    };
}

// A skipped movie never waits for its next frame and has none to skip; its
// decodes finish at once (an asynchronous one reports itself started and
// done); it neither advances nor seeks off its last frame.
skipping!(wait, 1, 0);
skipping!(should_skip, 2, 0);
skipping!(do_frame, 3, 0);
skipping!(do_frame_async, 4, 1);
skipping!(do_frame_async_multi, 5, 1);
skipping!(do_frame_async_wait, 6, 1);
skipping!(next_frame, 7, 0);
skipping!(goto, 8, 0);

/// Resolves through `inner`, binding the title's Bink exports to the
/// wrappers of this module when `LEONIDA_SKIP_BINK` asks for it.
pub struct SkipMovies<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for SkipMovies<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match (self.inner.resolve(dll, symbol), symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap(dll, name, address),
                provenance: Provenance::Title,
            },
            (resolved, _) => resolved,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("")), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::Once);
        assert_eq!(parse_mode(Some("all")), Mode::All);
        assert_eq!(parse_mode(Some(" ALL ")), Mode::All);
        assert_eq!(parse_mode(Some("yes")), Mode::Off);
    }

    static DLL_CALLS: AtomicUsize = AtomicUsize::new(0);
    static DLL_CLOSES: AtomicUsize = AtomicUsize::new(0);

    extern "system" fn dll_wait(_: *mut Head, _: usize, _: usize, _: usize) -> usize {
        DLL_CALLS.fetch_add(1, Ordering::Relaxed);
        7
    }

    extern "system" fn dll_next(movie: *mut Head, _: usize, _: usize, _: usize) -> usize {
        DLL_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the test's own movie.
        unsafe { (*movie).frame_num += 1 };
        0
    }

    extern "system" fn dll_close(_: *mut Head, _: usize, _: usize, _: usize) -> usize {
        DLL_CLOSES.fetch_add(1, Ordering::Relaxed);
        0
    }

    fn movie(frames: u32, open_flags: u32) -> Box<Head> {
        Box::new(Head {
            width: 1920,
            height: 1080,
            frames,
            frame_num: 1,
            last_frame_num: 0,
            frame_rate: 30,
            frame_rate_div: 1,
            read_error: 0,
            open_flags,
        })
    }

    // The bound exports are global, so the whole sequence is one test.
    #[test]
    fn skips_the_asked_movies_and_forwards_the_rest() {
        let bind = |mode, dll: &str, name: &str, export: Export| -> Export {
            let address = wrap_in(mode, dll, name, export as usize);
            // SAFETY: `export` itself or a wrapper of the same shape.
            unsafe { std::mem::transmute::<usize, Export>(address) }
        };
        let dll = "Bink2Scarlett.dll";
        // Off, another DLL, or an export that is not wrapped: as resolved.
        assert_eq!(wrap_in(Mode::Off, dll, "BinkWait", 0x1000), 0x1000);
        assert_eq!(wrap_in(Mode::All, "game.dll", "BinkWait", 0x1000), 0x1000);
        assert_eq!(wrap_in(Mode::All, dll, "BinkGetRects", 0x1000), 0x1000);

        let wait = bind(Mode::Once, dll, "BinkWait", dll_wait);
        let next = bind(Mode::Once, dll, "BinkNextFrame", dll_next);
        let close = bind(Mode::Once, dll, "BinkClose", dll_close);
        let decode = bind(Mode::Once, dll, "BinkDoFrameAsyncMulti", dll_wait);
        assert_ne!(wait as usize, dll_wait as *const () as usize);
        // A second Bink DLL keeps its own exports.
        assert_eq!(
            wrap_in(Mode::Once, "bink2other.dll", "BinkWait", 0x2000),
            0x2000
        );

        // A movie that plays once is on its last frame at its first wait and
        // stays there; the DLL sees it again only to close it.
        let mut intro = movie(300, 0);
        let intro_at: *mut Head = &mut *intro;
        assert_eq!(wait(intro_at, 0, 0, 0), 0);
        assert_eq!((intro.frame_num, intro.last_frame_num), (300, 300));
        assert_eq!(decode(intro_at, 0, 0, 0), 1);
        assert_eq!(next(intro_at, 0, 0, 0), 0);
        assert_eq!(intro.frame_num, 300);
        assert_eq!(DLL_CALLS.load(Ordering::Relaxed), 0);

        // A looping one plays on.
        let mut menu = movie(120, WILL_LOOP);
        let menu_at: *mut Head = &mut *menu;
        assert_eq!(wait(menu_at, 0, 0, 0), 7);
        next(menu_at, 0, 0, 0);
        assert_eq!(menu.frame_num, 2);
        assert_eq!(DLL_CALLS.load(Ordering::Relaxed), 2);

        close(intro_at, 0, 0, 0);
        close(menu_at, 0, 0, 0);
        assert_eq!(DLL_CLOSES.load(Ordering::Relaxed), 2);
        assert!(seen().as_ref().is_some_and(HashMap::is_empty));

        // With `all` a looping movie is skipped too.
        bind(Mode::All, dll, "BinkWait", dll_wait);
        let mut menu = movie(120, WILL_LOOP);
        let menu_at: *mut Head = &mut *menu;
        assert_eq!(wait(menu_at, 0, 0, 0), 0);
        assert_eq!(menu.frame_num, 120);
        close(menu_at, 0, 0, 0);
        // A null handle (an open that failed) goes to the DLL.
        assert_eq!(wait(std::ptr::null_mut(), 0, 0, 0), 7);
    }
}

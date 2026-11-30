//! What the panel shows that is known elsewhere, published in atomics (no
//! lock; relaxed: the panel reads them twice a second, and a figure a frame
//! old is as good). The two hooks outside this module ([`upscaled`],
//! [`builder_ran`]) do nothing but load the mode while the panel is hidden.
//! - [`upscaled`]: a FidelityFX upscale call of the title answered by DLSS
//!   or the stretch (`crate::list::upscale_now`), or passed on to the
//!   title's own FidelityFX (`crate::list::upscale_passed_on`, from
//!   `leonida-hle`'s `ffxDispatch`): how it went and the render size the
//!   title gave in it (`ffxDispatchDescUpscale`'s), in one word so that the
//!   two always agree; a call that is neither is not counted;
//! - [`builder_ran`]: a stage of the ray-tracing structure builder let run
//!   (`crate::draw`, at a dispatch);
//! - [`presented`]: the picture presented, what it is drawn onto and the
//!   window, by the presenting thread while the panel is shown, and only when
//!   one of them changes.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::{Mode, Size};

/// How the title's last upscale call went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Upscaled {
    None,
    Dlss,
    Stretch,
    /// Passed on to the title's own FidelityFX upscale (its `ffxDispatch`).
    Left,
}

/// Upscale calls so far, and the last one ([`pack_upscale`]).
static UPSCALES: AtomicU64 = AtomicU64::new(0);
static UPSCALE: AtomicU64 = AtomicU64::new(0);
/// Stages of the ray-tracing structure builder let run while the panel was shown.
static BUILT: AtomicU64 = AtomicU64::new(0);

/// The picture presented, the buffer the panel is laid on, its format, and
/// the window shown.
static PICTURE: AtomicU64 = AtomicU64::new(0);
static TARGET: AtomicU64 = AtomicU64::new(0);
static FORMAT: AtomicU32 = AtomicU32::new(0);
static WINDOW: AtomicUsize = AtomicUsize::new(0);

fn pack((w, h): Size) -> u64 {
    u64::from(w) << 32 | u64::from(h)
}

fn unpack(v: u64) -> Size {
    ((v >> 32) as u32, v as u32)
}

/// How an upscale went and its render size, in one word: the way in the top
/// bits, then 24 bits a side (sizes are under 16,777,216).
fn pack_upscale(how: Upscaled, (w, h): Size) -> u64 {
    const SIDE: u32 = (1 << 24) - 1;
    let code = match how {
        Upscaled::None => 0,
        Upscaled::Dlss => 1,
        Upscaled::Stretch => 2,
        Upscaled::Left => 3,
    };
    code << 48 | u64::from(w.min(SIDE)) << 24 | u64::from(h.min(SIDE))
}

fn unpack_upscale(v: u64) -> (Upscaled, Size) {
    const SIDE: u64 = (1 << 24) - 1;
    let how = match v >> 48 {
        1 => Upscaled::Dlss,
        2 => Upscaled::Stretch,
        3 => Upscaled::Left,
        _ => Upscaled::None,
    };
    (how, (((v >> 24) & SIDE) as u32, (v & SIDE) as u32))
}

/// An upscale call went `how`, the title saying it rendered at `render`.
/// Hidden, one load.
pub(crate) fn upscaled(how: Upscaled, render: Size) {
    if super::mode() == Mode::Hidden {
        return;
    }
    UPSCALE.store(pack_upscale(how, render), Relaxed);
    UPSCALES.fetch_add(1, Relaxed);
}

/// The calls counted so far, how the last went, and its render size.
pub(super) fn last_upscale() -> (u64, Upscaled, Size) {
    let (how, render) = unpack_upscale(UPSCALE.load(Relaxed));
    (UPSCALES.load(Relaxed), how, render)
}

/// A dispatch of the ray-tracing structure builder goes on to its host
/// pipeline (`crate::draw`: `crate::pipeline::builder_runs` let it run).
/// Hidden, one load.
pub(crate) fn builder_ran() {
    if super::mode() != Mode::Hidden {
        BUILT.fetch_add(1, Relaxed);
    }
}

/// The builder's stages counted so far.
pub(super) fn built() -> u64 {
    BUILT.load(Relaxed)
}

/// What a present shows: the presented `picture`, the `target` buffer the
/// panel is drawn onto (`format` a DXGI number) and the window. Stores only
/// when something changed against `seen`, the caller's copy; whether it did.
pub(super) fn presented(
    seen: &mut (Size, Size, u32, usize),
    now: (Size, Size, u32, usize),
) -> bool {
    if *seen == now {
        return false;
    }
    PICTURE.store(pack(now.0), Relaxed);
    TARGET.store(pack(now.1), Relaxed);
    FORMAT.store(now.2, Relaxed);
    WINDOW.store(now.3, Relaxed);
    *seen = now;
    true
}

/// The last [`presented`]: picture, target, format, window.
pub(super) fn shown() -> (Size, Size, u32, usize) {
    (
        unpack(PICTURE.load(Relaxed)),
        unpack(TARGET.load(Relaxed)),
        FORMAT.load(Relaxed),
        WINDOW.load(Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_upscale_and_its_size_come_back_as_packed() {
        for how in [
            Upscaled::None,
            Upscaled::Dlss,
            Upscaled::Stretch,
            Upscaled::Left,
        ] {
            for size in [(0, 0), (1920, 1080), (7680, 4320), (1, 16_777_215)] {
                assert_eq!(unpack_upscale(pack_upscale(how, size)), (how, size));
            }
        }
        assert_eq!(unpack(pack((u32::MAX, 1))), (u32::MAX, 1));
    }

    #[test]
    fn a_present_stores_only_what_changed() {
        let _shared = super::super::shared();
        let mut seen = ((0, 0), (0, 0), 0, 0);
        let now = ((1920, 1080), (1920, 1080), 28, 1);
        assert!(presented(&mut seen, now));
        assert_eq!(seen, now);
        assert!(!presented(&mut seen, now));
    }
}

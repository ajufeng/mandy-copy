use leonida_menu::paint::Layers;

use super::super::text::tests::{facts, longest};
use super::super::text::{Facts, Fg, rows};
use super::*;

#[test]
fn the_dots_follow_the_pictures_height() {
    let at = [720, 1080, 1440, 2160, 4320].map(dots);
    assert_eq!(at, [(1, 2), (2, 3), (2, 3), (3, 4), (6, 8)]);
    assert_eq!(dots(0), (1, 2));
}

/// Whether a row after the first, as [`row`] draws it with body dots of `d`,
/// ends within a box `columns` characters across: the right edge of the
/// commands it makes (a text up to its last character's advance).
pub(in super::super) fn row_fits(pieces: &[Piece], d: u32, columns: u32) -> bool {
    let mut out = Vec::new();
    row(&mut out, pieces, 0, d);
    let right = out
        .iter()
        .map(|cmd| match cmd {
            Cmd::Rect { x, w, .. } => x + w,
            Cmd::Text { x, text, .. } => x + (chars(text) * ADVANCE_DOTS * d) as f32,
        })
        .fold(0.0, f32::max);
    right <= ((PAD_X + columns * ADVANCE_DOTS) * d) as f32
}

/// Every command of `cmds` inside a box of `(w, h)`, the box first.
fn inside(cmds: &[Cmd], (w, h): Size) {
    assert!(matches!(cmds[0], Cmd::Rect { x: 0.0, y: 0.0, .. }));
    for cmd in cmds {
        let (x1, y1) = match cmd {
            Cmd::Rect { x, y, w, h, .. } => (x + w, y + h),
            Cmd::Text {
                x, y, text, size, ..
            } => (x + chars(text) as f32 * size * 0.6, y + size * 0.8),
        };
        assert!(
            x1 <= w as f32 + 0.5 && y1 <= h as f32 + 0.5,
            "{cmd:?} in {w}x{h}"
        );
    }
}

/// At every height and with the longest figures, each mode's box holds
/// everything drawn, fits the texture made for any box, and, at its margin,
/// in the lines the trainer menu leaves to it.
#[test]
fn the_box_holds_its_rows_and_fits_the_texture() {
    for height in [720, 1080, 1440, 2160, 4320] {
        let dots = dots(height);
        let texture = largest_at(dots);
        for mode in [Mode::Fps, Mode::Simple] {
            for f in [
                longest(mode, dots),
                Facts {
                    mode,
                    dots,
                    ..facts()
                },
            ] {
                let rows = rows(&f);
                let size = size_of(dots, rows.len(), columns(mode, dots));
                inside(&commands(&rows, dots, columns(mode, dots)), size);
                assert!(
                    size.0 <= texture.0 && size.1 <= texture.1,
                    "{height} {mode:?}"
                );
                assert!(
                    MARGIN * dots.0 + size.1 <= super::super::taken(mode, height),
                    "{height} {mode:?}"
                );
                assert!(
                    MARGIN * dots.0 + size.0 <= height * 16 / 9,
                    "{height} {mode:?}: on the picture"
                );
            }
        }
    }
}

/// Every character the panel writes has dots of its own in the dot font
/// (`has_dots`: not the box of a character it lacks); the upright bar has
/// none, so it is drawn, never written.
#[test]
fn every_character_written_has_a_dot_glyph() {
    use leonida_menu::font::has_dots;
    for c in "0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ.-/~?+".chars() {
        assert!(has_dots(c), "{c:?}");
    }
    assert!(!has_dots('|'));
}

/// `facts` painted as the panel's thread paints them, at 1080 lines; saved
/// over a plain backdrop as `name` in the folder `PANEL_PREVIEW_DIR`
/// names, when it names one.
fn painted(f: &Facts, name: &str) -> Layers {
    let dots = dots(1080);
    let rows = rows(&Facts { dots, ..f.clone() });
    let columns = columns(f.mode, dots);
    let cmds = commands(&rows, dots, columns);
    assert!(cmds.len() <= leonida_menu::overlay::MAX_COMMANDS);
    let l = leonida_menu::overlay::Painter::new(Box::new(leonida_menu::font::Dots))
        .paint(&cmds, 1.0)
        .unwrap()
        .layers;
    assert_eq!((l.width, l.height), size_of(dots, rows.len(), columns));
    if let Some(folder) = std::env::var_os("PANEL_PREVIEW_DIR") {
        let rgb: Vec<u8> = l
            .over([70, 110, 150, 255])
            .chunks_exact(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect();
        let png = leonida_menu::png::encode(l.width, l.height, 3, l.width as usize * 3, &rgb);
        std::fs::write(std::path::Path::new(&folder).join(name), png).unwrap();
    }
    l
}

/// Pixels of exactly `colour` between lines `from` and `to`.
fn count(l: &Layers, from: u32, to: u32, colour: Colour) -> usize {
    let at = |x: u32, y: u32| -> [u8; 4] {
        l.pixels[((y * 2 * l.width + x) * 4) as usize..][..4]
            .try_into()
            .unwrap()
    };
    (from..to)
        .flat_map(|y| (0..l.width).map(move |x| (x, y)))
        .filter(|&(x, y)| at(x, y) == colour)
        .count()
}

/// The large rate's foot at 1080 lines.
fn foot() -> u32 {
    let (d, b) = dots(1080);
    PAD_Y * d + GLYPH_DOTS * b
}

#[test]
fn the_frame_rate_alone_is_painted_green() {
    let l = painted(
        &Facts {
            mode: Mode::Fps,
            ..facts()
        },
        "panel-fps.png",
    );
    assert!(count(&l, 0, l.height, GREEN) > 100);
    for colour in [WHITE, RENDER, OUTPUT, OFF] {
        assert_eq!(count(&l, 0, l.height, colour), 0);
    }
}

/// A colour per size and green for the rate alone; the states off in red.
#[test]
fn the_simple_mode_is_painted_in_its_colours() {
    let l = painted(&facts(), "panel-simple.png");
    let big = foot();
    assert!(count(&l, 0, big, GREEN) > 100, "the large rate is green");
    assert_eq!(count(&l, big, l.height, GREEN), 0, "nothing else is");
    for colour in [RENDER, OUTPUT, WINDOW, WHITE, GREY] {
        assert!(count(&l, big, l.height, colour) > 50, "{colour:?}");
    }
    assert!(count(&l, big, l.height, OFF) > 100, "FG OFF and RT OFF");
    for colour in [ON, GENERATING, IDLE] {
        assert_eq!(count(&l, 0, l.height, colour), 0);
    }
}

/// Frames generated in pink-magenta, ray tracing on in its green, nothing off.
#[test]
fn the_states_on_are_painted_in_their_colours() {
    let f = Facts {
        fg: Fg {
            presenting: true,
            shown: 2,
        },
        ray_tracing: true,
        ..facts()
    };
    let l = painted(&f, "panel-simple-fg.png");
    assert!(count(&l, 0, l.height, GENERATING) > 100);
    assert!(count(&l, foot(), l.height, ON) > 50);
    assert_eq!(count(&l, 0, l.height, OFF), 0);
}

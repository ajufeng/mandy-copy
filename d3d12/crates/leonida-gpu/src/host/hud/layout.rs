//! Rows of pieces to draw commands for the trainer menu's painter
//! (`leonida_menu::overlay::Painter`, fed its dot font so that every
//! character is whole dots, fixed width and sharp): a dark box, a little
//! see-through, with a thin edge, its dots set by the swap chain buffer's
//! height.
//!
//! Everything is measured in dots of the body text; the large frame rate
//! uses larger dots. A character is 5 by 7 dots and takes 6 across; a row
//! is a line of text high.

use leonida_menu::overlay::Cmd;

use super::text::{Piece, Row, Tint, columns, most_rows};
use super::{Mode, Size};

/// Straight RGBA. Green is the frame rate's alone; each size the picture
/// goes through has its own colour.
pub(super) type Colour = [u8; 4];
pub(super) const GREEN: Colour = [0x8f, 0xe0, 0x4a, 255];
pub(super) const WHITE: Colour = [0xf2, 0xf2, 0xf2, 255];
pub(super) const GREY: Colour = [0x8c, 0x8f, 0x98, 255];
const BAR: Colour = [0x55, 0x5a, 0x63, 255];
/// What the title renders: light cyan; the picture it presents: light
/// violet; the window: soft grey-blue.
pub(super) const RENDER: Colour = [0x3f, 0xc1, 0xf0, 255];
pub(super) const OUTPUT: Colour = [0xb0, 0x8c, 0xff, 255];
pub(super) const WINDOW: Colour = [0x9f, 0xb0, 0xc8, 255];
/// Off (frame generation, ray tracing): a soft red; ray tracing on: a
/// deeper green than the frame rate's; frames generated: pink-magenta, and
/// faded while frame generation is loaded but idle.
pub(super) const OFF: Colour = [0xff, 0x5a, 0x4d, 255];
pub(super) const ON: Colour = [0x76, 0xb9, 0x00, 255];
pub(super) const GENERATING: Colour = [0xff, 0x7a, 0xc8, 255];
pub(super) const IDLE: Colour = [0xc9, 0xa3, 0xb8, 255];
/// The box's ground and its edge.
const GROUND: Colour = [0x16, 0x18, 0x1c, 200];
const EDGE: Colour = [0x2c, 0x2f, 0x36, 230];

/// Lines of picture per body dot, rounded: 1080 and 1440 lines give 2 pixels
/// a dot, 2160 give 3.
const LINES_PER_DOT: u32 = 720;
/// The large dots against the body's: four thirds rounded, and at least one
/// dot more (1 → 2, 2 → 3, 3 → 4, 6 → 8). Dots stay whole so the digits
/// stay sharp.
const BIG: (u32, u32) = (4, 3);
/// A character's height in dots, and what it takes across.
const GLYPH_DOTS: u32 = 7;
pub(super) const ADVANCE_DOTS: u32 = 6;
/// The box's padding and the gap between rows, in dots.
const PAD_X: u32 = 6;
const PAD_Y: u32 = 5;
const ROW_GAP: u32 = 4;
/// From the corner of the picture to the box, in body dots.
pub(super) const MARGIN: u32 = 4;
/// Characters a bar and an arrow take, and the gap before the finer frame rate.
const BAR_CHARS: u32 = 3;
const ARROW_CHARS: u32 = 2;
const FINE_GAP_CHARS: u32 = 2;
/// The em the dot font is asked for, in dots (it draws 7 of its 10), and its
/// ascent above its glyphs' top.
const EM_DOTS: u32 = 10;
const ABOVE_GLYPH: u32 = 1;

/// The dots for a swap chain buffer `height` lines high: (body, large), in
/// pixels.
pub(super) fn dots(height: u32) -> (u32, u32) {
    let body = ((height + LINES_PER_DOT / 2) / LINES_PER_DOT).max(1);
    (body, ((body * BIG.0 + BIG.1 / 2) / BIG.1).max(body + 1))
}

/// The box's size in pixels for `rows` rows, `columns` characters across.
pub(super) fn size_of((d, b): (u32, u32), rows: usize, columns: u32) -> Size {
    let below = rows.saturating_sub(1) as u32 * (ROW_GAP + GLYPH_DOTS);
    (
        2 * PAD_X * d + columns * ADVANCE_DOTS * d,
        2 * PAD_Y * d + GLYPH_DOTS * b + below * d,
    )
}

/// The largest box any mode makes with these dots, for the texture that holds any.
pub(super) fn largest_at(dots: (u32, u32)) -> Size {
    [Mode::Fps, Mode::Simple]
        .map(|m| size_of(dots, most_rows(m), columns(m, dots)))
        .into_iter()
        .fold((0, 0), |a, s| (a.0.max(s.0), a.1.max(s.1)))
}

/// Whether the rate row fits a box `columns` across with these dots: the
/// large rate in large dots, the finer pieces after it at its foot.
pub(super) fn rate_fits(pieces: &[Piece], (d, b): (u32, u32), columns: u32) -> bool {
    let advance = ADVANCE_DOTS * d;
    // The right edge of the last piece, and the room before the next one.
    let (mut x, mut gap) = (0, 0);
    for piece in pieces {
        match piece {
            Piece::Big(s) => (x, gap) = (x + chars(s) * ADVANCE_DOTS * b, FINE_GAP_CHARS * advance),
            Piece::Text(s, _) => (x, gap) = (x + gap + chars(s) * advance, advance),
            Piece::Bar | Piece::Arrow => {}
        }
    }
    x <= columns * advance
}

fn colour(tint: Tint) -> Colour {
    match tint {
        Tint::White => WHITE,
        Tint::Grey => GREY,
        Tint::Render => RENDER,
        Tint::Output => OUTPUT,
        Tint::Window => WINDOW,
        Tint::Off => OFF,
        Tint::On => ON,
        Tint::Generating => GENERATING,
        Tint::Idle => IDLE,
    }
}

fn rect(x: u32, y: u32, w: u32, h: u32, colour: Colour) -> Cmd {
    Cmd::Rect {
        x: x as f32,
        y: y as f32,
        w: w as f32,
        h: h as f32,
        colour,
    }
}

/// Text whose glyphs' top is at `top`, in dots of `dot` pixels.
fn text(x: u32, top: u32, dot: u32, s: &str, colour: Colour) -> Cmd {
    Cmd::Text {
        x: x as f32,
        y: top.saturating_sub(ABOVE_GLYPH * dot) as f32,
        text: s.to_owned(),
        size: (EM_DOTS * dot) as f32,
        colour,
    }
}

pub(super) fn chars(s: &str) -> u32 {
    s.chars().count() as u32
}

/// An arrow in its two-character cell, grey: a short shaft across the
/// glyphs' middle row and a small head of dots.
fn arrow(out: &mut Vec<Cmd>, x: u32, top: u32, d: u32) {
    const SHAFT: (u32, u32) = (2, 9);
    const HEAD: [(u32, u32); 4] = [(6, 1), (7, 2), (7, 4), (6, 5)];
    const MIDDLE: u32 = 3;
    out.push(rect(
        x + SHAFT.0 * d,
        top + MIDDLE * d,
        (SHAFT.1 - SHAFT.0) * d,
        d,
        GREY,
    ));
    for (dx, dy) in HEAD {
        out.push(rect(x + dx * d, top + dy * d, d, d, GREY));
    }
}

/// A row after the first, from the box's left padding on.
fn row(out: &mut Vec<Cmd>, pieces: &[Piece], top: u32, d: u32) {
    let advance = ADVANCE_DOTS * d;
    let mut x = PAD_X * d;
    let mut after_text = false;
    for piece in pieces {
        let (word, tint) = match piece {
            Piece::Text(s, tint) => (s, colour(*tint)),
            Piece::Big(s) => (s, GREEN),
            Piece::Bar => {
                out.push(rect(
                    x + advance * BAR_CHARS / 2 - d / 2,
                    top,
                    d,
                    GLYPH_DOTS * d,
                    BAR,
                ));
                (x, after_text) = (x + BAR_CHARS * advance, false);
                continue;
            }
            Piece::Arrow => {
                arrow(out, x, top, d);
                (x, after_text) = (x + ARROW_CHARS * advance, false);
                continue;
            }
        };
        if after_text {
            x += advance;
        }
        out.push(text(x, top, d, word, tint));
        (x, after_text) = (x + chars(word) * advance, true);
    }
}

/// The first row: the large frame rate and, at its foot, the finer pieces.
fn rate_row(out: &mut Vec<Cmd>, pieces: &[Piece], (d, b): (u32, u32)) {
    let top = PAD_Y * d;
    let mut x = PAD_X * d;
    for piece in pieces {
        match piece {
            Piece::Big(s) => {
                out.push(text(x, top, b, s, GREEN));
                x += chars(s) * ADVANCE_DOTS * b + FINE_GAP_CHARS * ADVANCE_DOTS * d;
            }
            Piece::Text(s, tint) => {
                out.push(text(x, top + GLYPH_DOTS * (b - d), d, s, colour(*tint)));
                x += (chars(s) + 1) * ADVANCE_DOTS * d;
            }
            Piece::Bar | Piece::Arrow => {}
        }
    }
}

/// The draw commands of `rows`, `columns` characters across, with these
/// dots: the box first, then the rows.
pub(super) fn commands(rows: &[Row], dots: (u32, u32), columns: u32) -> Vec<Cmd> {
    let (d, b) = dots;
    let (w, h) = size_of(dots, rows.len(), columns);
    let edge = (d / 2).max(1);
    let mut out = vec![
        rect(0, 0, w, h, GROUND),
        rect(0, 0, w, edge, EDGE),
        rect(0, h - edge, w, edge, EDGE),
        rect(0, edge, edge, h - 2 * edge, EDGE),
        rect(w - edge, edge, edge, h - 2 * edge, EDGE),
    ];
    let Some((first, rest)) = rows.split_first() else {
        return out;
    };
    rate_row(&mut out, first, dots);
    let mut top = PAD_Y * d + GLYPH_DOTS * b;
    for pieces in rest {
        top += ROW_GAP * d;
        row(&mut out, pieces, top, d);
        top += GLYPH_DOTS * d;
    }
    out
}

#[cfg(test)]
pub(super) mod tests;

use super::*;

/// A common case with round figures: 60 frames rendered a second, DLSS from
/// 1280x720 to 1920x1080 in a window of 1280x720, nothing on.
pub(in super::super) fn facts() -> Facts {
    Facts {
        mode: Mode::Simple,
        fps_tenths: 600,
        fg: Fg::default(),
        ray_tracing: false,
        scaler: Some(Scaler::Dlss),
        render: Step::Size((1280, 720)),
        output: (1920, 1080),
        window: (1280, 720),
        cost: Cost {
            frame: Some(20.0),
            paint: Some(900.0),
        },
        dots: layout::dots(1080),
    }
}

/// Figures at their longest, for the widths.
pub(in super::super) fn longest(mode: Mode, dots: (u32, u32)) -> Facts {
    Facts {
        mode,
        fps_tenths: 9999,
        fg: Fg {
            presenting: true,
            shown: 4,
        },
        ray_tracing: true,
        scaler: Some(Scaler::GameFsr),
        render: Step::About((7680, 4320)),
        output: (7680, 4320),
        window: (3840, 2160),
        cost: Cost {
            frame: Some(5000.0),
            paint: Some(99_999.0),
        },
        dots,
    }
}

fn t(s: &str, tint: Tint) -> Piece {
    Piece::Text(s.into(), tint)
}

fn g(s: &str) -> Piece {
    t(s, Tint::Grey)
}

#[test]
fn the_simple_mode_labels_every_figure() {
    assert_eq!(
        rows(&facts()),
        [
            vec![Piece::Big("60 FPS".into()), g("60.0 FPS")],
            vec![
                g("RENDER"),
                t("1280X720", Tint::Render),
                Piece::Arrow,
                g("OUTPUT"),
                t("1920X1080", Tint::Output)
            ],
            vec![
                g("UPSCALE"),
                t("DLSS", Tint::White),
                Piece::Bar,
                g("WINDOW"),
                t("1280X720", Tint::Window)
            ],
            vec![
                g("FG"),
                t("OFF", Tint::Off),
                Piece::Bar,
                g("RT"),
                t("OFF", Tint::Off)
            ],
            vec![g("PANEL CPU 20 US/FRAME"), Piece::Bar, g("900 US/PAINT")],
        ]
    );
}

/// No upscale call lately: no `UPSCALE`; the window at the output's size:
/// no `WINDOW`; with neither, no row at all.
#[test]
fn the_upscale_row_has_only_what_is_known() {
    let mut f = Facts {
        scaler: None,
        ..facts()
    };
    assert_eq!(rows(&f)[2], vec![g("WINDOW"), t("1280X720", Tint::Window)]);
    f.window = f.output;
    assert_eq!(rows(&f).len(), 4);
    assert!(rows(&f).iter().all(|r| !r.contains(&g("UPSCALE"))));
    f.window = (0, 0);
    assert_eq!(rows(&f).len(), 4, "minimised");
}

/// The render size: the upscale call's; without one, estimated from the
/// render scale (`~`); else not known. Never the presented picture's.
#[test]
fn the_render_size_is_the_calls_or_an_estimate() {
    let picture = (1920, 1080);
    let call = Some(Scaler::Dlss);
    assert_eq!(
        render_step(call, (1280, 720), Some(0.5), picture),
        Step::Size((1280, 720))
    );
    assert_eq!(
        render_step(None, (1280, 720), Some(0.5), picture),
        Step::About((960, 540))
    );
    assert_eq!(
        render_step(call, (0, 0), Some(0.5), picture),
        Step::About((960, 540))
    );
    assert_eq!(render_step(None, (0, 0), None, picture), Step::Unknown);
    assert_eq!(render_step(None, (0, 0), Some(0.5), (0, 0)), Step::Unknown);
    assert_eq!(
        (Step::About((960, 540)).text(), Step::Unknown.text()),
        ("~960X540".into(), "?".into())
    );
    assert_eq!(
        (
            scale_of(Some(" 0.5 ")),
            scale_of(Some("2")),
            scale_of(Some("x"))
        ),
        (Some(0.5), None, None)
    );
}

#[test]
fn the_upscale_at_work_is_what_the_last_recent_call_did() {
    assert_eq!(scaler(true, Upscaled::Dlss), Some(Scaler::Dlss));
    assert_eq!(scaler(true, Upscaled::Stretch), Some(Scaler::Stretch));
    assert_eq!(scaler(true, Upscaled::Left), Some(Scaler::GameFsr));
    assert_eq!(scaler(true, Upscaled::None), None);
    assert_eq!(scaler(false, Upscaled::Dlss), None, "no call lately");
}

/// Frame generation: the frames shown large, then those rendered and those
/// generated (computed: shown less rendered); where that does not fit, the
/// frames generated go after `FG X2`.
#[test]
fn frame_generation_shows_the_frames_shown_rendered_and_generated() {
    let f = Facts {
        fg: Fg {
            presenting: true,
            shown: 2,
        },
        ..facts()
    };
    let generating = |s: &str| t(s, Tint::Generating);
    assert_eq!(
        rows(&f)[0],
        [
            Piece::Big("120 FPS".into()),
            t("60.0", Tint::White),
            g("RENDERED"),
            generating("+60.0"),
            g("FG")
        ]
    );
    assert_eq!(rows(&f)[3][..2], [g("FG"), generating("X2")]);
    let wide = Facts {
        fps_tenths: 9999,
        fg: Fg {
            presenting: true,
            shown: 4,
        },
        dots: (1, 2),
        ..facts()
    };
    let r = rows(&wide);
    assert_eq!(r[0].len(), RATE_RENDERED);
    assert_eq!(
        r[3][..3],
        [g("FG"), generating("X4"), generating("+2999.7")]
    );
    let idle = Facts {
        fg: Fg {
            presenting: true,
            shown: 1,
        },
        ..facts()
    };
    assert_eq!(rows(&idle)[3][1], t("IDLE", Tint::Idle));
}

/// The panel counts the frames shown as the `FPS:` line does, from
/// `crate::fg::shown_per_frame` alone: FSR 3 frame generation (2 shown a
/// frame, whatever Streamline does) is `120 FPS` and `X2`, never `FG OFF`.
#[test]
fn fsr_3_frame_generation_is_counted_as_the_fps_line_counts_it() {
    for presenting in [false, true] {
        let f = Facts {
            fg: Fg {
                presenting,
                shown: 2,
            },
            ..facts()
        };
        assert_eq!(rows(&f)[0][0], Piece::Big("120 FPS".into()));
        assert_eq!(rows(&f)[3][1], t("X2", Tint::Generating));
    }
    let off = Facts {
        fg: Fg {
            presenting: false,
            shown: 1,
        },
        ..facts()
    };
    assert_eq!(rows(&off)[0][0], Piece::Big("60 FPS".into()));
    assert_eq!(rows(&off)[3][1], t("OFF", Tint::Off));
}

/// The cost says `-` until it is measured, and keeps to the box.
#[test]
fn the_cost_is_said_once_measured() {
    let f = Facts {
        cost: Cost::default(),
        ..facts()
    };
    assert_eq!(
        rows(&f)[4],
        [g("PANEL CPU - US/FRAME"), Piece::Bar, g("- US/PAINT")]
    );
    let f = Facts {
        cost: Cost {
            frame: Some(5000.0),
            paint: Some(99_999.0),
        },
        ..facts()
    };
    assert_eq!(
        rows(&f)[4],
        [g("PANEL CPU 999 US/FRAME"), Piece::Bar, g("9990 US/PAINT")]
    );
}

/// The frame rate alone: the large rate, nothing else; `--` before the first count.
#[test]
fn the_frame_rate_alone_is_the_large_rate() {
    let f = Facts {
        mode: Mode::Fps,
        fg: Fg {
            presenting: true,
            shown: 2,
        },
        ..facts()
    };
    assert_eq!(rows(&f), [vec![Piece::Big("120 FPS".into())]]);
    let none = Facts {
        mode: Mode::Fps,
        fps_tenths: 0,
        ..facts()
    };
    assert_eq!(rows(&none), [vec![Piece::Big("-- FPS".into())]]);
    assert!(
        rows(&Facts {
            mode: Mode::Hidden,
            ..facts()
        })
        .is_empty()
    );
}

/// Every row keeps to its box's width at the longest figures, for every
/// picture height; no mode has more rows than it says.
#[test]
fn the_rows_keep_to_the_box() {
    for height in [720, 1080, 1440, 2160, 4320] {
        let dots = layout::dots(height);
        for mode in [Mode::Fps, Mode::Simple] {
            for f in [
                longest(mode, dots),
                Facts {
                    mode,
                    dots,
                    ..facts()
                },
            ] {
                let r = rows(&f);
                let columns = columns(mode, dots);
                assert!(r.len() <= most_rows(mode));
                assert!(
                    layout::rate_fits(&r[0], dots, columns),
                    "{height} {mode:?}: {:?}",
                    r[0]
                );
                for row in &r[1..] {
                    assert!(
                        layout::tests::row_fits(row, dots.0, columns),
                        "{height} {mode:?}: {row:?}"
                    );
                }
            }
        }
    }
}

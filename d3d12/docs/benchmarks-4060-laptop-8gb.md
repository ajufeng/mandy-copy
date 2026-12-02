# RTX 4060 Laptop (8 GB) — 47-sample session and switch A/B

> **Provenance and scope:** This is a documentation port of
> [`edsuuu/VI-BR-PORT` `017aca58b1e0f033ea8d30ae4da8043a614f43f4`](https://github.com/edsuuu/VI-BR-PORT/commit/017aca58b1e0f033ea8d30ae4da8043a614f43f4),
> authored by **YUYING234** and committed by **edsuuu**, under that repository's GPL-3.0-or-later terms. The commit is named
> by [MoonEyes' open-work table](https://github.com/ProjectLeonida/mandy/issues/2570#issuecomment-7244538127) as
> `PORT-BR-DOC-4060-LAPTOP`. These are the source project's measurements, not results
> reproduced on Mandy or on the machine that ported this page. The historical `VICTORY_*` switch names are retained from the
> source so the measurements remain attributable; they are not presented as a current Mandy tuning recommendation.
> No game data is included.

One machine, one title build (`1.0.2.1`), Series S profile, 1080p.

| | |
|---|---|
| GPU | RTX 4060 **Laptop**, 8188 MiB (D3D12 budget 6489–6569 MB), driver 621.01 |
| CPU / RAM | i9-14900HX / 32 GB DDR5-5600 |
| OS | Windows 11 build 26300, hybrid graphics (Intel UHD + NVIDIA) |
| Build | MSVC 14.44 + Windows SDK 10.0.26100, rust 1.98.1, `cargo build --locked --release -p victory` in 46 s |

## Frame rate

| Scene | draws | fps |
|---|---|---|
| Menus / first boot | < 100 | 30.0 (title cap) |
| Cell, standing | ~1.5k | 17–24 |
| Cell / corridor, walking | 3–5k | 12–17 |
| Street / promenade | 8.5k | 9–12 |

Long session (6 min 11 s, 47 samples at 5 s, read from the title bar): median **12 fps**, mean 12.2, best 30, worst 3;
median frame 84 ms, worst 356 ms. GPU median 85%, peak 99%, 53 W (peak 67 W), 62–64 °C, no throttling.

The source observed that frame rate was almost independent of draw count here (3k → 13 fps, 8.5k → 12 fps)
and concluded that the cost on this card was per-frame fixed overhead rather than scene scale. This page alone
does not establish that cause on Mandy.

## VRAM grows during play

7342 → 7921 MiB (+579 MB in 6 minutes), i.e. 96% of 8192. At the ceiling the frame rate drops to 3–4 fps and textures
blur. Restarting the title resets it. The source reports sessions of 20–30 minutes as the practical limit on its 8 GB
configuration; this is not a current Mandy session-length guarantee.

## Switch A/B

| Change | Before | After |
|---|---|---|
| `VICTORY_MEMORY_CARD_MB=1024` → `2048` | 1–3 fps (GPU 3–25% busy, frames 300–1200 ms) | **13–17 fps** (GPU 85%) |
| `VICTORY_HEAP_RECHECK=0` | prepare 44 ms/frame, copies 12 ms / 70 MB | prepare **29 ms**, copies **10 ms / 55 MB** |
| `VICTORY_DISPLAY_MODE=1280x720` | 13–17 fps | 13–14 fps (not pixel-bound in this comparison) |
| `VICTORY_ASYNC_SUBMIT=1` | 13–17 fps | **7–12 fps** (no gain on a 32 GB laptop; the source attributes the loss to submit-thread contention) |

The source reports no visual difference from `HEAP_RECHECK=0`, and that its "texture picked by index changed after its
upload" warnings fell to zero. That switch comparison belongs to the source revision and must not be read as evidence for
an unrelated Mandy revision.

## Prewarm

`shaders` → 30,418 entries (1.19 GB). `warm` → 88,573 pipelines in 1093 s, 0 failures (median 3.1 ms, p99 4989 ms,
slowest single pipeline 25,866 ms). After that the longest frame in a 10-minute run was **243 ms**, with 4461 pipelines
started early and 1 made at runtime.

## Shaders that still do not translate in the source revision

`002e93a6cc2aa355`, `0e64f14fae060d04`, `dbdbf36298727135`, `96ccb14ef981fd85` — `a lane-read VGPR written without a dword value`;
`77360df21e12ea43`, `9fc111d3be79364f`, `39321a95223001ed` — `a first-lane read where not every lane…`;
`07c93bfb77fecebb` — `a descriptor read only as data`.
Plus 7 compute pipelines refused by the driver with `E_INVALIDARG (0x80070057)`.

These hashes and diagnostics describe the source project's run; they are not a census of current Mandy behavior and no
corresponding programs are included here.

The source also records an unimplemented `ID3D12CommandQueue` slot 23 (`0xb8`) called on its shutdown path. Returning
`S_OK` there in a three-line local `object.rs` stand-in let its title exit cleanly with no observed side effects. This
note does not establish or implement that stand-in on Mandy.

For reference in the source environment, driver-level frame generation worked on top of its layer: at 9 fps rendered in
an 8.5k-draw scene the NVIDIA overlay reported 20 fps displayed (2.2×). The app's OFA engine counter stayed at 0%, so it
could not be used as a signal in that environment.

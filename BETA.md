# Mandy beta

This branch is `main` plus pull requests that are still being tested. It is rebuilt from scratch, at most once a
day, so its history changes: the launcher's Update keeps your old state as a `backup/before-update-…` branch and
moves on (see docs/launcher.md). To go back to the stable version, set the branch to `main` in the launcher's
Settings (Mandy repository).

**Beta is never proof that a pull request works.** A gain or a crash seen here cannot be pinned on one pull request:
each one is still checked on its own before it is merged into `main`.

When you report a problem, say that you are on beta and paste the launcher's "Copy info" (it names the branch and
its commit), plus the build below.

## This build

- Built on 2026-12-04 from `main` at `528614662`.
- Updated on 2026-12-04: #3420 (LDS exact-first, enlighted) added on top at OreoFR's request, before its in-game run on the RTX 3090.
- Only pull requests that compiled, passed their tests and were accepted by a separate reviewer are in it.
- Updated on 2026-12-04: #3415 and #3416 added on top (no rebuild).
- Updated on 2026-12-04: `main` at `4d9e4d05d` merged in (the launcher's main/beta menu and Auto preset; no rebuild).
- Updated on 2026-12-04: `main` at `7739c45df` merged in (#3427: after *Update Mandy* the launcher restarts itself when its own files changed, also in the installed app, and the status corner shows the new commit).
- Updated on 2026-12-04: `main` at `e1a13ab25` merged in (#3425: the launcher checks for updates by itself every 30 minutes).
- Updated on 2026-12-04: `main` at `c43bc6410` merged in (the DLSS shake fix #3378 is now in main too; the launcher's key-binding page, 8 GB frame-generation warning and Git error help from #3421).
- Updated on 2026-12-04: #3401, #3403, #3406, #3407, #3408, #3412 added on top (no rebuild). #3404 (FSR 4 on AMD) is
  left out: it conflicts in code with #3378 (both add a field to the upscale record and take the same bit of
  it, `list.rs` and `ffx.rs`); it comes in once one of them is moved onto the other.
- Updated on 2026-12-04: #3404 (FSR 4 on AMD) added on top (no rebuild), fitted next to #3378: each has its own bit of
- Updated on 2026-12-04: `main` at `863694e28` merged in (#3428: docs/beta.md, how maintainers fill, check and sync this branch).
- Updated on 2026-12-04: `main` at `f70caeea4` merged in (the night's 34 merges, among them #3437: background shader work off by default on NVIDIA with Developer Mode on; #3433: the low 4 GiB window is listed when a title reservation fails; #3330: Agility SDK 1.621.0 as an option).
- Updated on 2026-12-04: `main` at `30c683055` merged in (#3453: clippy -D warnings clean again on leonida-gpu, no behaviour change).
- Updated on 2026-12-04: #3478 back in (as in `main`): a player crashed the same way on this branch without it, so it is not the cause of the intro crash.
- Updated on 2026-12-04: #3461, #3462 and #3465 (Darner ports) added on top at OreoFR's request, before any in-game run and before a separate review: they need AMD cards and an HDR screen to be checked. Documentation conflicts kept both sides; `switches.md` regenerated.
- Updated on 2026-12-04: `main` at `44c480a5f` merged in (#3469: tests only on the lists' value waits, no change for players).
- Updated on 2026-12-04: `main` at `ebbb84048` merged in (#3470: switches.md regenerated for LEONIDA_WAIT_TEST_CHILD, no change for players).
- Updated on 2026-12-04: `main` at `bba262b94` merged in (the GXDK batch #3472 to #3478: barriers, tiling, counted graphics overflow, samplers, frame waits, Freebuff descriptors, queue tables; in-game gate PASS on an RTX 4060).
- Updated on 2026-12-04: `main` at `00e245be5` merged in (#3291: an opt-in ceiling on a frame's texture passes, LEONIDA_TEXTURE_FRAME_MS; #3480 LEONIDA_DSTORAGE_THREADS and #3481 an indirect census, both off by default; nothing changes for players).
- Updated on 2026-12-04: `main` at `f22b9fa64` merged in (#3482: the texture frame ceiling's review follow-ups, off by default, nothing changes for players).
- Updated on 2026-12-04: `main` at `6491bc1a1` merged in (#3486: LEONIDA_AB phases report CPU time; #3487: the gate ignores crashes.log entries older than the run, LEONIDA_SUSPEND_DEADLINE_MS; nothing changes for players by default).
- Updated on 2026-12-04: `main` at `0036195a7` merged in (#3455: the launcher's What's new page, Direct3D 12 runtime menu, play log, F1/launcher sync, game file checks, mod manager fixes for the installed app).
- Updated on 2026-12-04: `main` at `0036195a7` merged in (#3455: the launcher's What's new page, Direct3D 12 runtime menu, play log, F1/launcher sync, game file checks, mod manager fixes for the installed app; `release.yml` conflict resolved with main's version).
- Updated on 2026-12-05: memory batch at OreoFR's request (no rebuild): `LEONIDA_TEXTURE_NO_WAIT=1` (textures drawn without waiting; set in `d3d12/scripts/play-nvidia.ps1`, beta texture block, since the play set says 0) and `LEONIDA_ALLOCATOR_TRIM=1` (`beta-defaults.txt`). RTX 4070, two pairs on/off: same frame rate, longest frame about 70 ms shorter, 130-220 MB less video memory. `=0` turns either off.
- Updated on 2026-12-05: `main` at `f4b0404e9` merged in (#3483: the gate exports its run numbers; #3500: an ExecuteIndirect census tied to the CPU A/B phases; tools only, nothing changes for players).
- Updated on 2026-12-05: texture smoothing on by default at OreoFR's request (no rebuild): `LEONIDA_TEXTURE_STAGE_MS=24` and `LEONIDA_TEXTURE_FRAME_MS=8` (#3291) in `beta-defaults.txt`, as Darner's launcher sets them. RTX 4070, automatic teleport tour, per-frame times: frames over 100 ms 28 -> 10, 99th percentile 113 -> 84 ms, same frame rate (one pair so far). The GXDK batch (#3472-#3478) stays in.
  the upscale record now (#3378's "motion vectors jittered" keeps bit 2, #3404's FSR 4 moved to bit 3, the field of view
  in the high half), and FSR 4's context takes the title's flags, its jitter flag included, as DLSS does. Whichever of
  the two is merged into `main` second needs the same fit.

| Pull request | Head | What it does | On by default here? | How to turn it off |
|---|---|---|---|---|
| #3399 | `4b9a9c1bd` | the title's graphics heap gets a write-only twin in the card's memory (needs resizable BAR) | **no** (turned off again on 2026-12-04: about 40 % fewer frames a second on an RTX 3090, the card reading the heap from upload memory) | it is off: `LEONIDA_HEAP_TWIN=1` turns it on to test it |
| #3400 | `404daa462` | keeps 512 MB under Windows' video memory budget on cards under 7.5 GB | yes, on those cards only | `LEONIDA_VRAM_MARGIN_MB=0` |
| #3415 | `6e80a61d1` | DLSS mip bias: the title's textures pick sharper mip levels to match the output size when DLSS upscales | yes (beta default), while DLSS upscales | `LEONIDA_MIP_BIAS=0` (`auto-soft` is milder); takes full effect from the next start |
| #3416 | `61f33457c` | diagnostics only, nothing drawn changes: a freeze report in the log after 15 s without a frame, the crash report shows the code around a fault without any of the game's bytes, repeated Streamline messages are logged once then every 1000th | the freeze report yes; the other two always | `LEONIDA_STALL_REPORT=0` turns the freeze report off; the other two have no switch |
| #3406 | `2f1ff310e` | hardware ray tracing: after the runtime answers a DXR postbuild query in the title's buffer, that buffer is set back to its common state, so a later copy from it in the same list is valid | yes (it is the fix; only with hardware ray tracing) | no switch |
| #3407 | `42668568f` | objects the card is done with are released even when one submission's number finishes out of order behind them (they waited for it before) | yes (it is the fix) | no switch |
| #3401 | `ca67a50c7` | hardware ray tracing: a page-mapping copy walks the ray tracing tables once for all the ranges it frees, not once per range | yes (runtime default); only with hardware ray tracing | `LEONIDA_HWRT_FREED_GATHERED=0` |
| #3408 | `41e56ebff` | a short notice on screen when Windows has less than 2 GB of commit memory left (the page file is nearly full) | yes (runtime default, 2048 MB) | `LEONIDA_LOW_COMMIT_MB=0` (another number moves the threshold) |
| #3412 | `402eefcca` | Series S profile with its picture output at 2560x1440 or 3840x2160 through DLSS, instead of 1920x1080 | no: a player's choice (below) | it is off unless asked for |
| #3404 | `aa858e69f` | AMD's FSR 4 upscaler (AMD's signed PC DLL, FidelityFX SDK v2.4.0) makes the picture on AMD cards instead of the stretch to the screen | yes, on supported AMD cards only (see below); unchanged on NVIDIA and Intel | `LEONIDA_UPSCALE=stretch` |
| #3403 | `a079dd5cf` | the relay is off on AMD cards when `LEONIDA_RELAY` is not set (Darner's players saw fewer device losses on AMD with it off) | yes on AMD cards (see below); unchanged on NVIDIA and Intel | `LEONIDA_RELAY=2` turns the relay back on |
| #3420 | `6b3ad1688` | shader translation: programs that share work memory (LDS) take the exact path first (about 10 of 2,734 programs change; the two costliest drop from 417/427 barriers to 14/24). The shader cache is rebuilt once on the first start | yes (on by default in the PR itself) | `LEONIDA_LDS_EXACT_FIRST=0` |
| #3461 | `f5cadd592` | AMD cards only: the breakable glass's alpha prepass (pixel shader `cad3ecfdcdcf2a7d`) is not compiled, since AMD's driver compiler crashes on it (Darner's finding) | yes, on AMD cards only; unchanged on NVIDIA and Intel | `LEONIDA_AMD_GLASS_PREPASS=1` compiles it again |
| #3462 | `785efadf7` | HDR10 output: with Windows HDR on for the screen, the picture is sent in HDR10 (PQ), the interface at a paper white of 150 nits; Windows HDR off = one warning line and SDR as before | yes (beta default), but it only acts when Windows HDR is on for that screen | `LEONIDA_HDR=0` (`LEONIDA_HDR_PAPER_WHITE`, `LEONIDA_HDR_MAX_NITS` tune it) |
| #3465 | `55009cb48` | FSR frame generation can use FSR 4's generator 4.0.2 where the card is offered it (RDNA 4), else FSR 3.1's; F3 shows which one answered. Builds on #3404 | yes on AMD cards (`auto`, see below; AMD's files fetched once); unchanged on NVIDIA and Intel | `LEONIDA_FSR_FRAMEGEN=0`; `=1` keeps FSR 3 |

Switches are set in the launcher's Advanced mode (Settings) or with `-More @{NAME='value'}` on the play scripts.

### Beta defaults

`beta-defaults.txt`, at the repository's root and on this branch only, lists the switches turned on here so that
the pull requests under test are tested: `LEONIDA_MIP_BIAS=1`, `LEONIDA_HDR=1` (the heap twin was taken off this list: see #3399's row). `d3d12\scripts\play-nvidia.ps1`,
which every start on Windows goes through (the launcher and `scripts\play-d3d12.ps1` included), sets each one only
when the start does not set it already, and says at the start which it set ("Beta defaults ..."). A value you set
yourself always wins: in the launcher's Advanced mode, with `-More`, or in the F1 menu's file; `NAME=0` turns one
off. A variable set in your own PowerShell window does not count: the script clears the `LEONIDA_*` variables it does
not set before the start. `scripts/play-linux.sh` does not read the file.

### Try it yourself

- **#3412, Series S at 1440p or 4K:** `-SeriesSOutput 1440` or `-SeriesSOutput 2160` with `-SeriesS` on
  `scripts\play-d3d12.ps1`, or `LEONIDA_SERIES_S_OUTPUT=1440` (or `2160`) in the launcher's Advanced mode. It needs DLSS
  (an NVIDIA RTX card and its files) and more video memory (the script warns under 10 GB for 2160); without DLSS the
  start is refused. It is not on for everyone for those reasons.

### AMD cards

- **#3403, the relay:** every start used to set `LEONIDA_RELAY=2` on every card, so #3403's AMD default could not act.
  On this branch only, `play-nvidia.ps1` leaves `LEONIDA_RELAY` unset when an AMD card is among the cards the game may
  run on (the `-Adapter` one, else all) and you did not choose the relay yourself (`-Quality`, `-More`, the launcher's
  Advanced mode, the F1 menu's file); it prints "Beta (#3403): AMD card ...". The runtime then decides by the card it
  really runs on: relay off on AMD, stage 2 on any other card (the same as before). Expect fewer frames a second on AMD
  with it off (Darner's players measured about half) in exchange for fewer device losses; `LEONIDA_RELAY=2` brings the
  relay back. On NVIDIA and Intel nothing changes.
- **#3465, FSR frame generation:** on this branch only, `play-nvidia.ps1` sets `LEONIDA_FSR_FRAMEGEN=auto` when the
  cards the game may run on hold an AMD card and no NVIDIA card and you did not choose a frame generation yourself
  (FSR's or DLSS's, in Advanced mode, with `-More`, in the F1 menu's file): FSR 4's generator on RDNA 4 (RX 9000), FSR
  3.1's on other Radeon cards. AMD's frame generation files are fetched once when missing. It prints "Beta (#3465): FSR
  frame generation (auto) on <card>". Not run in game yet; `LEONIDA_FSR_FRAMEGEN=0` turns it off.
- **#3404, FSR 4:** on this branch only, `play-nvidia.ps1` sets `LEONIDA_UPSCALE=fsr4` when the card the game runs on
  is AMD's (the `-Adapter` one, else all the cards, with no NVIDIA card among them), the picture would otherwise be
  stretched and you did not choose `LEONIDA_UPSCALE` yourself; it prints "Beta (#3404): FSR 4 on <card>". Supported
  cards, by name (#3404's list): Radeon RX 6000, RX 7000 and RX 9000, and the integrated Radeon 680M, 780M, 890M (any
  `6x0M`/`7x0M`/`8x0M`) and 8060S-style (`80x0S`). The first time, AMD's upscaler DLL (about 55 MB) is fetched once
  with `scripts\get-amd-fidelityfx.ps1 -Upscaler` (size, hash and AMD's signature checked); if that fails the start
  keeps the stretch and says why. On any other AMD card (RX 5000 and older, "AMD Radeon(TM) Graphics" iGPUs) nothing is
  fetched and the start prints "FSR 4: not available on this card, the picture is stretched". The runtime still checks
  the card's vendor and the DLL's signature, and stretches without them. **Untested on AMD so far:** if the picture is
  wrong (smeared, shaking, too dark or too bright), try `LEONIDA_FSR4_FLAGS=0x68` and report it; `LEONIDA_UPSCALE=stretch`
  turns FSR 4 off.

### Heap twin (#3399): a caution

It has not run in game yet. If you see flickering, objects drawn a frame ahead, or stretched faces or bodies, turn it
off with `LEONIDA_HEAP_TWIN=0` and report it (say you are on beta, with the launcher's "Copy info").

## Now in main

- #3378 (DLSS and frame generation follow the title's "motion vectors jittered" flag: the whole-picture shake with DLSS is gone) was merged into `main` in `22182e2f6`; it is no longer a beta-only change.

## How it is made

`main`, then each pull request above merged in that order with `git merge --no-ff`. When two of them conflict on a
generated or documentation file, both sides are kept; a pull request that conflicts in code, fails to build or fails
its tests on top of the others is left out and named here.

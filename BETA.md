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
- Only pull requests that compiled, passed their tests and were accepted by a separate reviewer are in it.
- Updated on 2026-12-04: #3415 and #3416 added on top (no rebuild).
- Updated on 2026-12-04: `main` at `4d9e4d05d` merged in (the launcher's main/beta menu and Auto preset; no rebuild).

| Pull request | Head | What it does | On by default here? | How to turn it off |
|---|---|---|---|---|
| #3378 | `d72ecd346` | DLSS and frame generation follow the title's "motion vectors jittered" flag: fixes the whole picture shaking with DLSS | yes (it is the fix) | `LEONIDA_DLSS_MV_JITTERED=1` brings back the old behaviour |
| #3399 | `4b9a9c1bd` | the title's graphics heap gets a write-only twin in the card's memory (needs resizable BAR) | yes (beta default); without resizable BAR it has no twin to make: the log says "no twin of the title's graphics heap" and its copies are made as before | `LEONIDA_HEAP_TWIN=0` |
| #3400 | `404daa462` | keeps 512 MB under Windows' video memory budget on cards under 7.5 GB | yes, on those cards only | `LEONIDA_VRAM_MARGIN_MB=0` |
| #3415 | `6e80a61d1` | DLSS mip bias: the title's textures pick sharper mip levels to match the output size when DLSS upscales | yes (beta default), while DLSS upscales | `LEONIDA_MIP_BIAS=0` (`auto-soft` is milder); takes full effect from the next start |
| #3416 | `61f33457c` | diagnostics only, nothing drawn changes: a freeze report in the log after 15 s without a frame, the crash report shows the code around a fault without any of the game's bytes, repeated Streamline messages are logged once then every 1000th | the freeze report yes; the other two always | `LEONIDA_STALL_REPORT=0` turns the freeze report off; the other two have no switch |

Switches are set in the launcher's Advanced mode (Settings) or with `-More @{NAME='value'}` on the play scripts.

### Beta defaults

`beta-defaults.txt`, at the repository's root and on this branch only, lists the switches turned on here so that
the pull requests under test are tested: `LEONIDA_HEAP_TWIN=1` and `LEONIDA_MIP_BIAS=1`. `d3d12\scripts\play-nvidia.ps1`,
which every start on Windows goes through (the launcher and `scripts\play-d3d12.ps1` included), sets each one only
when the start does not set it already, and says at the start which it set ("Beta defaults ..."). A value you set
yourself always wins: in the launcher's Advanced mode, with `-More`, or in the F1 menu's file; `NAME=0` turns one
off. A variable set in your own PowerShell window does not count: the script clears the `LEONIDA_*` variables it does
not set before the start. `scripts/play-linux.sh` does not read the file.

## How it is made

`main`, then each pull request above merged in that order with `git merge --no-ff`. When two of them conflict on a
generated or documentation file, both sides are kept; a pull request that conflicts in code, fails to build or fails
its tests on top of the others is left out and named here.

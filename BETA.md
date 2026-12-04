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

| Pull request | Head | What it does | On by default here? | How to turn it off |
|---|---|---|---|---|
| #3378 | `d72ecd346` | DLSS and frame generation follow the title's "motion vectors jittered" flag: fixes the whole picture shaking with DLSS | yes (it is the fix) | `LEONIDA_DLSS_MV_JITTERED=1` brings back the old behaviour |
| #3399 | `4b9a9c1bd` | the title's graphics heap gets a write-only twin in the card's memory (needs resizable BAR) | no | it is off: `LEONIDA_HEAP_TWIN=1` turns it on to test it |
| #3400 | `404daa462` | keeps 512 MB under Windows' video memory budget on cards under 7.5 GB | yes, on those cards only | `LEONIDA_VRAM_MARGIN_MB=0` |

Switches are set in the launcher's Advanced mode (Settings) or with `-More @{NAME='value'}` on the play scripts.

## How it is made

`main`, then each pull request above merged in that order with `git merge --no-ff`. When two of them conflict on a
generated or documentation file, both sides are kept; a pull request that conflicts in code, fails to build or fails
its tests on top of the others is left out and named here.

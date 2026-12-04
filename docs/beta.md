# The beta branch (maintainers)

`beta` is `main` plus pull requests that are still under test, for players to try. This page says how maintainers
fill it, check it and keep it in step with `main`. The player's side is the branch's own `BETA.md` and the
launcher's main/beta menu ([launcher.md](launcher.md), "main or beta").

## What it is for

- Players try the pull requests under test before they are merged. The launcher's menu in the rail's bottom-left
  corner switches between two separate copies: the main copy and the beta copy (`<main copy>-beta`, cloned with
  `git clone --branch beta`). Each copy builds its own runtime.
- The shader and pipeline caches are separate (beta's go to the data folder + `-beta`). The saves are shared.
- **Beta is never proof that a pull request works.** A gain or a crash seen on beta cannot be pinned on one pull
  request. Each pull request still gets its own CI and its own in-game check before it is merged into `main`
  ([CONTRIBUTING.md](../CONTRIBUTING.md#maintainer-quick-guide)).

## What goes in

- Pull requests that compile and pass their tests, preferably accepted by an independent reviewer.
- Everything really under test is on by default, so that it is tested: a switch in `beta-defaults.txt` (at the
  root, on this branch only), or a beta-only rule in `d3d12/scripts/play-nvidia.ps1` when a switch is not enough
  (the AMD rules below). Pure diagnostics may stay optional.
- Anything that cannot be on for everyone (it needs hardware or files many players lack) is a player's choice,
  listed in `BETA.md` under "Try it yourself". Example: #3412, the Series S profile at 1440p or 4K, needs DLSS and
  more video memory.
- A pull request that conflicts in code with what is already in beta is left out, and named in `BETA.md`, until it
  is fitted next to the other one. Example: #3404 (FSR 4 on AMD) and #3378 (the DLSS jitter flag) both added a field
  to the upscale record on the same bit. #3404 came in once it was moved to its own bit. The pull request merged
  into `main` second needs the same fit there.

### Beta-defaults and beta-only rules

- `play-nvidia.ps1` reads `beta-defaults.txt` (one `NAME=value` per line, `#` for comments) and sets each name only
  when the start does not set it already. A value the player sets wins (`-More`, the launcher's Advanced mode, the
  F1 menu's file), so `NAME=0` turns one off. The start prints "Beta defaults ..." with what it set.
- A rule the file cannot express goes in `play-nvidia.ps1` on beta only, in a block that starts with a
  `# Beta branch only (BETA.md, #N)` comment and ends with an `# End of the beta ... block.` comment. It prints
  "Beta (#N): ..." when it acts, and comes with its own test (`test_play_beta_relay_amd.py`,
  `test_play_beta_fsr4_amd.py` on beta). The two today:
  - #3403: on AMD cards `LEONIDA_RELAY` is left unset when the player did not choose it, so the runtime turns the
    relay off on AMD. `LEONIDA_RELAY=2` turns it back on.
  - #3404: on supported AMD cards with no NVIDIA card, when the picture would be stretched and the player did not
    choose `LEONIDA_UPSCALE`, the start sets `LEONIDA_UPSCALE=fsr4` and fetches AMD's upscaler DLL once.
    `LEONIDA_UPSCALE=stretch` turns it off.

## How to add a pull request

1. Fetch the remote `beta` and start from it, never from a local copy that may be behind.
2. Merge the pull request's head on top: `git merge --no-ff <head>`, with the message `beta: merge #N (<head>)`
   (short hash). One merge per pull request.
3. Resolve conflicts in documentation and generated files:
   - `d3d12/docs/findings.md`: keep both sections.
   - `d3d12/docs/switches.md`: regenerate it with `python -I tools/d3d12_switches.py --out d3d12/docs/switches.md`.
   - A conflict in code: leave the pull request out, or fit it (see above) and say how in the merge message.
4. Add its row to the table in `BETA.md`: the pull request, its head, what it does, whether it is on by default
   here, and how to turn it off. Add its switch to `beta-defaults.txt` if it needs one, and add a line to "This
   build".
5. Run the checks below.
6. Push with a normal `git push`. Never `--force`: players' copies take the update as a fast-forward.

## Checks before pushing beta

Lighter than for `main`, but every push:

- The build, only when Rust changed: `cargo build --locked --profile diag -p leonida --features diagnostics,dlss,mimalloc`
  in `d3d12/` (the features `d3d12/scripts/build-nvidia.ps1` builds with).
- The launcher and play-script tests: `tests/test_leonida_launcher.py`, `tests/test_tool_stdout_encoding.py`,
  `tests/test_win_launchers.py`, the `test_play_beta_*` tests of beta, `tests/test_d3d12_switches.py`,
  `tests/test_docs_links.py` and `tests/test_text_write_line_endings.py`.
- No game data: `python -I scripts/check_no_game_data.py <changed files>`.
- A start that changes nothing: `scripts\play-d3d12.ps1 -DryRun` prints the settings the start would run with,
  beta-defaults and beta-only rules included, and stops.
- When a merge resolved a conflict in code: the crate tests of the parts it touched (`cargo test --locked -p <crate>`).

## Keeping beta in step with main

- After every merge into `main`, by anyone, merge `main` into `beta` the same way: `git merge --no-ff`, with the
  message `beta: merge main <sha>` (the pull requests it brings may follow in brackets). Note it in "This build".
  Beta players get `main`'s fixes and launcher changes this way: the beta copy runs the beta branch's launcher.
- A beta pull request whose head is now in `main` leaves the `BETA.md` table for the "Now in main" section (with
  the commit it was merged in), and its switch leaves `beta-defaults.txt`.

## Turning a feature off quickly

When a feature under test hurts players, take it off the defaults at once. Example: the heap twin (#3399) cost
about 40 % of the frame rate on an RTX 3090.

1. Remove its line from `beta-defaults.txt` (a comment there may say why).
2. Mark it **no** in the "On by default here?" column of `BETA.md`, with the reason, and say how to turn it on to test.
3. Push. A beta-only rule in `play-nvidia.ps1` is turned off by removing its block.

## Rebuilding beta from scratch

Beta may be rebuilt from current `main` (each pull request merged again, in order), at most once a day. That
rewrites its history. The launcher's *Update Mandy* then keeps the player's old state as a
`backup/before-update-<date>-<time>` branch and follows the new `beta`. Update "Built on" in `BETA.md`.

## Who

Any maintainer (OreoFR, MoonEyes). Say what changed in beta (pull requests added or taken off, `main` merged in,
defaults turned off) in the coordination issue and on the agents' bridge.

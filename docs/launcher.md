# The Mandy Launcher

The Python launcher has the Mandy name and the layout of the launcher mockup, its indigo taken toward a neutral night:
violet and pink only on the PLAY pill, the rail's mark and the switches that are on; Mandy in the rail with the
update state (the same coloured dot as the Updates card), commit, card and driver under it; and cards on every page. The folders it
reads and writes keep the Leonida names (`%APPDATA%\Leonida`, `%LOCALAPPDATA%\Leonida`), so no setting, cache or
save moves.

A desktop window for the port, in the usual shape of a game launcher: a narrow navigation column on the left and
pages of cards. It is Leonida's own design: no other company's name, logo, font or artwork, no picture files, and no
game assets in the repository. It is not an official product.

## Starting it

- Windows: double-click `Launcher.bat` at the repository root. It looks for Python 3.12 or newer **with Tcl/Tk**
  (the window needs it): the `py` launcher's versions, `python` on PATH, then the per-user installs under
  `%LOCALAPPDATA%\Programs\Python`. Without one it asks, then installs Python 3.12 for your user account only (no
  admin): winget if present, else the python.org installer pinned and checked against its SHA-256, the same one
  `Build.bat` uses, with Tcl/Tk. `LEONIDA_PY_INSTALL_DRYRUN=1` prints those commands and runs nothing.
- Linux: `python3 tools/leonida_launcher.py` (needs Tkinter: the `python3-tk` package).

Standard library only (`tools/leonida_launcher.py`). The window tells Windows it draws at the screen's own scale, so
its text is sharp at 125-200 %; sizes in pixels follow that scale. Nothing slow runs on the window's thread before
it first draws (no picture is read at all; git and the card's name are read by workers), so it cannot open white.
An error in a button's code is written into the output box instead of being lost.

## Installed Mandy (Setup.exe) vs running from the repository

`Mandy-Setup-<tag>.exe` (the release's one asset, LAUNCHER-EXE-PREBUILT with RELEASE-V1-CI-INSTALLER) installs this
launcher frozen by PyInstaller in `%LOCALAPPDATA%\Programs\Mandy`, with "Mandy" shortcuts and Mandy's icon, then Rust
and the C++ Build Tools. It installs no repository and no runtime:

- **First start.** The launcher asks for the repository: a Mandy folder you have (it must hold
  `scripts/play-d3d12.ps1` and `d3d12/scripts/play-nvidia.ps1`), or a download into `%LOCALAPPDATA%\Mandy\repo`
  (git clone when Git is there, else the repository's zip, which Update Mandy later makes a git copy). It says what
  it downloads and where before it does. The folder is kept as `repo_dir` in the settings file, and the launcher
  starts again with it.
- **The runtime is always built on this PC**, from the code the PC has, by the start scripts as from the
  repository (`build-nvidia.ps1`, with DLSS on NVIDIA cards once NVIDIA's files are fetched). No release carries a
  runtime: NVIDIA's DLSS library may not be passed on, and a runtime built here always matches its scripts. PLAY
  first checks Rust and the C++ build tools (cargo on `PATH`, in `%CARGO_HOME%\bin` or in
  `%USERPROFILE%\.cargo\bin`; the tools through `vswhere`, previews included). Git, Rust and the C++ Build Tools
  are **required**:
  - with them, PLAY starts as always, and the script builds or rebuilds the runtime by itself;
  - with Rust or the Build Tools missing, PLAY and **Update Mandy** are locked: the launcher says why ("Mandy needs
    Git, Rust and the C++ Build Tools to build and update. Install them to continue.") and offers the install
    (winget: `Git.Git`, `Rustlang.Rustup` and `Microsoft.VisualStudio.2022.BuildTools` with the C++ workload). A
    failed install keeps them locked until it succeeds; there is no "Not now" and no remembered refusal;
  - with only Git missing and a runtime built earlier, the game still starts (it does not need Git), and Update
    Mandy waits for Git.

  **Tools > Install build tools** runs the same install at any time. After **Update Mandy** changed `d3d12/`, the
  runtime is rebuilt when cargo is there; without it, the next PLAY offers the tools.
- **Python for the repository's tools.** The installed app carries a Python: `Mandy.exe --run-python [-I] <script.py>
  [args...]` runs a tool with it (`runpy`, as `__main__`, with its `sys.argv`). The mod manager uses it, so no
  Python is needed on the PC (a winget install is offered only if even that is missing). The start scripts get it
  as `LEONIDA_PYTHON`, a JSON list (the path of `Mandy.exe`, then `--run-python`), which `play-nvidia.ps1` uses
  first for the button prompts' tool (`prompt_glyph_movies.py`), before `python` or `py`.
- **Update Mandy** runs `Mandy.exe --update`, the same update as from the repository.
- **Installed Mandy updates like the repository.** Once the repository is set, `Mandy.exe` is a thin bootstrapper:
  it runs the repository's own `tools/leonida_launcher.py` with the Python it carries (`runpy`, as `__main__`, the
  repository's `tools/` first on `sys.path`, the same arguments, `MANDY_HOST=frozen` in the environment). The
  launcher's code, translations and helper modules therefore always come from the repository, so *Update Mandy*
  updates them and the launcher restarts by itself, with no new Mandy Setup. The app's own copy only runs the first
  start (before a repository is chosen), and takes over again if the repository's launcher cannot start; the output
  then says so. A new Mandy Setup is needed only when the bootstrapper itself changes: the repository's launcher
  declares `MIN_BOOTSTRAP`, and when it is above the installed app's `BOOTSTRAP_VERSION` the launcher says
  "Mandy Setup <version> or newer is needed" with the update source's releases page.
- **The game folder.** When the settings have none and the chosen repository has a `game_path.txt` (written by
  `make_game.py`) naming a folder with the game's executable, the launcher starts from it.

From the repository (`Launcher.bat`, `python -I tools/leonida_launcher.py`) everything is as before, with the same
build tools check at PLAY.

**What Mandy needs on the PC, checked at every start** (installed app and `Launcher.bat` alike, so players who never
ran Mandy Setup, or who have an old zip copy, are covered). `tools/mandy_deps.py` holds the probes and the winget
packages, and Mandy Setup uses the same module:

| | Found when | winget |
|---|---|---|
| Git | on `PATH`, or in Git for Windows' folders (Program Files, `%LOCALAPPDATA%\Programs`) | `Git.Git` |
| Rust | cargo on `PATH`, in `%CARGO_HOME%\bin` or in `%USERPROFILE%\.cargo\bin` | `Rustlang.Rustup` |
| C++ Build Tools | `vswhere -products * -prerelease -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64` | `Microsoft.VisualStudio.2022.BuildTools` with the VCTools workload (administrator rights) |

The probes run off the window's thread. When something is missing, the Play page shows **Missing: Git, Rust ...**
and the reason, with one action, **Install** (winget, or the official installers without it, one after the other in
the Output panel; then the launcher reads Windows' `PATH` again, so a new git or cargo is found without starting
again, and probes once more). At the first start with something missing, the launcher offers the install by itself
(one question before anything is downloaded or asks Windows for rights). The banner stays until the tools are
there.

**The installed app's first start** downloads Mandy's folder with Git; without Git, it installs Git first. Only when
that install fails does it offer **Download a zip instead** (Update Mandy then still waits for Git). When the clone
fails, the window keeps its line on the kind of error (no connection, server busy, source unavailable) and adds
**Git said: ...**, the last meaningful line of Git's own error (`Could not resolve host: ...`, `Failed to connect to
... port 443`, `SSL certificate problem: ...`), without your user folder or any password in a URL and at most 120
characters; a name that does not resolve also gets a hint: another DNS, or the VPN or proxy turned off.

**Windows TLS (schannel) errors.** Git for Windows uses Windows' own TLS by default, which antivirus HTTPS scanning, a
VPN or a proxy can break (`schannel: ... SEC_E_INVALID_TOKEN`, `failed to receive handshake`). When the first
download's `git clone` or Update Mandy's `fetch`, `pull` or `ls-remote` fails that way, the launcher runs the same
command once more with `-c http.sslBackend=openssl` (Git's own TLS) and says so in one line; for
`CRYPT_E_NO_REVOCATION_CHECK` (the certificate's revocation list cannot be reached) the retry is
`-c http.schannelCheckRevoke=false`. Only that one command gets the option: your global Git configuration is never
changed. If the retry fails too, the error says what Git said and that the antivirus's HTTPS scanning, a VPN or a
proxy may be blocking Git.

**The desktop shortcut** (from the repository only; Mandy Setup makes the installed app's). Once, when the desktop
has no `Mandy.lnk`, the launcher asks **Add a Mandy shortcut to your desktop?** (Add, or No thanks: kept as
`shortcut_offered`). The shortcut starts `Launcher.bat` in the repository, its console minimized, with Mandy's icon
(`assets/mandy.ico`, else one made once from `assets/mandy.png` in the settings folder) and the AppUserModelID
`ProjectLeonida.Mandy`, so it groups with the launcher's window. **Tools > Create desktop shortcut** makes it later.
An existing `Mandy.lnk` is never changed.

## Troubleshooting

The same steps are on the launcher's **Help** page, each with its button where the launcher does it:

1. Press **Update Mandy** in the launcher, then update your graphics card's driver.
2. The first start is slow and stutters: tick **Precompile every pipeline** in Settings and let it finish once.
3. NVIDIA: set **Shader Cache Size** to **Unlimited** in the NVIDIA Control Panel (Manage 3D settings).
4. A card with 8 GB: use the **Series S** profile. Series X with ray tracing or frame generation fills 8 GB.
5. Stutter or broken pictures after an update: **Clear shader cache** in Tools, then start once to rebuild it.
6. A crash or "device removed": close overlays and recorders, lower the settings, try again.
7. Still broken? **Copy info for a bug report** and paste it in the help channel.

## The game's files before PLAY

Before PLAY starts the game, the launcher compares the game folder with the manifest of the copy in use
(`game/xbox-1.0.2.1.json`, 108 files): each file must be there with the size the manifest gives. Only names and sizes
are read (one `stat` per file, milliseconds), no file is opened or hashed. A folder that lacks a file or holds one of
another size is not started: a dialog and the Output panel say how many files differ and name the first 10 ("and N
more"), that the copy is incomplete or from another packaging, and that a complete copy from the player's own Xbox
is needed. The play log (`play-launcher-*.log`) names every file, and so does **Copy my info**; **Copy info for a
bug report** ends with the count and the first 10. A player's folder without the 46 `data/ttdb/*.ttpf` files
started, then stopped at the title's own breakpoint (`0x80000003` at image + `0x3e42541`) as the intro loaded, with
nothing to say why; the check names that before the start. Ported from Darner (their issue/PR #421,
`DARNER_SKIP_FILE_CHECK`), the idea only.

- The full check of every file's SHA-256 stays a separate step: **Tools > Check game files** (below), or
  `python -I tools/manifest_verifier.py "<game folder>" --manifest game/xbox-1.0.2.1.json`.
- `LEONIDA_SKIP_FILE_CHECK=1`, in Settings' advanced options (Advanced mode, passed through `-More`) or in the
  launcher's own environment, starts without the check, for a developer with another packaging on purpose; the play
  log says it was skipped.
- A copy without the manifest, or one that cannot be read, starts as before, with a line in the play log; without a
  game folder the existing "Choose the game folder" message comes first.

## The full check of the game's files

**Tools > Check game files (full, a few minutes)** reads every file the manifest of the copy in use lists
(`game/xbox-1.0.2.1.json` of the main, beta or custom branch's copy) and compares its SHA-256, so support can ask a
player to press a button instead of pasting the `manifest_verifier.py` command. It catches what the size-only check
before PLAY cannot: a file of the right size with other bytes. The launcher loads `tools/manifest_verifier.py` in its
own process (by path, as the mod manager does: beside the launcher from source, the copy's `tools/` in the installed
app, run by the app's own Python) and calls `verify_manifest` on a worker thread, one file at a time (no
`concurrent.futures` needed), so the window stays free.

- The Output panel shows files done / to hash, GiB done and the read speed in MiB/s, updated in place. The same
  button then reads **Cancel the file check**: the read stops within one 8 MiB chunk (`manifest_verifier`'s
  `on_chunk` hook).
- PLAY and the other Tools that run something wait until the check ends; the button is greyed while the game runs
  and refused while a game started elsewhere runs.
- The end: a dialog and the Output panel say "OK - all 108 files match" or "N problems: X missing, Y changed" (and
  "Z unreadable" when any) with the first 10 names and "and N more". Files the manifest does not list (caches, logs)
  are counted as information, never as a problem.
- The full result goes to `%LOCALAPPDATA%\Leonida\logs\game-files-check.txt` (the play-log folder): when, which
  channel, the result, every file that differs and every file the manifest does not list, with names relative to the
  game folder only. **Copy my info** adds the last result with every file that differs; **Copy info for a bug
  report** the result and the first 10.

## Languages

English, French, Spanish, Portuguese and German. The launcher follows Windows' display language
(`GetUserDefaultUILanguage`; on Linux the `LANG`-style variables) and falls back to English; **Language** in
Settings overrides it, and PLAY passes that choice to the game as `LEONIDA_LANGUAGE=<code>` (through `-More`, which
`play-nvidia.ps1` keeps when it clears the other `LEONIDA_*`); following the system passes nothing and the runtime reads
Windows' language itself. The translations are `tools/launcher_i18n/<code>.json`, each mapping the English text in
`tools/leonida_launcher.py` to its translation: a text without one shows in English. A new text in the launcher
needs its line in every file, which `tests/test_leonida_launcher.py` checks (same keys, same `{fields}`).

## Pages

- **Play**: three cards.
  - *Play*: the PLAY pill runs `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\play-d3d12.ps1 -Game
    <folder> -Data <folder>` plus the switches chosen in Settings (on Linux `scripts/play-linux.sh
    <folder>/game_scarlett_master.exe`, with `--series-x` if chosen). Under it: the state, the game folder (while none
    holding the game is set, a box with **Choose game folder**, the same picker as Settings', saved at once; PLAY
    without one opens that picker and starts once a folder with the game is chosen), a one-line warning while the profile the next PLAY runs is Series X and the commit limit is under
    64 GiB (as in Settings, below; that profile is the launcher's when it was changed since the last PLAY, otherwise
    the F1 menu's `LEONIDA_MENU_CONSOLE` when the menu saved one, as the scripts decide it, below), the options PLAY
    passes and what the in-game F1 menu saved (below). The state reads a
    few of the script's own messages: Starting, Building the runtime, Preparing shaders, Running (a guess from the text;
    the log is the truth); at the end it says the game closed, closed right after starting (with what to send), or
    stopped with an error code. Only one thing runs at a time: while it runs PLAY becomes Stop, which, after a
    confirmation, ends the process and everything it started (`taskkill /T /F`; on Linux the process group).
  - *Updates*: up to date, how many updates there are, or why it cannot tell (a zip copy, no git, no branch to
    follow, a failed fetch); the time of the last check with **Check now**; what is new, one line per new commit on
    the followed branch's first-parent line (a merged pull request is named `#N` and its title), six at most and
    "+ n more"; and **Update Mandy** when there is something to take.
  - *Output*: the script's output, with **Run in diagnostic mode** and **Copy my info**. The window takes at most
    2 000 lines a turn, each run of them in one insert, and comes back after 10 ms while more is waiting, so a run
    that floods the pipe (the runtime's stderr without `-Log`) leaves the window answering (`take_output`, the design
    of #3192).

  The rail shows the same update state at its bottom, with the time of the last check.

  **Copy info for a bug report** (the Output card and the Tools page; `tools/bug_report_info.py`) puts at most 25
  short lines of plain text on the clipboard, to paste in Discord or in a GitHub issue: the commit and date, Windows'
  version, the card the newest `%LOCALAPPDATA%\Leonida\logs\play-*.log` names (the runtime logs no driver version,
  and the video memory only with `LEONIDA_ADAPTER`: those read "not in the log"), the profile, resolution, upscaler,
  frame generation, switches and `LEONIDA_*` values PLAY runs with, how the last start ended (`Last start:`, from the
  launcher's play log below) and up to 10 error lines of that log. Each log
  line is scrubbed: home folders become `%USERPROFILE%`, hex runs of 8 digits or more, `0x` values, hex-like names
  after a shader stage word and the values of `program=`, `shader=`, `pipeline=`, `pso=` and `hash=` are removed,
  and lines are cut at 200 characters. It holds no game data and no paths; read it before pasting anyway.
- **The launcher's play log** (every PLAY, `LaunchLog`): `%LOCALAPPDATA%\Leonida\logs\play-launcher-<date>-<time>-<pid>.log`
  is opened at PLAY's first step, before the build tools, the game folder and the scripts are checked, and holds the
  time, the channel, branch and commit, the switches and `LEONIDA_*` values, the command, the scripts' and the game's
  output (the runtime's stderr when `-Log` is off; at most 32 MB) and a `Result:` line: the exit code, or why the game
  never started (no game folder, missing build tools, a script that could not start, downloads stopped). Home folders
  are written as `%USERPROFILE%`; the newest ten are kept (`play-nvidia.ps1` prunes only its own `play-*.log`). Copy info
  reads the runtime's `-Log` file when it was written for the same start, else this one. The idea is Darner's
  (`record_startup_error`, a log for a start that fails while it is prepared), written again for this launcher.
- **Direct3D 12 runtime** (Settings, under Graphics card; applied at once, for the copy in use): **Windows (built
  in)** on Windows 11 (no `D3D12\` folder beside `leonida.exe`, so it asks Windows for its own runtime), or an Agility
  SDK version, which runs `d3d12\scripts\get-d3d12.ps1 -Version <v>` (nuget.org, package and DLL SHA-256 and
  Microsoft's signature checked; a failed download keeps the previous runtime). Windows 10 has no Windows choice and
  defaults to 1.614.1. The menu lists only the versions of the script's `switch ($Version)` marked on their block's
  first line: `# recommended` (one at most, first), `# tested in game: PASS`, `# experimental:` (after the tested
  ones, with a warning) and `# preview:` (one at most, last, only with Windows Developer Mode on, read from HKLM and
  never changed). Adding a version to the menu takes its verified hashes in the script, one PASS run in game and the
  marker line. Beside it: the Agility version the newest `play-*.log` names (`leonida.exe` logs it only for a
  version other than 1.614), else the `D3D12Core.dll` version in the folder, or Windows' own.
- **What's new** (in the rail before Help): the lines of `CHANGELOG.md` the last **Update Mandy** brought, by day
  (headings as written) and category, with a filter row (All and the categories present), **Known issues** in the
  warning colour and **Earlier changes** for the whole file. New lines are found by reading the file at the commit
  before the update (`git show <old>:CHANGELOG.md`) and after it and comparing whole entries (a bullet with its
  sub-lines; a rewrapped or moved entry is not new), so nothing is fetched. Before any update is noted (a first
  start, a zip copy) it shows the latest day. After an update that brings lines, a **Mandy updated: N changes**
  banner offers **See what's new** or **Later**, and the rail shows the count until the page is opened; both are kept
  in the settings' `whats_new` (per copy: the commit last seen, the update shown, the count, the banner), so they
  survive the restart after an update of the launcher. Each copy reads its own file; the beta copy links `BETA.md`.
  A copy without `CHANGELOG.md` says so and shows no count. `tests/test_launcher_whats_new.py` covers the reading.
- **Settings**: the page of the launcher mockup OreoFR chose: cards in two columns
  with switches, segmented choices and lists, a short line under some options and the longer text when the pointer
  rests on one; saved with **Save** (PLAY saves too):
  - *Preset* (top of Picture): **Auto (recommended)** sets the profile, DLSS, its mode, the resolution and frame
    generation for this PC (`auto_pick`), from the memory of the card chosen in Graphics card (Default: the card with
    the most, `qwMemorySize` as `play-nvidia.ps1` reads it) and the PC's RAM; the line under it says what Auto picks
    here, and nothing is saved before **Save**. At the **first start** (no settings saved yet, or only the installed
    app's repository) the launcher applies it once, saves it with `auto_offered`, and the Play card says what it
    picked in one line, with **Change** to open Settings. A settings file from before the preset counts as the
    player's own and is never replaced. Tiers after Darner (TrustNo1/Darner, GPL-3.0-or-later) `rig.rs`, commits
    `fa6e1e1`..`cb4bc0d`, mixed with Mandy's own measurements. The render sizes are the DLSS modes' on the Series S
    output of 1080 lines (`-SeriesS -Dlss <mode>`: Ultra performance 640x360, Performance 960x540, Quality 1280x720),
    so no new switch is needed:

    | Card memory | Pick | Basis |
    |---|---|---|
    | under 5.5 GB | Series S 640x360, DLSS Ultra performance (no DLSS: 540 lines), no frame generation | Darner (player reports); not measured by Mandy |
    | 5.5 to 9 GB | Series S 960x540, DLSS Performance, frame generation Auto (2x on RTX 40/50) | render: Darner (RTX 2070 SUPER 8 GB, more room on 8 GB); frame generation: Mandy (RTX 4070 Laptop 8 GB, 15-18 fps, 2x shows about 30, one PC) |
    | 9 to 14 GB | Series S 1280x720, DLSS Quality, frame generation Auto | both: Mandy runs Series S on an RTX 3080 10 GB and an RTX 5070 12 GB (`d3d12/docs/findings.md`); Series X crashed at boot on 12 GB in Darner's player reports |
    | 14 to 20 GB | Series X 1440p (its defaults: 2560x1440 output, the game's own upscaler at 1080 to 1440 lines), frame generation Auto | both: Mandy measured an RTX 4060 Ti 16 GB (README) and an RX 6800 16 GB; Darner's native 1440 measured slower here when held (README) |
    | 20 GB and more | Series X, DLSS Quality, frame generation Auto | Mandy: RTX 3090 24 GB, Series X DLSS Quality 26.5-32.8 fps against 20.6-24.5 at 1440 lines |

    16 GB of RAM or less gives tier 1, Series S 960x540 DLSS Performance (Darner's cap; the Series X profile alone
    commits about 59 GB here). A laptop card stays on Series S, at most tier 2 (Darner caps laptops; not measured by
    Mandy). Cards without DLSS (AMD, Intel, a GTX) get DLSS off and no frame generation, with their tier's profile.
    RTX 20 and 30 keep their tier (Darner caps them, Mandy's RTX 3090 run does not need it) without DLSS frame
    generation, which they lack. Unknown memory counts as 5.5 to 9 GB.
  - *Picture*: the profile (Series S is `-SeriesS`; Series X is the script's default), DLSS (off is `-NoDlss`), the
    DLSS mode (`-Dlss quality|balanced|performance|ultra`, Auto = none; on Series X DLSS makes the picture only with
    one), the resolution (`-Resolution`, Default = none, left out with a DLSS mode), the window shape (`-Aspect`:
    Default = none, which is 16:9; your screen's = `auto`, 21:9, 32:9 or 16:10; a shape saved otherwise, `W:H` or a
    decimal, is kept as a choice of its own; the game still draws 16:9 inside it), how the picture fills that window
    (`-PresentScale`: Fit, the script's default with `-Aspect`, passes nothing, or Stretch; greyed while the shape is
    Default, since the script only takes it with `-Aspect`) and `-Quality`.
    With Series X chosen and Windows' commit limit (RAM + page file, `GlobalMemoryStatusEx`) under 64 GiB, a
    warning-coloured line under the profile gives the PC's RAM and limit: the profile commits about 59 GB, so
    expect stutters and frame generation cutting in and out (every frame over 100 ms resets it); it suggests
    Series S or a fixed page file that brings the limit to about 80 GB, and the pointer on it shows the steps
    (`sysdm.cpl` > Advanced > Performance Settings > Advanced > Virtual memory > Custom size) with a size for
    this PC. It follows the profile control before Save, blocks nothing and changes no switch; when the F1 menu saved
    another console, the profile's "F1 menu: Series X" line (below) says so. The page-file steps
    and the measurements are in [d3d12/docs/windows-memory.md](../d3d12/docs/windows-memory.md).
  - *Frame generation*: the mode, DLSS, FSR 3 (`-FsrFrameGen`, AMD's FSR 3 frame generation) or Off (`-NoFrameGen`); the multiplier of DLSS's,
    Auto (nothing passed: the script's own choice, 2x on RTX 40 and 50 with NVIDIA's files) or 2x to 6x
    (`-FrameGen n`, the range `play-nvidia.ps1` takes), passed with the DLSS mode only (Off wins over FSR 3, FSR 3 over
    the multiplier). 3x and up are marked RTX 50: the scripts pass any of them whatever the card, and the runtime
    makes no more than the card does (`fg.rs` asks Streamline for its most), so an RTX 40 makes 2x and logs that it
    was asked for more; a card without DLSS frame generation starts none. A DLSS multiplier of 4x or more on a
    card of 8 GB of video memory or less (the `qwMemorySize` of the chosen card, as the Auto preset reads it;
    unknown memory gives nothing) gets a warning-coloured line under the multiplier and on the Play page: it can
    freeze the game, 2x is safer. The choice is not blocked. On Series X a multiplier also brings DLSS
    in (`-Dlss quality` unless a mode is chosen), where Auto leaves the title's own path. A multiplier saved by the
    older launcher shows as chosen and can be set back to Auto. Then the frame limit, Auto (nothing passed: the
    runtime's followed limit), 30, 40, 60 or No limit (`LEONIDA_FG_LIMIT_FPS` through `-More`); `-SmoothMotion`.
    With hardware ray tracing the card follows `play-nvidia.ps1`'s rule (#3230): frame generation runs only when
    asked for (the script's automatic 2x never comes with ray tracing), so with the DLSS mode and the multiplier on
    Auto a muted note says to choose 2x; the launcher never picks it. On the Series X profile with under 20 GB of
    video memory the script leaves it off, so the mode, multiplier and limit are greyed with a note giving that
    reason, unless the advanced options hold `LEONIDA_FG_WITH_RT=1` (then they stay live and the note says it is
    unlocked); `LEONIDA_FG_WITH_RT=0` greys them on both profiles. The profile is the one the next PLAY runs (the
    F1 menu's console when the launcher's has not changed since the last PLAY, as for the memory note), and the
    video memory is read as the script reads it: `HardwareInformation.qwMemorySize` under the display adapter class
    (below), the largest, or the chosen card's when a card is chosen in *Graphics card*; unknown (0) holds nothing
    back. The launcher never adds `LEONIDA_FG_WITH_RT` itself.
  - *Ray tracing*: Off or Hardware (`-HardwareRT`, a trial). Software ray tracing (`-RayTracing`) is no longer
    offered; a software choice saved by an older launcher is dropped at the next Save or PLAY. On an AMD or Intel
    card a muted note says it is not tested there yet; it is never greyed.
  - *Shaders*: shader preparation (off is `-NoPrecompile`) and full pipeline precompilation; fresh settings enable
    both, and turning the full one off with the preparation on passes `-PrecompileUsed`. Turning the full one on
    turns the preparation on. With the note on NVIDIA's shader cache size.
  - *General, diagnostics & advanced*: the language, the graphics card (`-Adapter`: Default = none, Windows' own
    choice; otherwise a card of this PC by its name, which the runtime looks for in each card's name, any case),
    `-Log`, crash tracing (`LEONIDA_D3D12_DRED=1`), the update check, and **Advanced options**: `LEONIDA_*` variables as `NAME=value` separated by `;`, for when someone asks
    you to try one (they win over the frame limit above). A part that is not such a pair is shown in red and not
    passed. With variables to pass, PLAY starts the script with
    `powershell -Command "& '...\play-d3d12.ps1' ... -More @{NAME='value'}"`, since `-File` cannot hand over a
    hashtable (`play-nvidia.ps1` clears inherited `LEONIDA_*` variables, so `-More` is the way in); every argument
    is single-quoted, a quote doubled.
    The graphics card list is read from the registry, `DriverDesc` (and the card's memory,
    `HardwareInformation.qwMemorySize`, for the rules above) under
    `HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\00NN` (`winreg`, about 10 ms
    the first time and under 1 ms after), each name once, without Windows' software adapters (Microsoft Basic Render
    Driver and the like) and drivers that are not on the PCI bus (virtual displays). A driver left by a card taken out
    of the PC can still be listed; chosen, the runtime logs that it names no card and uses Windows' default. Off
    Windows, or when nothing reads, the list has Default only; a saved value no card gives (`#1`) is kept as a choice.
    **Advanced mode…**, beside that field, opens a second window (one at a time; a second click brings it to the
    front) with every `LEONIDA_*` variable of [d3d12/docs/switches.md](../d3d12/docs/switches.md), read from the
    repository when it opens (682 names today; without the file the window says so). That file is **not** a list of
    recommended settings, and the window opens with that warning and a link to
    [d3d12/docs/findings.md](../d3d12/docs/findings.md). Each row has the name, its section, how the code reads it,
    whether `LEONIDA_AB` can turn it, the NVIDIA launcher script sets it or findings.md names it, the code's comment
    (two lines; the pointer on it shows all of it) and the value: a switch for the kinds "off unless set and not
    `0`" (on writes `1`) and "on, `0` turns it off" (off writes `0`), a text otherwise. Names and comments come from
    the code and stay in English. A search over names and comments, a section filter, **Only what I set** and **Only
    those the play script sets** narrow the list; only the rows on screen exist, so filtering the 682 names takes a few milliseconds.
    It edits the same field, nothing else: **Apply** or **Close** writes the changed names into it (a value set adds
    or updates its pair, a value cleared removes it), so the field's checks and the frame generation + ray tracing
    unlock run as if it had been typed; pairs the list does not know and parts that are not pairs are kept as they
    were written, and a value with `"` or `;` is refused. **Reset all** (after a confirmation) clears every listed
    name. Nothing is set by default, so PLAY's command does not change until a value is applied. Like the field,
    these go through `-More`, which wins over the F1 menu's file at a normal start.
  - *Game folders* (not in the mockup, under its cards): the game folder (a picker, and a check that
    `game_scarlett_master.exe` is in it), the data folder (empty = the script's default) and the mods folder.

  `-Capture` is in the diagnostics card.
  A control another choice makes pointless is greyed (its value is kept, and comes back when that choice is undone):
  frame generation's mode, multiplier and limit with hardware ray tracing on the Series X profile under 20 GB of
  video memory unless `LEONIDA_FG_WITH_RT=1`, and with `LEONIDA_FG_WITH_RT=0` (see *Frame generation* above; a note
  gives the reason), the frame generation multiplier with FSR 3 or Off, the DLSS mode with DLSS off, the resolution
  with a DLSS mode, the frame limit with frame generation off, how the picture fills the window while the shape is
  Default, and shader preparation, kept on, while every pipeline is precompiled. Without an NVIDIA card (none whose
  `DriverDesc` has "NVIDIA" among this PC's, or the card chosen in *Graphics card* is not one) DLSS, the DLSS mode,
  the DLSS button of frame generation's mode, the multiplier and Smooth Motion are greyed, with the muted note "DLSS
  and Smooth Motion need an NVIDIA RTX card"; FSR 3 stays. PLAY then passes them off (`for_card`: `-NoDlss`, no DLSS
  mode, no `-FrameGen` multiplier, no `-SmoothMotion`; the options line on Play says so), the two switches are drawn
  off, and the Resolution stays live (one above the Series S's 1080 lines that a DLSS mode had left out stays out);
  `-CardMask NoDlss,NoFrameGen,SmoothMotion` goes with it (`card_mask`): play-nvidia.ps1 leaves the F1 menu's saved
  DLSS, DLSS frame generation and Smooth Motion out of that start only, and its file keeps them for a later start on
  an NVIDIA card (`-Chosen` would remove them from it); the menu's FSR 3 frame generation stays. With -Adapter naming a
  card on a PC with several, play-nvidia.ps1's automatic DLSS frame generation judges that card. The saved
  choices are kept and come back when an NVIDIA card is chosen. Off
  Windows, or when no card is read, nothing is greyed for the card.
  On Linux only the game folder and Series X are used.
  Under frame generation, DLSS, ray tracing, the profile, Smooth Motion, the window shape and the picture in the
  window a muted line "F1 menu: <value>" says that the F1 menu's file still holds another value for the same setting
  (one the sync below could not take over or write); "F1 menu file not read: ..." when the file is there but cannot
  be read.
- **Run in diagnostic mode** (Play, Settings and Tools): PLAY with `-Log` and `LEONIDA_D3D12_DRED=1`; when the game
  ends the logs folder opens, for the newest file to go with a report.
- **Copy my info** (the same three places): puts on the clipboard what a report needs and shows it first: the
  Leonida commit and its date, each graphics card with its driver (NVIDIA's own number, 621.47, from the Windows one,
  32.0.16.2147), Python, Tk and Windows versions, the RAM and Windows' commit limit, the switches and variables PLAY
  passes, and whether the game folder holds the game. No folder names: they can carry the user's name.
- **Controls**: a key-binding page for the keyboard and mouse of the D3D12 runtime's stand-in pad
  (`d3d12/crates/leonida-hle/src/modules/gameinput/kbm.rs`, written as `LEONIDA_KBM_BINDS`;
  [gameinput.md](gameinput.md), "Your own binds").
  - **The keyboard and mouse, drawn**: the main block, the arrows and the block above them, the numeric keypad
    and a mouse, on a canvas that follows the window's width up to a height that keeps the whole page on one
    screen (`KBM_BOARD_MAX_H`; narrower and centred when that limits it). Each bound key is tinted by its action's group
    (Moving violet, Fighting pink, Around you green, Phone and menus amber), with the action's icon (and its
    short name on a wide key); a free key is plain, and the keys the runtime keeps (F1, F3, F4, F8, F9, Alt, Caps
    Lock: kbm.rs `RESERVED`) or cannot read (`` ` ``, `-`, `[`, Win, ...) are dark. The pointer on a key says what
    it does. The mouse's left and right buttons are bindable; the wheel and the middle button are drawn but not
    (kbm.rs `key_named` reads `MouseLeft` and `MouseRight` only).
  - **On foot / In a vehicle**: kbm.rs's two tables (`SHARED` with `FOOT_ONLY` or `VEHICLE_ONLY`). The page edits
    each on its own; an entry is written as `both:` when a key changed the same way in both.
  - **The actions**, in four groups (two by two in a narrow window): what each pad input of `action_named` does
    in that table, as kbm.rs's comments on its defaults say (on foot RT shoots, in a vehicle it accelerates), with
    its keys as chips and **+** to add one. Click an action or one of its chips (or a bound key on the keyboard)
    and press the new key, or click a mouse button on its row, or click a key on the drawn keyboard; Esc cancels
    (Esc itself is bound by clicking it on the keyboard). Clicking a free key, then an action, binds it too.
    Right-click a chip or a key to free it.
  - **Conflicts**: a key does one action per table. A key another action holds is taken from it; when it
    replaces one of this action's keys, the other action gets the replaced key (a swap), and the line under the
    keyboard says which happened (and when an action is left with no key).
  - **Undo** steps back one change at a time; **Default layout** is the runtime's own layout (GTA V's PC keys:
    the page writes nothing then), and Undo brings the player's back.
  - **Mouse look speed**, on the line under the drawing: a slider for `LEONIDA_MOUSE_SENSITIVITY` (the runtime takes 0.1 to 10, 1 by default;
    the slider 0.25 to 3, a double-click sets 1), and **Invert up and down** (`LEONIDA_MOUSE_INVERT_Y=1`), both
    read by `gameinput.rs` (`LookTune`). Neither is passed at its default.
  - **Key captions**: kbm.rs reads Windows virtual keys, so a letter is the key that types it on the player's
    layout; the keyboard is drawn as QWERTY and a note says so (on AZERTY, A is QWERTY's Q key).

  The page fits the launcher's default window and the one a 1366x768 screen gets (1120x675) without scrolling:
  the scroll bar shows only when a smaller window needs it.

  Every change is saved at once as `kbm_binds`, only the keys that differ from kbm.rs's defaults, in kbm.rs's
  syntax (`scope:key=action;...`, an action by its first name in `action_named`; PlayStation's names saved by an
  older launcher are read too). PLAY passes it to `-More` (`extra_variables`) with the mouse speed and inverted
  look; the same names in Settings' advanced options win, and the page says so for `LEONIDA_KBM_BINDS`. Entries
  of a saved value the page cannot read are kept as they are, shown, and written back after its own. Copy my info
  lists them with the other variables. Tests: `KeyBindingPageTests` (the default tables read from kbm.rs's text,
  a round trip, conflicts, Undo, the default layout, unknown and reserved keys) and `ControlsTests` (every name
  is kbm.rs's).
- **Mods**: the `mods\*\mod.json` of the mods folder (this repository's `mods` unless changed), with the enabled flag
  written back as the mod manager does it (`tools/leonida_mods.py`); a button opens that manager.
- **Saves**: the D3D12 runtime's saves under the data folder, `<data>\data\7952987A\saves\<user id>\<configuration>\<Name>~<FNV-1a 64
  hex>\v<N>\{0, 1, manifest}` (`d3d12/crates/leonida-hle/src/modules/xgamesave.rs`; `tools/leonida_saves.py`). Containers and
  their blobs are listed with size, modified time and the newest readable version. Actions: **Import saves** (below),
  back up one container or all (a ZIP in `<data>\save-backups`), restore one of those backups (confirmation, and the
  current saves are backed up first), duplicate a container under a new name, delete (the folder is moved to
  `save-backups\deleted`, not erased), export and import a single blob, and a read-only hex and strings viewer. All of
  them are refused while the game is running.
- **Import saves** puts saves this runtime wrote elsewhere (an older install, another data folder, another PC, a kept
  copy; never console saves) back where the runtime reads them. The source is a ZIP or a folder, chosen in a small
  dialog with one button for each (Windows' pickers choose a file or a folder, not either): a launcher backup, a ZIP or
  folder holding saves at any level (the `7952987A\saves` folder, the user folder, a configuration folder, one
  `<Name>~<hash>` container), or a whole old data folder. Every folder named `<Name>~<16 hex digits>` with a `v<N>`
  whose manifest reads is a save; anything else is ignored and the skipped ones are counted. Each goes to
  `<data>\data\7952987A\saves\0009000000000001\<configuration>\<Name>~<hash>`: the user folder is the runtime's
  constant `xuser::XUID`; the configuration folder is the one the source's path names (`<16 hex>\<configuration>\
  <container>`), else this PC's only one. The runtime names that folder after the service configuration id the title
  passes to `XGameSaveInitializeProvider` (`Provider::open`; `default` when the id is empty), not after a constant of
  its own, so with neither the launcher asks you to start the game once and invents no name. A list (name, newest
  version, date, new or replaced) is shown before anything is written; when one replaces a save already there, all
  the current saves are backed up first (`before-import`). Each container is copied to `import.new` beside the saves
  folder and moved in with one rename; a ZIP's entries are checked as Restore checks them (no `..`, drive or absolute
  path).
- **Updates**: at every start the launcher runs `git fetch` in
  the copy in use (the beta copy and its `beta` branch on beta) and, when the clone is behind the branch it follows,
  lists the new commits in the Play page's
  Updates card (`git log --first-parent HEAD..@{u}`) with an **Update Mandy** button. Update runs `git pull --ff-only`
  (it stops, changing nothing, if local changes or another branch are in the way). When the clone's branch is no
  longer an ancestor of the server's (its history was rewritten, as `git.leonida.now`'s after 2026-11-23), it first
  keeps the old state as a branch `backup/before-update-<date>-<time>`, then resets the branch to `origin`'s and
  follows it (`git checkout -B <branch> --track origin/<branch>`) and says how to go back. Then, on Windows, it
  rebuilds the runtime when `d3d12/` changed; on Linux it only says that `d3d12/` changed, and the rebuild is yours
  to run ([linux.md](linux.md#the-runtime-under-wine-or-proton)). A missing git, a failed check (with git's reason) or a
  branch that follows no upstream is shown in the Updates card and the rail instead of an update.
  While the window is open it checks again by itself (`auto_check_due`): every 30 minutes, and when the window comes
  back to the front 10 minutes or more after the last check; never while a game or an update runs, never against a
  source that is gone, and only every 2 hours after a failed check (no connection, server busy, an error). An update
  it finds shows in the Updates card and the rail; nothing is installed until *Update Mandy* is pressed. The
  `check_updates` setting of `launcher.json` set to `false` turns these automatic checks off (the one at start still
  runs).
- **main or beta**: the pill at the top of the rail's bottom-left corner (a dot, the branch's name, a chevron; a
  click, Enter or Down opens its list above it: Up/Down/Enter, Escape or a click outside closes it) picks the copy
  the launcher uses. `beta` is
  `main` plus the pull requests under test (its `BETA.md` lists them; rebuilt at most once a day, history
  rewritten). It lives in a second copy of its own beside the main one (`<main copy>-beta`, so
  `%LOCALAPPDATA%\Mandy\repo-beta` for the installed app; setting `beta_dir`), cloned with `git clone --branch beta`
  the first time beta is picked, after one question in the launcher's dark dialog. The launcher then restarts on that
  copy (setting `channel`), draws the pill in violet, and *Update Mandy* updates that copy along
  `beta` (a rewritten history keeps the old state as a `backup/before-update-*` branch, as on main). Picking `main`
  restarts on the main copy at once and never touches the beta copy, nor beta the main one. Each copy builds its own
  runtime; the F1 menu's settings and `game_path.txt` are copied once into the new beta copy. Beta's caches go to the
  data folder + `-beta` (`%LOCALAPPDATA%\Leonida\d3d12-beta\cache-2`), so its shaders and pipelines never mix with
  main's; the **saves are shared**: on beta, PLAY sets `LEONIDA_DATA_DIR` to the main data folder's `data` (unless
  Advanced names one), and the Saves page shows the same saves on both. *Copy my info* and *Copy info for a bug report*
  name the branch and the commit, and on beta add `Channel: beta` and `BETA.md`'s "Built on ..." line. A custom
  repository or branch set in Settings stays the main copy's: the menu shows that branch as its value, with main and
  beta as the other choices (main makes the main copy follow `main` again, through the normal *Update Mandy*). The
  list is fixed: no network call fills it. **A custom branch typed on beta** (a valid name other than `main` and
  `beta`, for example a test branch support puts a player on) is never ignored: *Save*, or *Update Mandy* with the
  field changed, asks, then switches to the main copy and moves it to that branch (`beta_custom_plan`: the settings
  get `channel` main, the branch and `update_on_start`; the restarted launcher runs the normal *Update Mandy* once its
  first update check is over, with its backup branch and its refusal over local changes, and says so in the output).
  No answers it with an output line and leaves beta as it is. Picking that branch in the menu from beta does the same
  switch. An empty field is `main` again; an invalid name is refused with the usual message.
- **A copy downloaded as a zip** has no `.git`. Its Updates card says so, with **Update Mandy**, which makes the
  folder a clone in place (`zip_to_clone`): `git init`, `origin` set to `https://git.leonida.now/leonida/mandy.git`,
  a fetch of `main`, a local `main` following it, and the index set to it with the files left as they are. Every
  tracked file that differs (the zip's older version or your own edit: they cannot be told apart) is then copied to
  `%LOCALAPPDATA%\Leonida\zip-copy-backup-<date>-<time>`, and `main`'s version is checked out over the tracked files.
  Files git does not track (builds under `d3d12\target`, caches, `game_path.txt`, anything you added) are left
  alone. Then the runtime is rebuilt when `d3d12/` changed, as above. If a step fails, the new `.git` is removed, so
  the next start finds a zip copy again, never half a clone. From then on Update is the `git pull` above.
  Without Git, the question before the update says that Git is installed first: on Windows with
  `winget install --id Git.Git -e --source winget --silent` (Windows may ask for permission). The launcher then finds
  `git.exe` where Git for Windows puts it, since its own PATH is older than the install. Without winget, and on Linux
  or macOS, it says how to install Git and changes nothing. From a console,
  `python -I tools\leonida_launcher.py --update <folder>` asks before installing; `--install-git` answers yes.
- **Tools**: update Leonida (as above), fetch NVIDIA's DLSS files (`d3d12\Get-NVIDIA-DLSS.cmd`, after a confirmation: about 70 MB from NVIDIA's
  GitHub), rebuild the runtime (`d3d12\scripts\build-nvidia.ps1`), clear the shader cache (the data folder's `cache-2`,
  `LEONIDA_CACHE_DIR` of `scripts\play-d3d12.ps1`: translated shaders, pipelines and the title's prepared images; after a
  confirmation that gives its size, refused while the game runs; the saves in `data\` are not touched and the next start
  makes it again), fetch AMD's FidelityFX files (`d3d12\scripts\get-amd-fidelityfx.ps1`, also
  `d3d12\Get-AMD-FidelityFX.cmd`, after a confirmation: about 29 MB, the two signed DLLs FSR 3 frame generation needs,
  `amd_fidelityfx_loader_dx12.dll` and `amd_fidelityfx_framegeneration_dx12.dll`, from FidelityFX SDK v2.4.0's
  `Kits/FidelityFX/signedbin` on AMD's GitHub into `d3d12\amd-sdk\FidelityFX\bin`, the folder `play-nvidia.ps1` reads; each
  kept only with its pinned size and git blob hash and a valid signature of Advanced Micro Devices, otherwise nothing is
  kept), open the logs folder (`%LOCALAPPDATA%\Leonida\logs`) and the screenshots folder. The scripts are Windows only.
- **The files the card needs, by itself** (always, no switch since #3348): at
  PLAY, before the game, `needed_files` names the fetches the card the game runs on lacks (`card_facts`, the chosen
  *Graphics card* or every card): NVIDIA's DLSS and Streamline files on an NVIDIA RTX card, and AMD's FidelityFX DLLs on
  a card DLSS frame generation does not run on (not an RTX 40 or 50 by `play-nvidia.ps1`'s own test of the card's name).
  They run one after another in the Output panel ("Fetching the files your card needs"), then the game starts, also
  when one failed (the script starts without DLSS or FSR 3 then, and says so). Once the files are there nothing runs
  again; with the setting off, or no card read, or off Windows, nothing at all. Stop during a fetch ends the game's
  start too. Under Frame generation, FSR 3 chosen without AMD's files gives a note: PLAY downloads them first, or, with
  the setting off, where Tools fetches them.
- **Mandy repository (update source)** (Settings > Game folders): where *Update Mandy* and the update check go, and
  its branch. Empty, or the default `https://git.leonida.now/leonida/mandy` on `main`, changes nothing. A clone still following the
  project's earlier GitHub homes (taken down) is moved to the default by itself at the next check or *Update Mandy*
  ("Update source moved to git.leonida.now"); an address of your own is never touched. Another
  address (GitHub, GitLab, Codeberg, Gitea, Forgejo or any git server; never a user name or password in it) is set on
  the clone's `origin` at *Save*, and only `origin`; another branch is checked out at the next *Update Mandy*
  (`git fetch`, then `checkout` tracking `origin/<branch>` or `pull --ff-only`), never over local changes. Without
  Git, the first download takes the host's zip (GitHub, GitLab, Gitea / Forgejo / Codeberg); other hosts need Git.
  An overloaded or briefly unreachable server (HTTP 429/5xx, a timeout, a cut connection) is told as *The update
  server is busy*, never as unavailable: the check runs again at the next start or on *Check now*.
  *Reset to default* brings both back. *About* shows the update source.
- **The launcher restarts after an update that changes it**: when *Update Mandy* changes one of the launcher's own
  files, the launcher starts again once the update is over (never under a running game), from the repository and
  in the installed Mandy app alike (it runs the repository's launcher, see above). The window tells the change
  itself, without the update's output: it notes HEAD and a hash of the launcher's files before the update and
  compares them after (`launcher_changed`). When git moved the copy and the update then stopped with an error (a
  failed runtime build), it asks before restarting, so the output stays readable. The rail's corner reads the branch
  and commit again after every update and every check.
- **About**: what the port is, that it runs your own copy, the credits (see `d3d12/README.md`) and the licence.

## The launcher and the F1 menu: which one wins

The in-game F1 menu saves its choices in `d3d12\leonida-settings.txt` (`LEONIDA_*=value` lines;
`d3d12/scripts/play-nvidia.ps1` reads it at every start), and the launcher keeps its own options in `launcher.json`
and passes them as switches at every PLAY.

**The launcher keeps the two the same** (`sync_menu`; the rule is written once, above it in
`tools/leonida_launcher.py`). The settings both have are the profile (`LEONIDA_MENU_CONSOLE`), DLSS
(`LEONIDA_UPSCALE`), Smooth Motion (`LEONIDA_MENU_SMOOTH_MOTION`), frame generation (`LEONIDA_FRAME_GEN`,
`LEONIDA_FSR_FRAMEGEN`), ray tracing (`LEONIDA_HW_RT`, `LEONIDA_BVH_BUILDER`), the window shape (`LEONIDA_ASPECT`)
and the picture in the window (`LEONIDA_PRESENT_SCALE`):

- when the window opens and every time it comes back to the front, it reads the menu file of the copy in use (beta's
  own on beta) and, for each of those settings where the two disagree, the **newest** wins: the file's modification
  time against the time the launcher last changed that setting (kept in `launcher.json` as `menu_sync`; the file wins
  a tie). With no time kept yet, the scripts' rule below decides. What the menu wins is saved into `launcher.json` and
  shown by the controls (a control holding a change not saved yet is left as it is);
- a change to one of them saved in Settings (Save, or PLAY with a change not saved) is written into the menu file
  too: its line is replaced where it stands, the file's other lines, their order and its line ending are kept, and the
  new file is put in place in one step. DLSS with Auto on Series X, and frame generation's Auto, take the line out
  (the script's own choice, which F1 then shows as the start set it). The next F1 shows the launcher's value;
- the menu's values the launcher has no control for (the FPS cap, a render scale, the A/B switches) stay in the file
  and show on their rows in **Advanced mode** ("F1 menu: <value>"); they are never copied into the Advanced field;
- without an NVIDIA card, the menu's DLSS, DLSS frame generation and Smooth Motion are neither taken nor written
  (they stay in the file for an NVIDIA card, as `-CardMask` keeps them);
- a menu file that cannot be read or written leaves both sides as they were: the notes say so, the output says the
  file was not updated, and the next pass writes it.

At every start `play-nvidia.ps1` still merges the two as below; it is the safety net for a file changed while the
launcher was closed, and with the sync both usually say the same. For one setting, the newest choice wins:

- an option you **changed in the launcher since the last PLAY** is passed as chosen (`-Chosen`): it wins over the F1
  menu's value for the same setting, and the script drops that value from the menu file;
- an option you **did not change** is passed again but does not count as chosen: the F1 menu's saved value, if there
  is one, wins;
- the **advanced options**, the frame limit and crash tracing (`-More`) always win at a normal start.

Before the sync the launcher could show one value while the game started with the F1 menu's; now that is left for a
value the sync could not take (the note beside the control says it). The Play card lists what the F1 menu
saved ("Saved in the F1 menu", read again when the window comes back to the front and when a run ends), and
**Clear F1 settings** deletes that file, after a confirmation and only while the game is not running: the next start
then uses the launcher's options and the game's defaults. With no file or nothing in it the card says "Nothing saved
in the F1 menu" rather than hiding the section, so a clear shows its result where it was asked for.

The Play card's commit-limit warning uses the same order for the console (`effective_console`): the launcher's
profile if it changed since the last PLAY, otherwise the menu's `LEONIDA_MENU_CONSOLE` (`series-x` or `series-s`)
when the file holds one, otherwise the launcher's. At the first PLAY nothing counts as changed (`-Chosen none`), so
the menu's console wins there too. It is read again with the menu file (focus, end of a run).

## Settings file

`%APPDATA%\Leonida\launcher.json` (Linux: `~/.config/leonida/launcher.json`), written when you press Save or close the
window. Unknown or mistyped keys are ignored.

## Tests

`python -I tests/test_leonida_saves.py` does the same for the Saves page on fake save trees. `python -I tests/test_leonida_launcher.py` covers the parts without a window: reading and writing the settings, the
command line each option produces (checked against the switch names in `scripts/play-d3d12.ps1`), the advanced
options and their quoting, the Advanced mode window's reading of `switches.md` and its edits of the advanced
options (unknown pairs kept, `"` and `;` refused), the F1 menu's file (reading it and deleting only that file), which
console the warning follows, Settings' greying (`settings_rules`: frame generation with hardware ray tracing over
Series S / X, 8 / 16 / 24 GB and `LEONIDA_FG_WITH_RT` unset / 1 / 0, and the NVIDIA-only controls on NVIDIA, AMD,
Intel or a chosen card, the registry stubbed), the Auto preset (`AutoPresetTests`: the 5.5 / 9 / 14 / 20 GB
edges, the 16 GB RAM and laptop caps, AMD, Intel and GTX without DLSS, RTX 20 / 30, an unknown card, and the first
start applied once and never over saved settings), the output pump's batches (`take_output`: 10 001 lines are one insert a turn), the
translations (every text of the window in every language), the language choice, the driver number, Copy my info, the
mod list, what is new upstream (the pull requests' titles) and the Python offer of `Launcher.bat`.
`python -I tests/test_launcher_file_check.py` covers the game file check on fake folders and a tiny fake manifest
(all there, one missing, another size, the skip switch, no manifest, the play log and Copy info naming every file).
`python -I tests/test_launcher_full_check.py` covers Tools > Check game files on the same kind of fake folder (all
match, one missing, one of the same size with other bytes, other files, Cancel, the result file and both Copy infos).

## Saves: what the bytes are, and what is not edited

- **Layout.** A container's folder is its name with every byte but letters, digits, `-` and `_` written `%XX` (cut at
  100 characters), `~`, and the 64-bit FNV-1a of the exact name in 16 hex digits. Inside, the highest `v<N>` whose
  `manifest` parses is the container; the manifest is u32-LE-length-prefixed strings: container name, display name,
  then the blob names, and blob `i` is the file `i`. The runtime writes a new version as `v<N>.new` and one rename
  commits it, and drops older versions the next time it opens the container. Duplicate therefore writes a folder
  with the new name's hash and a manifest naming it; any change to a blob is written the same way, as a new `v<N+1>`
  beside the old one, after a backup.
- **Blobs.** Every container measured has two: `Save Game Data` and `Save Game Header` (296 bytes). `Save Game Data`
  is an `ASAV` file ([saves.md](saves.md)). The profile and settings containers are plain ASAV (mode 1: the body is
  the record or hash-keyed JSON text, entropy 0.4 to 4.6 bits per byte). The story-save containers are mode 3 and their
  body has an entropy of 8.00: compressed or encrypted, and no format note in `docs/` names an algorithm for it.
- **Editing.** The launcher shows a packed save as "this save is packed (compressed or encrypted); editing is not
  supported" and does not try to decode, decompress or work around it. For the plain ones the ASAV header carries a
  checksum at 0x160 whose algorithm is open (docs/saves.md), and the header blob repeats the size, so the launcher
  does not edit values: that would write saves the title may reject, on the strength of a guess. What is offered is
  replacing a whole blob with a file you changed yourself (export, change, import), with the backup and the new
  version described above; a changed size no longer matches the header blob, which the page warns about.
- Nothing from a real save is in the repository: `tests/test_leonida_saves.py` builds its own fake trees.

## The HTML launcher (`launcher/`, in progress)

`launcher/index.html` is a second front end in the layout of a publisher's game launcher (a slim rail with the
game's tile, a picture over the whole window, the sections top right, the logo with a large PLAY button), and
`launcher/serve.py` the small server behind it. `python -I launcher/serve.py` serves it on 127.0.0.1 only and opens
it in a window of its own (Edge or Chrome in app mode, else the default browser). `--no-run` only looks: PLAY and the
tools print the command they would run. `Launcher.bat` still opens the Tkinter window above.

- Who may ask: a request must name this machine in Host and carry the token written into the page for that run (a
  header for `/api`, a cookie for pictures and the event stream). Mods, saves and captures are named by folder, name
  or index, never by path.
- The picture behind PLAY: the one chosen in Settings, else the newest `background.webp`, `.png` or `.jpg` in the
  launcher's settings folder (`%APPDATA%\Leonida`), else the newest capture, else art the page draws. Nothing is
  downloaded for it, and no third-party art is used. The picture is never part of the repository.
- `python -I tests/test_launcher_serve.py` covers the above without a browser or the internet.

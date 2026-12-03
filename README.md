<h1 align="center">
  <br>
  <a>
  <img src="assets/logo.svg" alt="Leonida Continued" width="200">
</a>

  <br>
  <b>Leonida Continued</b>
  <br>
</h1>

<h4 align="center">Grand Theft Auto VI (Xbox Series) running on Windows, from your own copy.
</h4>

<p align="center">
  <a href="docs/i18n/README.md">Other languages</a> |
  <a href="#where-it-stands">Status</a> |
  <a href="#playing-it">Playing it</a> |
  <a href="#known-problems">Known problems</a> |
  <a href="#the-rest-of-the-repository">The rest of the repository</a> |
  <a href="#want-to-help">Want to help?</a> |
  <a href="#credits">Credits</a> |
  <a href="#license">License</a> |
  <a href="https://discord.gg/GrandTheftPC">Discord</a> |
  <a href="https://t.me/mandyport">Telegram</a>
</p>

Leonida runs the Xbox Series version of Grand Theft Auto VI on a Windows PC. The console's CPU is x86-64 like a
PC's, so the game's own code is loaded and run natively; the console's system software is reimplemented, and its
graphics programs are translated for the PC's graphics card. You load a save and play in the open world.

The game is played on the **Direct3D 12 runtime in [`d3d12/`](d3d12/README.md)** (`leonida.exe`), which grew
from [VIctory](https://github.com/Marvisak/VIctory) and its forks. It builds itself on your PC and translates the
game's shaders itself: you need neither the large shader and asset build nor the second runtime described under
[*The rest of the repository*](#the-rest-of-the-repository).

> [!IMPORTANT]
> This repository **does not contain the game, keys or an executable**, and it does not explain how to get them. You
> need your own copy, with its files already readable on disk. Nothing here decrypts or works around any protection,
> and nothing goes online. Everything it creates (translated shaders, caches, extracted assets and your saves) comes
> from your game and stays on your PC. Never share those files.

Discord: https://discord.gg/GrandTheftPC · Telegram: https://t.me/mandyport

<a id="project-status"></a>

## Where it stands

**Playable in the open world, at about half the frame rate of the console.** Measured by the maintainer on
2026-11-28 (this project's own numbers, not quoted from another project):

| | |
|---|---|
| PC | Ryzen 5 7600X (6 cores), GeForce RTX 4060 Ti 16 GB (driver 616.64), 32 GB of RAM, Windows 11 |
| Settings | the defaults: Series X profile, 2560x1440 output, the game's own dynamic resolution (1080 to 1440 lines rendered) and its own upscaler |
| Rendered frame rate | **16 to 18 frames a second** standing at the test save's spot on 2026-11-29 (median frame 57 to 60 ms in two series, about 10,500 draws a frame): the game's own dynamic resolution sits at its 1080-line floor there. Held at 1440 lines (`-Resolution 1440`) the same series took 66 to 68 ms (about 15 frames a second). The graphics card is busy about 92% of the frame, and the thread that hands the game's work to it about 56 ms: both have to fall for 30 |
| With frame generation | on by default on RTX 40 and 50 cards: twice the frames are shown, held to 28 a second by NVIDIA Reflex and paced evenly. It looks smoother; the game still reacts at the rendered rate |
| On AMD | Radeon RX 6800 (driver 32.0.21030.2001), 6 cores, 32 GB, the same Series X settings without frame generation, 2026-11-30: **14 to 16 frames a second walking downtown** (median frame 61 to 69 ms) and about 13 driving; the opening mission about 19. There the thread that hands the work to the card is the wall (about 50 ms of each frame) and the card waits on it about 20 to 30 ms a frame |
| Goal | a steady 30 rendered frames a second at Series X settings. **Not reached yet**: the frame rate is what most of the work goes into |
| What works | loading a save into the open world; walking, driving, the phone, the HUD, the map, the weapon wheel and the pause menu; sound; Xbox and PlayStation pads and keyboard and mouse, each with its own button prompts; saving |
| Story | from testers' reports, 2026-11-30 to 2026-12-02: the opening and the first missions play. One run on an RTX 4070 played 1 h 36 min into the second chapter with `LEONIDA_D3D12_BACKGROUND=0` ([report](https://github.com/ProjectLeonida/mandy/issues/2821#issuecomment-7358970014)); one on a Radeon RX 6600 (Series S profile, `main` with local changes) finished a mission and saved its progress 66 minutes in ([report](https://github.com/ProjectLeonida/mandy/issues/2570#issuecomment-7295536756)). How far the story plays past that is not measured yet |
| Session length | from the same reports: about an hour with no stop on that RX 6600, and 1 h 36 min on that RTX 4070. On NVIDIA cards under Windows, the card being removed (`0x887A0005`) was reported on RTX 30, 40 and 50 cards, 3 to 28 minutes in and twice after more than an hour ([#2821](https://github.com/ProjectLeonida/mandy/issues/2821), [#3068](https://github.com/ProjectLeonida/mandy/issues/3068)); those reports give the time to the stop, not how many sessions it stops. With `LEONIDA_D3D12_BACKGROUND=0`, which takes effect only in Windows Developer Mode (the log then shows `ok=true`), three testers, all with Developer Mode on, ran 30 to 96 minutes with no removal (RTX 4060 Laptop [report](https://github.com/ProjectLeonida/mandy/issues/2821#issuecomment-7352177565), RTX 4080 SUPER [report](https://github.com/ProjectLeonida/mandy/issues/2821#issuecomment-7356953828), RTX 4070 [report](https://github.com/ProjectLeonida/mandy/issues/2821#issuecomment-7358970014)); one of them saw noticeably more stutter with it. On one RTX 3090 the game's own hang watchdog ends the run 8 to 9.5 minutes in the world, after a stall on the card (three runs, [report](https://github.com/ProjectLeonida/mandy/issues/2570#issuecomment-7290796294)). How often a session crashes has not been counted across PCs |

On 2026-11-27 the same spot measured 12 to 13 frames a second, and `main` of that morning about 10. Since then the
heap's buffer spans are kept indexed as slots change (`LEONIDA_INDEX_HEAP_SPANS`, on by default since 2026-11-30):
1.6 ms off the frame's median on the RTX 4060 Ti standing, and about 5 ms walking on the RX 6800.

## Playing it

### What you need

- **Your own copy** of the Xbox Series package, version 1.0.2.1, with its files readable on disk (the folder that
  holds `game_scarlett_master.exe`).
- **Windows 10 or 11, x64**, with a CPU that has AVX2.
- **A Direct3D 12 graphics card with shader model 6.6 and mesh shaders**, NVIDIA or AMD. DLSS and frame generation
  need an NVIDIA RTX card (frame generation an RTX 40 or 50).
- **[Rust](https://rustup.rs/)** (rustup installs the pinned toolchain, 1.98.1, by itself) and **Visual Studio 2022
  Build Tools** with *Desktop development with C++*: the runtime is built on your PC the first time.
- **[Python 3.12+](https://www.python.org/downloads/)** for the launcher window (optional).

### Starting it

1. Download this repository: `git clone https://github.com/ProjectLeonida/mandy` (or the ZIP).
2. **NVIDIA cards:** double-click `d3d12\Get-NVIDIA-DLSS.cmd` once. It fetches the few NVIDIA files DLSS and frame
   generation need (about 70 MB, from NVIDIA's own GitHub) into `d3d12\nvidia-sdk\`. Without them the game runs
   all the same, without DLSS and frame generation.
3. **Windows 10 only:** double-click `d3d12\Get-D3D12.cmd` once. Windows 10's own Direct3D 12 stops at shader model
   6.5; this fetches Microsoft's newer runtime (the D3D12 Agility SDK) for the game to use.
4. Double-click **`Launcher.bat`** and press PLAY (settings, mods, saves and tools are on its other pages:
   [docs/launcher.md](docs/launcher.md)). Or from PowerShell:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\play-d3d12.ps1 -Game "D:\path\to\your\package"
   ```

   **On an NVIDIA card**, `d3d12\scripts\play-nvidia.ps1 -Exe "D:\path\to\your\package"` runs the same game with
   the settings [d3d12/docs/findings.md](d3d12/docs/findings.md) measures with, DLSS and frame generation laid
   out for it.

   **If this PC has more than one graphics card** - an integrated chip beside the NVIDIA one, as most desktop
   Ryzens have - **name the NVIDIA one**: `-Adapter 4090` (part of its name) or `-Adapter '#1'` (its place in
   DXGI's list). **Windows' *default* card can be the integrated one**, and DLSS cannot start on it: the picture
   then comes out stretched and every frame is drawn by the chip, without anything saying why.

The first start builds the runtime (a few minutes) and translates every shader of the game into a cache before the
game starts (longer the first time, seconds after). The caches and your saves are kept under
`%LOCALAPPDATA%\Leonida\d3d12` (`-Data` picks another folder).

Useful switches of `scripts\play-d3d12.ps1` (the launcher's Settings page has the same):

| Switch | Does |
|---|---|
| `-Resolution 1440` | hold the rendered height at 1440 lines (or 1080) instead of letting the game pick between 1080 and 1440: sharper, slower |
| `-Lowest 720` | the lowest height the game's own dynamic resolution may pick (1080 by default) |
| `-NoFrameGen` | no frame generation: only the frames the game renders |
| `-MotionBlur` | the game's own motion blur (off by default: at this frame rate it smears in blocks on camera turns) |
| `-FrameGen 2`…`6` with `-Dlss quality\|balanced\|performance\|ultra` | DLSS makes the output and frame generation shows 2 to 6 times the frames |
| `-SeriesS` | the lighter Series S profile (720p rendered, DLSS to 1080p) |
| `-RayTracing` | the game's real ray tracing: slower, shaders build for minutes the first time, not with frame generation |
| `-HardwareRT` | a trial, in place of `-RayTracing`: the game's rays on the card's ray-tracing hardware (DXR 1.1). Not with frame generation ([details](d3d12/docs/fork-ray-tracing.md)) |
| `-NoPrecompile` | skip shader translation and pipeline warming before starting |
| `-PrecompileAll` | the default. Translate all shaders and warm every pipeline recorded in earlier runs. The first full warm-up can take an hour or more. On NVIDIA, set Shader Cache Size to Unlimited. |
| `-PrecompileUsed` | translate all shaders and warm only pipelines used to draw in earlier runs |
| `-Capture` | F9 in the game saves that frame |
| `-Log` | the runtime's log goes to `%LOCALAPPDATA%\Leonida\logs` |
| `-DryRun` | print the settings a start would use, and stop |

In the game: **F1** settings (frame generation, frame-rate cap, DLSS and more; lines marked LIVE change at once),
**F3** the numbers panel, **F4** the trainer menu. The game's own 30 frames a second cap is lifted to 60 by the
loader (after [VI-Patch](docs/vi_patch.md)). Keyboard and mouse are laid out as in Grand Theft Auto V on PC: click in
the window to give it the mouse, Esc pauses and frees it; the full key table is in
[d3d12/README.md](d3d12/README.md#keyboard-and-mouse). Lua mods go in `mods\` ([docs/lua-modding.md](docs/lua-modding.md)).

On Linux the same runtime runs under Wine/Proton with VKD3D-Proton: `scripts/play-linux.sh` ([docs/linux.md](docs/linux.md)).
It has not been measured by the maintainer.

## Known problems

- **The frame rate**: 16 to 18 rendered frames a second at the default settings on an RTX 4060 Ti, 14 to 16 on a
  Radeon RX 6800 (above).
- **Button prompts do not switch while playing**: the game picks keyboard, PlayStation or Xbox prompts from what is
  connected when it starts (a pad wins over the keyboard) and keeps them; `LEONIDA_PROMPTS=keyboard|playstation|xbox`
  picks one ([docs/gameinput.md](docs/gameinput.md)). Switching them live is being worked on.
- **The picture**, reported and being worked on: one-frame flashes, and plants that flicker in and out (since
  2026-11-28 the runtime follows the game's sample mask, with which it fades between an object's levels of detail;
  before, both levels drew every pixel over each other. Whether that was the flicker is not confirmed yet). Fixed on
  2026-11-28: eyes that glowed white and wooden floors with an oily white sheen (reflections are held to half the
  room's light, `LEONIDA_REFLECT_MOST`); white specks all over rooms (the light of particles and dust is held to the
  light around, `LEONIDA_AMBIENT_ALPHA`); and the ghosting and blocky smears on camera turns, which were the game's
  own motion blur: it blurs by one frame's movement, so at this frame rate its smears were twice as long as at 30
  and broke into blocks. It is off by default; `-MotionBlur` brings it back.
- **Ray-traced light is stood in for** (with ray tracing off, every ray of the game misses): its stand-in estimates
  the light that bounces from what is on screen. Rooms lit mostly by bounced light (Jason's house, most interiors)
  were nearly black from 2026-11-27 because that stand-in had stopped running; it runs again since 2026-11-28
  ([details](d3d12/docs/fork-ray-tracing.md)).
- **Water is darker** than on the console: the transmission-volumetrics programs are left out.
- **Ray tracing and frame generation together do not work** (a white picture at about 0.1 frames a second); the
  launcher leaves frame generation off with ray tracing.
- **A short stutter the first time a place is seen**, while its pipelines are made. The precompile at start makes
  only the pipelines earlier sessions drew with, so a first session, and the first drive into a new part of the
  map, stutter the most.
- **NVIDIA Smooth Motion** (`-SmoothMotion`) is not the default: the one start made with it ended 2.4 s in.

## The rest of the repository

Besides the playable runtime, the repository holds the original Leonida work: a build that carves and translates the
game's shaders and exports its assets, and a second, recompiled runtime. **None of it is needed to play.**

### Shader translation and asset export (`make_game.py`, `Build.bat`)

`Build.bat` (Linux and macOS: `./Build.sh`) finds your copy, checks it against the version manifest in `game/`, and
builds into `Documents\Leonida`; `python -I make_game.py --help` lists every option. A full build needs about 400 GB
of work space (the asset export alone about 370 GB, or about 340 GB with `--no-audio`), Python 3.12+, the .NET 8 SDK, the Vulkan SDK, LLVM 21+ with the
AMDGPU target for `llvm-mc` (`scripts\build_llvm_mc.ps1` builds one on Windows) and, for the runtime stage, Visual
Studio 2022 with the Windows SDK 10.0.26100 or newer; `--stages check,shaders,runtime` needs about 30 GB. Clone with
`git clone --recursive https://github.com/ProjectLeonida/mandy` for the `third_party/rpf9-explorer` submodule. [docs/design.md](docs/design.md) has the formats and the
translator's contract, [docs/linux.md](docs/linux.md) the Linux steps.

| Piece | Where it stands |
|---|---|
| Shaders: carve, unpack the native RDNA2 code, disassemble | all 26,503 |
| Shaders: RDNA2 → SPIR-V | **26,503 / 26,503 translated** (2,236 vertex, 12,101 pixel, 2,689 compute, 9,282 mesh, 195 geometry) and 26,503 / 26,503 passing `spirv-val`. 23,841 are wave64: exact on 64-wide subgroups (AMD); on 32-wide subgroups (NVIDIA, Intel) compute and mesh shaders are exact with wave64 emulation, cross-half wave operations in vertex, pixel and geometry shaders still approximate. The hand-written GPU tests ran on more than 30 GPU and driver combinations ([GPU test reports](gpu-test-results/)) |
| Models | exported as OBJ with names, UVs and material references: 382,781 recovered in a ten-archive scan, 343,327 of them from `levels.rpf` ([notes](docs/models.md)) |
| Textures | texture dictionaries and world texture pools exported as DDS; BCPack decoded for BC1-BC7 where the history it needs is known ([notes](docs/textures.md)) |
| Audio | AWC banks exported whole: Opus losslessly as Ogg Opus, PCM as WAV, XMA2 through ffmpeg; 1,589 music and radio records measured ([notes](docs/audio.md), [config](docs/audio_config.md)) |
| Map viewer | `viewer/` shows the exported world in a browser, served locally |

### The recompiled runtime (`runtime/`, `gta6rt`)

A PE loader that maps the game's executable, resolves its imports to shims (GDK, XMem, `d3d12_xs`) and runs its
graphics through a Direct3D 12 → Vulkan layer on the translated SPIR-V. It boots the game on native Windows and on
Linux through Proton: the launch movie, the first-run pages and the landing prompt work with a pad or the keyboard,
and the story load runs to its end into the world phase. It has not shown a world frame yet, so it is not the way to
play; the `d3d12/` runtime is. [First-run UI on Windows](docs/first_run_ui.md) has its build and launch steps,
[the Linux/Proton report](docs/linux_proton.md) where it stops, [docs/d3d12_vulkan.md](docs/d3d12_vulkan.md) the
Vulkan layer's plan, and [docs/bvh.md](docs/bvh.md) its ray-tracing structures.

`python -I tools/progress_dashboard.py --out <folder outside the repo>` builds an offline page of what passes in your
own checkout ([notes](docs/progress_dashboard.md)).

## How it fits together

| Piece | What it does | Where |
|---|---|---|
| Direct3D 12 runtime | loads the game's executable, reimplements the console's system software, translates its shaders for Direct3D 12 and runs it: the way to play | `d3d12/` (`leonida.exe`), `scripts/play-d3d12.ps1` |
| Launcher | a window with PLAY, settings, mods, saves and tools | `Launcher.bat`, `tools/leonida_launcher.py` |
| Version check | every package file's name, size and SHA-256 for the supported version | `game/`, `make_game.py` |
| Shader pipeline | carves the shader containers from `shaders.rpf`, unpacks the native RDNA2 code, disassembles it with LLVM and translates it to SPIR-V | `tools/shader_carve.py`, `fssm_unpack.py`, `shader_disasm.py`, `rdna2spirv.py` |
| Asset export | finds validated resources inside RPF9 archives and the `.ttpf` texture pools | `tools/rpf9dump` (on rpf9-explorer) |
| Recompiled runtime | PE loader, import shims, D3D12 → Vulkan layer | `runtime/` |

## Want to help?

The biggest open pieces:

- **The frame rate** of the `d3d12/` runtime: 16 to 18 rendered frames a second at Series X settings (dynamic
  resolution at its 1080-line floor) on an RTX 4060 Ti, where the goal is a steady 30. The graphics card (mostly the
  translated mesh and compute shaders) and the one thread that hands the game's work to it both take about 56 ms.
- **The picture faults** listed under [Known problems](#known-problems).
- **A first world frame on the recompiled runtime** ([where it stops](docs/linux_proton.md#where-it-stops)), and the
  wave64 cross-half code of vertex, pixel and geometry shaders on 32-wide subgroups.

Read [CONTRIBUTING.md](CONTRIBUTING.md) first: work is claimed before a pull request is opened. Never attach game
files, extracted assets, generated shaders or logs that quote them to issues or pull requests.

## Credits

- Leonida (`ItsNotRexed/Leonida`, now private) by NotRexed and contributors: the original project, which this
  repository continues.
- The Direct3D 12 runtime is a tree of other people's work: [VIctory](https://github.com/Marvisak/VIctory) by
  Marvisak and its contributors (the loader, the runtime services, the Direct3D 12 back end and the shader
  recompiler), [trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA),
  [avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX),
  [fxceless/victory-fork](https://github.com/fxceless/victory-fork), [DexNom/VIctory](https://github.com/DexNom/VIctory),
  [Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD), the cool_fox renderer, and more;
  [d3d12/README.md](d3d12/README.md#credits) lists them, and every commit taken from elsewhere names the commit and
  its author.
- Aki-Developer: `aki-gta6/aki-runtime` (GPL-3.0), a sister port shared with the project; what was taken from it is
  listed in [d3d12/README.md](d3d12/README.md) and each commit names the `aki-runtime` commit it is from.
- [rpf9-explorer](https://github.com/breadbbbb/rpf9-explorer) by breadbbbb: the RPF9 model, texture-pool and AWC
  decoders used by `tools/rpf9dump` (git submodule).
- [Mesa](https://gitlab.freedesktop.org/mesa/mesa) (MIT): the GFX10 resource-descriptor layout
  (`tools/gfx10_formats.json`) and the ACO/RADV rules used as reference for 16-bit results and shader system registers.
- [libHttpClient](https://github.com/microsoft/libHttpClient) (MIT) by Microsoft: the XTaskQueue/XAsync implementation
  in `third_party/xtaskqueue`, used by the offline `xgameruntime` shim.
- [LLVM](https://llvm.org/): the AMDGPU disassembler. [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools):
  assembly and validation.
- NVIDIA's DLSS and Streamline files are fetched from NVIDIA's own repositories by `d3d12\Get-NVIDIA-DLSS.cmd`, under
  NVIDIA's licences; this repository does not carry them.
- Logo: ["Grand Theft Auto VI" icon by SlyDevil](https://www.steamgriddb.com/icon/122618) on SteamGridDB.

Grand Theft Auto and all related names are trademarks of their owners. This project is not affiliated with or
endorsed by them.

## License

GPLv3 (or any later version). See [LICENSE](LICENSE). Third-party code keeps its own license.

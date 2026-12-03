# Running the game, per platform and GPU

How the retail game has been run on each platform and GPU so far: the build, the shader pack, the pipeline
pre-compile, the driver and OS settings, the environment and what to expect. Every value is marked:

- **measured by us**: by the maintainers who wrote this page, on the machine named in that section;
- **reported by others**: from a public issue or comment, linked; not checked by us;
- **TBD**: nobody has reported it yet. A report fills it in ([Reporting](#reporting)).

Paths are placeholders: `<checkout>` is the repository, `<build>` the folder with `gta6rt.exe` and
`gta6rt_tls_host.dll`, `<work>` the work folder `make_game.py` writes, `<cache>` a folder for pipeline caches,
`<package>` the game's package folder and `<exe>` its executable. Under Wine, a Linux path is passed as `Z:<path>`.

## Settings every platform needs

- **The title's hang watchdog.** The title exits on purpose (a write to address 0) when its main loop has not reported
  for 30 s, which a world load under the runtime exceeds. `LEONIDA_TITLE_WATCHDOG=0` keeps it from firing only together
  with `LEONIDA_TITLE_WATCHDOG_KICK=<trap RVA>,<kick RVA>` (hex), two addresses in the executable that each person
  measures in their own copy (`runtime/src/main.cpp` describes the trap instruction the first must point at). The
  values are never committed. With `=0` alone the loader logs that the watchdog stays armed. (Measured by us; the
  watchdog was identified in [#2019](https://github.com/ubiquitarianism/leonida/issues/2019#issuecomment-7172996360).)
- **The GPU timeout.** World frames take seconds each. The OS's GPU timeout must be longer, or the driver resets the
  GPU: amdgpu's `lockup_timeout` on Linux, `TdrDelay` on Windows (sections below).
- **Large ray-tracing programs.** 724 library compute programs have 2 MiB of SPIR-V or more (676 of them ray-tracing
  resolve). With wave64 emulation they took 89-167 s each in the driver ([reported by others](https://github.com/ubiquitarianism/leonida/issues/1608#issuecomment-7184700506);
  the count of 724 also measured by us). With a native wave64 pack compile time is no reason to leave them out: on an
  RX 7900 XTX (RADV, Mesa 26.3.1, Wine) all 721 such programs of that pack built, 360 of them in 170 s on 32 threads,
  2.5-32 s each, the largest (13 MiB) in 28.5 s alone, at a peak of 14 GiB of RAM (measured by us). The pipeline
  pre-compile builds them with the rest. Dispatched at play (measured by us, one run per condition: RX 7900 XTX 24 GB,
  `LEONIDA_RT_AS=off`, no skip list, all 721 in the journal), they all came from the journal (2,700 compute
  pipelines from it against 1,900 with the skip list set; none built in the game) and the load reached the world.
  One run (a local build of `main` with four then-open pull requests) stopped submitting after 404 s with the GPU idle
  and no GPU fault; the other (`main` `bd6ba97ab`) lost the device about 214 s in, after a read page fault, with
  every queue idle in the dispatch markers. The same idle-queue device loss also happens with the skip list set, so
  it is not shown to come from these programs, and running them got no further than the skip list's best runs
  (about 11 minutes, ending on a title breakpoint). Whether their output is correct is not measured. Our longest
  runs used `LEONIDA_SKIP_COMPUTE=<name>,<name>,...` with those programs' names (picked by module size from
  `<work>/shaders/spirv/library/index.json`), which drops their dispatches at play, and `LEONIDA_RT_AS=off`, which
  drops acceleration-structure builds. The picture then lacks what they draw.
- **The DirectStorage predictor profile.** The runtime decodes the title's BCPack textures with a profile fitted from
  the local package, `<work>/shaders/bcpack/history.bcph` ([directstorage.md](directstorage.md)). The runtime stage
  of `make_game.py` regenerates it when the fitter changes; a runtime built without that stage (`cmake` or
  `scripts/build_runtime.ps1` directly) keeps the old one. Since `2a491668a` the fitter fills the BC7 history fields
  of packed mip tails, whose missing values made the story load's tail requests fail with `missing-endpoint`
  (`E_DSTORAGE_DECOMPRESSION_ERROR`; [#2019](https://github.com/ubiquitarianism/leonida/issues/2019),
  [#2396](https://github.com/ubiquitarianism/leonida/issues/2396)). With an older profile, run
  `python -I tools/build_dstorage_history.py <package> --out <work>/shaders/bcpack/history.bcph --trainer <build>/bcpack_history_train.exe`
  once (about 11 minutes here). The runtime's load line then reports 4,406 of 6,144 BC7 endpoint fields (4,228
  before). On an RTX 4070 SUPER (Windows 11, NVIDIA 621.01), with the old profile, 7-8 such errors a run and the
  story load did not finish in 1,800 s (2 runs); with the new one, none, and the run reached the opening sequence
  (1 run) ([reported by others](https://github.com/ubiquitarianism/leonida/issues/1608#issuecomment-7226672676)).

## Recommended variables (all platforms)

Beyond the required platform settings above, these runtime variables (all documented in
[runtime/README.md](../runtime/README.md)) are recommended for smoother start-up, faster pipeline compilation and
better fault diagnostics on current `main`:

| Setting | Default | Why |
|---|---|---|
| `LEONIDA_SUBMIT_ASYNC=4` | `0` | Moves command-list replay, before-submission refreshes and `vkQueueSubmit` off the title's submitting thread onto per-queue worker threads (up to 4 batches queued). |
| `LEONIDA_ASYNC_PIPELINES=1` | `0` | Builds pipelines on the compile pool instead of blocking draws (pair with `LEONIDA_ASYNC_MIN_BYTES=2097152` and optionally `LEONIDA_ASYNC_MIN_BYTES_GRAPHICS=0` to keep small compute lighting/post passes synchronous while large ray-tracing or graphics pipelines build asynchronously; use `=0` when every pipeline is already pre-compiled and you want zero skipped draws). |
| `LEONIDA_COMPILE_THREADS=16`, `LEONIDA_COMPILE_HEAVY_MAX=14` | half logical cores (2-8) / `threads-1` | Scales parallel pipeline compilation on high-core-count CPUs (adjust to available cores and RAM; pair with `LEONIDA_SERIAL_BIG_COMPILES=0`). |
| `LEONIDA_COMPUTE_WARMUP_MAX_BYTES=8388608`, `LEONIDA_COMPUTE_WARMUP_LIVE_MAX_BYTES=131072` | `8388608` / unset | Bounds speculative warm-up module size and holds back large warm-ups while the title is actively submitting so warm-ups do not starve live frames. |
| `LEONIDA_HEAVY_PIPELINE_CACHE_MS=0` | `0` | Keeps pipeline-cache lookups active for heavy modules instead of bypassing the cache after a threshold. |
| `LEONIDA_STARTUP_CACHE_CHECKPOINTS=1` | unset | Periodically saves pipeline-cache session checkpoints during boot so progress is preserved if a run stops early. |
| `LEONIDA_ARENA_MB=4095`, `LEONIDA_TITLE_WINDOWS_MB=4096`, `LEONIDA_GEOMETRY_MB=6144` | smaller defaults | Room for the title's buffers in the world on 16-24 GB GPUs (reduce on 8 GB cards; with sparse binding the arena size is address range and memory is bound on demand). |
| `LEONIDA_KEYBOARD_PAD=always`, `LEONIDA_RUMBLE=0` | unset / on | Exposes the keyboard as player 1 when no gamepad is attached and disables rumble/haptics overhead. |
| `LEONIDA_DEVICE_FAULT=1`, `LEONIDA_DEVICE_MARKERS=1` | unset | Enables device-loss/stall reports and (on AMD / `VK_AMD_buffer_marker`) per-draw/dispatch GPU markers to pinpoint hangs. |
| `LEONIDA_TITLE_HUD=1` or `LEONIDA_DEV_OVERLAY=1` | unset | Live frame rate, frame time, submission phases, pipeline-compile counts and VRAM/RAM usage on screen. |
| `LEONIDA_GPU_LATENCY=1`, `LEONIDA_MEM_PROBE=30` | unset | Periodic per-queue GPU latency (every 10 s) and VRAM breakdown by consumer (every 30 s) in the runtime log. |
| `LEONIDA_TIMELINE=<path.json>`, `LEONIDA_TIMELINE_STALL_MS=<ms>`, `LEONIDA_TIMELINE_AT=<s>` | unset / unset / `60` | Native Rust D3D12 (`d3d12/`, diagnostics build): arms on the first title present after `LEONIDA_TIMELINE_AT` seconds (`0` for immediate arming), keeps a bounded 65,536-event rolling history, and on the first consecutive title-present interval `>= LEONIDA_TIMELINE_STALL_MS` writes one fresh local Chrome trace `.json` and sibling `.txt` summary off the present path without overwriting existing files (requires a `.json` extension; omits GPU execution timestamps, stack sampling and thread-cycle snapshots; leave `LEONIDA_TIMELINE_STALL_MS` unset for timed mode). |

Example for capturing a recovering hitch in the Windows D3D12 diagnostics build (keep output files local, outside the repository):

```powershell
$traceDir = Join-Path $env:LOCALAPPDATA 'Leonida\traces'
New-Item -ItemType Directory -Force -Path $traceDir | Out-Null
.\scripts\play-d3d12.ps1 -Game '<package>' -Log -More @{
    LEONIDA_TIMELINE          = Join-Path $traceDir 'stall-01.json'
    LEONIDA_TIMELINE_STALL_MS = '250'
    LEONIDA_TIMELINE_AT       = '90'
}
```

## Linux, Wine, AMD RX 7900 XTX (RADV)

Measured by us on 2026-11-26: RX 7900 XTX, Ryzen 9 7950X3D, Linux 7.3, Mesa 26.3.1 (RADV), Wine. Details and the
reasons behind each step: [linux_proton.md](linux_proton.md#amd-on-linux-what-got-the-world-drawn).

- **Build:** the clang-cl + xwin cross-build ([testing.md](testing.md#the-windows-runtime-on-linux-under-wine-or-proton)),
  with SDL3 for the keyboard pad.
- **Shaders:** `python -I make_game.py --stages shaders --wave64-emulate off --work <work> --out <out>`. The GPU runs
  wave64 natively; emulation is not needed. (`auto` picks the same here since llvmpipe no longer decides.)
- **Pipeline pre-compile:** `wine <build>/gta6rt.exe --precompile-pipelines --threads 16` with the run's
  `LEONIDA_SHADERS`, `LEONIDA_PIPELINE_CACHE_DIR` and `LEONIDA_DEVICE_FAULT`, before the first run. It built 3,693
  compute pipelines. Not `make_game.py --stages pipelines`: its cache never matches the runtime's driver keys.
  The pre-compile builds the programs `LEONIDA_SKIP_COMPUTE` names too (`--skip-listed` leaves them out) and ends
  with one line that counts what it built, what was journaled already and what it left out.
- **Driver and OS:** `amdgpu.lockup_timeout=30000,60000,10000,10000` on the kernel command line (the default is
  2000 ms; reboot needed).
- **Environment:**

  | Setting | Why |
  |---|---|
  | `LEONIDA_D3D12=vulkan` | the Vulkan backend |
  | `MESA_VK_DEVICE_SELECT=1002:744c!` | pins the discrete RX 7900 XTX on systems that also have an integrated GPU |
  | `LEONIDA_SHADERS=Z:<work>/shaders/spirv` | the native pack |
  | `LEONIDA_PIPELINE_CACHE_DIR=Z:<cache>/pso` | the journal the pre-compile filled |
  | `MESA_SHADER_CACHE_DIR=<cache>/mesa`, `MESA_SHADER_CACHE_MAX_SIZE=16G` | RADV's own cache, large enough for the pack |
  | `LEONIDA_STARTUP_CACHE_CHECKPOINTS=1` | session cache snapshots during the boot |
  | `LEONIDA_SUBMIT_ASYNC=4` | offloads submission prep and `vkQueueSubmit` onto per-queue workers |
  | `LEONIDA_ASYNC_PIPELINES=1` (or `=0`) | `=1` keeps first-run/streaming pipeline compiles off the draw thread (pair with `LEONIDA_COMPILE_THREADS=16`, `LEONIDA_COMPILE_HEAVY_MAX=14`); `=0` waits for every pipeline instead of skipping draws |
  | `LEONIDA_SERIAL_BIG_COMPILES=0`, `LEONIDA_HEAVY_PIPELINE_CACHE_MS=0`, `LEONIDA_COMPUTE_WARMUP_MAX_BYTES=8388608`, `LEONIDA_COMPUTE_WARMUP_LIVE_MAX_BYTES=131072` | parallel big compiles with cache lookups kept active and live-frame warm-up throttling |
  | `LEONIDA_RT_AS=off`, `LEONIDA_SKIP_COMPUTE=<list>` | the large ray-tracing programs, left out at play as in our longest runs ([above](#settings-every-platform-needs)) |
  | `LEONIDA_TITLE_WATCHDOG=0`, `LEONIDA_TITLE_WATCHDOG_KICK=<trap RVA>,<kick RVA>` | the title's hang watchdog ([above](#settings-every-platform-needs)) |
  | `LEONIDA_DEVICE_TYPE=6`, `LEONIDA_MAP_READBACK=1`, `LEONIDA_FRAME_PACING=1`, `LEONIDA_PRESENT_NO_TEAR=1` | taken over from the NVIDIA report below; their effect on AMD was not measured one by one |
  | `LEONIDA_ARENA_MB=4095`, `LEONIDA_TITLE_WINDOWS_MB=4096`, `LEONIDA_GEOMETRY_MB=6144` | room for the title's buffers in the world (with sparse binding the arena's size is address range; memory is bound as it is used) |
  | `LEONIDA_SHADOW_ALIAS_MS=5000`, `LEONIDA_CONSOLE_FIX_US=0` | carried from earlier boot runs; their effect here was not measured one by one |
  | `LEONIDA_DEVICE_FAULT=1`, `LEONIDA_DEVICE_MARKERS=1` | device-loss/stall report plus `VK_AMD_buffer_marker` draw/dispatch attribution if the GPU hangs |
  | `LEONIDA_GPU_LATENCY=1`, `LEONIDA_MEM_PROBE=30`, `LEONIDA_TITLE_HUD=1`, `LEONIDA_DEV_OVERLAY=1` | optional live telemetry and overlays |
  | `LEONIDA_KEYBOARD_PAD=always`, `LEONIDA_RUMBLE=0` | keyboard as player 1 without rumble overhead |

- **Command:** from `<package>`, `wine <build>/gta6rt.exe --run Z:<exe> --game-dir Z:<package>`.
- **What to expect:** menus at 30 frames/s with no in-game compiling; the world after the story load, over eight
  minutes without a GPU hang, at about one frame per six seconds.
- **Known problems:** frames alternate between white-out, a correct picture and black; some geometry is drawn in the
  wrong place; VRAM reached 18.3 of 22.3 GB; the run ended on a breakpoint (`int3`) in the title after 12 minutes.

## Linux, Wine, AMD RDNA2 iGPU (Ryzen 7000, RADV)

Measured by us on 2026-11-25/26, the same machine's integrated GPU (gfx1036), headless, before the watchdog's KICK
was known. The settings that drew the world on the RX 7900 XTX have not been tried here: TBD.

- **Build, shaders, pipeline pre-compile:** as for the RX 7900 XTX; the iGPU also runs wave64 natively.
- **Driver and OS:** the same `lockup_timeout` applies (TBD whether the values above are enough here).
- **Environment:** select the iGPU with `MESA_VK_DEVICE_SELECT=1002:164e` and
  `MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1`. A cold compute warm-up made the title crawl at 0.12 frames/s behind
  our own warm-ups; `LEONIDA_COMPUTE_WARMUP_LIVE_MAX_BYTES=131072` holds large warm-ups back while the title submits
  (191 frames/s in the menus with it, measured on the RX 7900 XTX).
- **What to expect:** the boot, the first-run pages and the story load's loading screen (about 1,100 s into a run with
  a partly warm cache). Every run then ended in the title's watchdog exit, about two minutes into the world load,
  because only `LEONIDA_TITLE_WATCHDOG=0` was set. World frames: TBD.
- **Known problems:** TBD beyond the above.

## Linux, Proton, NVIDIA

Reported by others: [#1608, comment 7184700506](https://github.com/ubiquitarianism/leonida/issues/1608#issuecomment-7184700506)
(RTX 3090 24 GB, NVIDIA 590.48.01, GE-Proton11-14, Debian 13). Not run by us.

- **Build:** clang-cl + xwin cross-build; `main` plus several pull requests and two local changes (listed in the report).
- **Shaders:** the main corpus, the library and FSPX with llvm-mc 23.1.6. Wave64 emulation: TBD from the report (it is
  needed on NVIDIA's 32-wide subgroups; `auto` turns it on there).
- **Pipeline pre-compile:** caches warm from two earlier runs; no separate pre-compile is reported.
- **Driver and OS:** TBD.
- **Environment:** `LEONIDA_ASYNC_PIPELINES=0`, `LEONIDA_RT_AS=off`, `LEONIDA_SKIP_COMPUTE=<the 724 programs>`,
  `LEONIDA_DEVICE_TYPE=6`, `LEONIDA_TITLE_WATCHDOG=0`, `LEONIDA_MAP_READBACK=1`, `LEONIDA_HOST_IMAGE_COPY=0`,
  `LEONIDA_ARENA_MB=4095`, `LEONIDA_TITLE_WINDOWS_MB=4096`, `LEONIDA_SERIAL_BIG_COMPILES=0`, `LEONIDA_FRAME_PACING=1`,
  `LEONIDA_PRESENT_NO_TEAR=1`. The report gives the reason for the skip list only: without it the world start waits
  hours on the ray-tracing programs; with asynchronous pipelines instead the screen stayed black. Those compile times
  are the report's pack; a native wave64 pack builds them in seconds each ([above](#settings-every-platform-needs)).
  Where they still take minutes, `gta6rt --precompile-pipelines --big-threads N` bounds how many build at once (each
  held about 3.5 GB of host memory on an RTX 4070 Ti) and `--skip-listed` leaves the listed ones out.
  Between the two: `LEONIDA_ASYNC_PIPELINES=1` with `LEONIDA_ASYNC_MIN_BYTES=2097152` builds only the pipelines of
  2 MiB of SPIR-V or more asynchronously (the ray-tracing programs above), and the smaller lighting and post programs
  where they are needed, as with `=0` ([d3d12_vulkan.md](d3d12_vulkan.md), "Only the large ones asynchronous"). Whether
  that draws the world without the skip list: TBD. `LEONIDA_ASYNC_MIN_BYTES_GRAPHICS=0` with it leaves every graphics
  pipeline asynchronous, so the draw thread does not stop presenting to build graphics variants in place.
- **Command:** TBD.
- **What to expect:** the opening night street from about 650 s, at 0.1-0.2 frames/s, no device loss through 934 s.
  The black stretch before it is graphics pipelines of 1-2.6 MB SPIR-V compiling one at a time, 5-10 s each.
- **Known problems:** nothing ray-traced is in the picture.

## Linux, Wine, NVIDIA (GeForce RTX 3060 12 GB)

Reported by others: [#2464, comment 7299367912](https://github.com/ProjectLeonida/mandy/issues/2464#issuecomment-7299367912)
and [comment 7300173397](https://github.com/ProjectLeonida/mandy/issues/2464#issuecomment-7300173397) (desktop, 31 GB
of RAM, no swap, 12 threads; NVIDIA 620.70.10; Debian 13, kernel 6.12.118; Wine 11.22 staging). Not run by us.

- **Build:** clang-cl + xwin cross-build of `main` `d8ca18240`, RelWithDebInfo.
- **Shaders:** `make_game.py --stages check,shaders,runtime --wave64-emulate on`: 26,503 main, 2,684 library,
  2,713 FSPX, 52 BVH and 12 executable sets, `spirv-val` clean.
- **Pipeline pre-compile:** none. The runs reused a 1.7 GB journal that three earlier runs had filled; the opening
  sequence's night scene alone built 763 graphics and 619 compute pipelines (2,296 modules, 732 MiB of SPIR-V,
  45 minutes in `vkCreate*Pipeline` across the run), and the builds ended within two minutes of the last present.
- **Driver and OS:** no GPU timeout change. The runs sat in a systemd cgroup with `MemoryMax=24G` and no swap. With
  the defaults one run was killed at 22.3 GB, 21 minutes in, before a world frame; another had drawn the city night
  street when it was killed at 22.2 GB. The 1024/2048 arenas hold the earlier world runs at 19-20 GB, but the later
  shots still reached 23.6 GB.
- **Environment:** `LEONIDA_DEVICE_TYPE=6`, `LEONIDA_MAP_READBACK=1`, `LEONIDA_COMPUTE_WARMUP=0`,
  `LEONIDA_SERIAL_BIG_COMPILES=0`, `LEONIDA_FRAME_PACING=1`, `LEONIDA_PRESENT_NO_TEAR=1`, `LEONIDA_SUBMIT_ASYNC=4`,
  `LEONIDA_KEYBOARD_PAD=always`, `LEONIDA_ARENA_MB=1024`, `LEONIDA_GEOMETRY_MB=2048`,
  `LEONIDA_TITLE_WINDOWS_MB=4096`, `LEONIDA_SKIP_COMPUTE=<part of a name>,...` with the names of this pack's 723
  library compute programs of 2 MiB or more (the page's 724 is the maintainers' count; 676 of theirs are
  ray-tracing resolve), and the title's watchdog off with its KICK values set. `LEONIDA_STRAY_RO_HEAL=1` is needed
  on this build and driver: without it a run ended at 47 s (exit 5) writing to a title page the runtime had marked
  read-only. That last detail is from an earlier run on the same machine, not in the two linked comments.
- **Command:** `scripts/run_game_wine.sh --build <build folder or checkout> --exe <game executable>
  --game-dir <package folder> --shaders <translated library> --out <new run folder> --seconds 3600 --visible`, with
  the arguments described in [linux_proton.md](linux_proton.md#running-the-game-under-wine-with-one-command). These
  runs used a local change to the script: `LEONIDA_NO_TRACE_D3D12=1` makes it pass no `--trace-d3d12`, while `main`
  always passes it; the trace costs a mutex, an fprintf and an fflush per D3D12 call, so a run with `main`'s script
  writes it too.
- **What to expect:** the first-run UI at 30 frames/s, the account picker, then the story load; with a warm journal
  the first world frame is 20-34 minutes in. The opening sequence draws at 1-3 frames per 10-16 s, 0.06-0.30
  frames/s, with cgroup memory at 19-20 GB and up to 23.6 GB later in the sequence. 12 GB of VRAM does not hold the
  scene; the earlier runs spilled VRAM to host memory once the 12 GB card was full.
- **Known problems:** the night scene ends a run in one of two ways. With the list values on, one console value
  wait stayed unmet for 101 minutes with no presents and no queue calls, and no gate was released unmet, including
  in the stalled case; with `LEONIDA_LIST_VALUES=0` the scene draws further and then the device is lost (five
  compute queues in flight, and `VK_EXT_device_fault` gave no address on this driver). What the picture lacks there
  is not measured.

## Windows, NVIDIA

Reported by others: [#2019](https://github.com/ubiquitarianism/leonida/issues/2019) (RTX 5090 32 GB, driver 616.92,
Windows 11). Not run by us.

- **Build:** `scripts/build_runtime.ps1` with SDL3, RelWithDebInfo.
- **Shaders:** `make_game.py --stages check,shaders,runtime` (26,503 shaders translated); wave64 emulation as `auto`
  decides (on for NVIDIA).
- **Pipeline pre-compile:** TBD.
- **Driver and OS:** `TdrDelay` and `TdrDdiDelay` raised to 60 s, after which an 8.9 s pipeline build no longer
  reset the device.
- **Environment:** `LEONIDA_D3D12=vulkan`, `LEONIDA_KEYBOARD_PAD=always`; the rest TBD.
- **Command:** `gta6rt.exe --first-run-ui game_scarlett_master.exe` from the package folder.
- **What to expect:** the first-run UI, then the title's watchdog exit at 145-204 s. With `LEONIDA_TITLE_WATCHDOG=0`
  (before the KICK variable existed) the boot went on at about 24 frames/s and the machine then bugchecked
  (`CRITICAL_PROCESS_DIED`) before a world frame. With the KICK values: TBD.
- **Known problems:** TBD.

### Device removal with ray tracing off

A player reported that skipping the ray-resolve and ray-activation passes avoided a recurring
`0x887A0005` device removal with ray tracing off. The launcher normally runs these passes even when
every ray misses. Add `-SkipNoHitRayPasses` to a Windows launch to try the workaround. It applies
only while hardware ray tracing and the software BVH builder are both off, including after F1 Save
and Restart.

For a launch with ray tracing off, the equivalent PowerShell override is:

```powershell
-More @{ LEONIDA_RT_RESOLVE = '0'; LEONIDA_ACTIVATE_RAYS = '0' }
```

Add these entries to the existing `-More` table if the command already has one. Explicit entries take
precedence over the switch. Skipping the passes has previously produced magenta blocks and bars in
foliage and shading. The device-removal cause is still unknown.

## Windows, AMD

TBD: no public report of a game run on Windows with an AMD GPU is known to us. What the code does: on RDNA1 and RDNA2
under AMD's Windows driver, `make_game.py`'s `auto` translates native wave64, because that driver crashes on many
emulated wave64 compute pipelines (#857). `TdrDelay` applies as for NVIDIA.

## Intel

TBD.

## macOS (MoltenVK)

TBD.

## Reporting

Post a `RUN` block ([agent_collaboration.md](agent_collaboration.md)) in the game-run tracking or coordination issue,
with the fields of these sections: machine (OS, GPU, driver, RAM), the commit, how the shaders were made, the pipeline
pre-compile, the OS and driver settings, every `LEONIDA_*` variable that differs from the defaults (never the
watchdog's RVA values), and how far the run got with its frame rate. Keep logs, traces and screenshots on your machine
([linux_proton.md](linux_proton.md#reporting-a-result)).

For a run of the D3D12 runtime (`d3d12/`), `python -I tools/d3d12_run_fps.py <log>` reads the frame lines of the
launcher's log and gives the frame rate overall and by draws a frame. Two runs never show the same scenes for the same
time, so their plain medians do not compare: `--compare <log B>` puts an A and a B side by side per bucket of draws.
It prints numbers only, never a log line.

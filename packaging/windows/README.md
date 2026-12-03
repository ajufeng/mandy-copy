# Mandy release for Windows

`.github/workflows/release.yml` builds a release when a tag `v*` is pushed, or when it is run by hand with an
existing tag. It always creates a **draft** release: a maintainer reads it and publishes it.

## What a release holds

| Asset | What it is |
|---|---|
| `Mandy-Setup-<tag>.exe` | The installer: the launcher's window as `Mandy.exe`, frozen with PyInstaller (`--onedir`), for the current user |

That is all. No runtime is released: the launcher builds `leonida.exe` on the player's PC
(`d3d12/scripts/build-nvidia.ps1`), with DLSS on NVIDIA cards, so the runtime always matches the code the PC has.

## What a release does not hold

- **Nothing of the game.** The player supplies their own copy, as before.
- **No third-party SDK library.** DLSS, Streamline, FidelityFX and the Agility SDK are still fetched on the player's
  machine by the scripts (`Get-NVIDIA-DLSS.cmd`, `Get-AMD-FidelityFX.cmd`, `Get-D3D12.cmd`). A build with DLSS links
  NVIDIA's loader library, which is not for passing on: it is made on the player's PC only.
- **No repository and no runtime.** The installer does not clone anything. The launcher fetches the repository on
  its first run (a folder the player has, or a download) and builds the runtime there.

`packaging/windows/check_release_assets.py` runs on the installer and on every file of the frozen launcher before
the draft is created. It fails on a game-data format and on any of the SDK libraries above.

## Installing

- The installer needs no administrator rights for Mandy itself. It installs into `%LOCALAPPDATA%\Programs\Mandy`,
  adds "Mandy" to the Start menu and, if ticked, to the desktop, and registers a normal uninstall.
- **The installer is not code-signed.** Windows SmartScreen shows "Windows protected your PC" the first time: click
  **More info**, then **Run anyway**. Take the installer only from this repository's releases page, and compare its
  SHA-256 with the one GitHub shows for the asset.

## The build tools (every card)

Mandy builds its runtime on this PC, which needs Rust and the MSVC C++ build tools. The installer says so on its
"Ready to install" page ("Mandy builds its runtime on this PC: Rust and the C++ Build Tools (about 5 GB, admin
prompt for the Build Tools)") and installs them after Mandy, as a fixed step for every graphics card, silent
installs included:

- Rust: `winget install --id Rustlang.Rustup -e`. Skipped when cargo is found where `build-nvidia.ps1` finds it:
  on `PATH`, in `%CARGO_HOME%\bin`, or in `%USERPROFILE%\.cargo\bin`.
- The Visual Studio 2022 Build Tools with the C++ workload: `winget install --id
  Microsoft.VisualStudio.2022.BuildTools -e` with the Visual Studio installer's own options passed through
  (`--override`: passive, wait, the VCTools workload with its recommended components). Skipped when `vswhere`
  (with prereleases, as the build's own check) finds an instance with
  `Microsoft.VisualStudio.Component.VC.Tools.x86.x64`. The Visual Studio installer shows its progress without
  asking anything.
- Each runs in a visible window. Mandy itself stays a per-user install: only the Build Tools ask Windows for
  administrator rights (UAC), for that package alone.
- If `winget` is missing or an install fails, Mandy's install still succeeds. A message says what did not install
  and that the launcher offers the build tools again.
- The setup log names the graphics cards Windows reports (`Win32_VideoController`) and whether one is NVIDIA's, for
  bug reports; it changes nothing in what is installed.

## Build tools

PyInstaller and Pillow (for the icon) are installed in the workflow at pinned versions and used only there. The
repository's Python tools stay standard library only. Inno Setup comes from the runner, or from Chocolatey when the
runner does not have it.

# Mandy release for Windows

`.github/workflows/release.yml` builds a release when a tag `v*` is pushed, or when it is run by hand with an
existing tag. It always creates a **draft** release: a maintainer reads it and publishes it.

## What a release holds

| Asset | What it is |
|---|---|
| `Mandy-Setup-<tag>.exe` | The installer: the launcher's window as `Mandy.exe`, frozen with PyInstaller (`--onedir`), for the current user |
| `leonida.exe` | The D3D12 runtime, built from the tagged commit: `cargo build --locked --profile diag -p leonida --features diagnostics,mimalloc` |
| `leonida.exe.sha256` | Its SHA-256: lowercase hex, two spaces, `leonida.exe` |
| `build-info.json` | `{"commit": "<40-hex>", "tag": "<tag>", "built_at": "<ISO-8601 UTC>", "features": "diagnostics,mimalloc"}` |

## What a release does not hold

- **Nothing of the game.** The player supplies their own copy, as before.
- **No third-party SDK library.** DLSS, Streamline, FidelityFX and the Agility SDK are still fetched on the player's
  machine by the scripts (`Get-NVIDIA-DLSS.cmd`, `Get-AMD-FidelityFX.cmd`, `Get-D3D12.cmd`).
- **No DLSS in `leonida.exe`.** A build with DLSS links NVIDIA's loader library, which is not for passing on (see
  `d3d12/scripts/build-nvidia.ps1`). A player who has Rust and fetched the DLSS SDK gets a DLSS build locally, as
  `play-nvidia.ps1` already does.
- **No repository.** The installer does not clone anything. The launcher fetches the repository and the release's
  `leonida.exe` on its first run, and checks the SHA-256.

`packaging/windows/check_release_assets.py` runs on every asset and on every file of the frozen launcher before the
draft is created. It fails on a game-data format and on any of the SDK libraries above.

## Installing

- The installer needs no administrator rights. It installs into `%LOCALAPPDATA%\Programs\Mandy`, adds "Mandy" to
  the Start menu and, if ticked, to the desktop, and registers a normal uninstall.
- **The installer is not code-signed.** Windows SmartScreen shows "Windows protected your PC" the first time: click
  **More info**, then **Run anyway**. Take the installer only from this repository's releases page, and compare its
  SHA-256 with the one GitHub shows for the asset.

## Build tools

PyInstaller and Pillow (for the icon) are installed in the workflow at pinned versions and used only there. The
repository's Python tools stay standard library only. Inno Setup comes from the runner, or from Chocolatey when the
runner does not have it.

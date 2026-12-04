# Mandy release for Windows

`.github/workflows/release.yml` builds a release when a tag `v*` is pushed, or when it is run by hand with an
existing tag. It always creates a **draft** release: a maintainer reads it and publishes it.

## What a release holds

| Asset | What it is |
|---|---|
| `Mandy-Setup-<tag>.exe` | The installer, `tools/mandy_setup.py` frozen with PyInstaller (`--onefile`). It carries the launcher's window as `Mandy.exe` (frozen `--onedir`, zipped inside) and installs it for the current user |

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

## The installer

Mandy Setup is our own installer, in the launcher's look (its colours, fonts and gradient button), translated like
the launcher (English, French, Spanish, Portuguese, German, from the Windows display language). One window:

- **Install folder**: `%LOCALAPPDATA%\Programs\Mandy` by default, with a Change button. Mandy itself installs for
  the current user, with no administrator rights.
- **Desktop shortcut**: ticked by default. "Mandy" always goes to the Start menu. Both shortcuts carry Mandy's icon
  and the launcher's AppUserModelID (`ProjectLeonida.Mandy`), so the taskbar groups the window with the shortcut.
- **What this PC needs**, found live, each with its state (installed, or about how much it will download):

  | Tool | Why | Found when | Installed with |
  |---|---|---|---|
  | Git | Updates Mandy and fetches its folder | `git` on `PATH`, or `Git\cmd\git.exe` under Program Files or `%LOCALAPPDATA%\Programs` | `winget install --id Git.Git -e` |
  | Rust | Builds Mandy's runtime | cargo where `build-nvidia.ps1` finds it: `PATH`, `%CARGO_HOME%\bin`, `%USERPROFILE%\.cargo\bin` | `winget install --id Rustlang.Rustup -e` |
  | C++ Build Tools | Builds Mandy's runtime | `vswhere` (prereleases too, as the build's own check) finds `Microsoft.VisualStudio.Component.VC.Tools.x86.x64` | `winget install --id Microsoft.VisualStudio.2022.BuildTools -e`, with the VCTools workload passed through `--override` |

  Each winget runs with the package and source agreements accepted and without a console window; its output goes
  to the window's "Show details" log. Only the Build Tools ask Windows for administrator rights (UAC), for that
  package alone.

  Without winget (debloated Windows, LTSC, a Store-less PC), each tool comes from its official installer instead,
  downloaded over https and checked before it runs. Git for Windows' latest 64-bit installer (GitHub API) and
  `vs_BuildTools.exe` (aka.ms) must carry a Valid Authenticode signature from Johannes Schindelin or Microsoft
  Corporation respectively. `rustup-init.exe` is not Authenticode-signed, so it is checked against the SHA-256
  rust-lang publishes beside it. A file that fails its check is deleted, not run, and shown in red with a retry.
  The launcher's banner uses the same code (`tools/mandy_deps.py --install`).
- **Install**: copies Mandy, makes the shortcuts, registers Mandy in Windows' installed apps
  (`HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\Mandy`), then installs the missing tools. A tool that
  does not install (a refused file, a failed download) is shown in red and does not fail the install. Git, Rust and
  the C++ Build Tools are required: the end screen says so, and the launcher asks for the missing ones again at start
  (Play and Update Mandy stay locked until they are installed).
- **Launch Mandy** at the end.

### Uninstalling

From Windows' installed apps, or `Mandy-Setup.exe --uninstall` (a copy of the installer is kept in the install
folder for this). It removes the install folder, the shortcuts and the installed-apps entry. The launcher's own
folder (`%LOCALAPPDATA%\Mandy`: the repository it fetched, its settings) is kept unless the box asking to delete it
is ticked. The game's folder is never touched. Git, Rust and the Build Tools stay: other programs may use them.

### Not code-signed

**The installer is not code-signed.** Windows SmartScreen shows "Windows protected your PC" the first time: click
**More info**, then **Run anyway**. Take the installer only from this repository's releases page, and compare its
SHA-256 with the one GitHub shows for the asset.

### Trying the window

`python -I tools/mandy_setup.py --preview` opens the window and plays a pretend install that changes nothing;
`--preview-missing` shows it as on a PC that has none of the tools, `--preview-start` starts the pretend install at
once.

## Build tools

PyInstaller is installed in the workflow at a pinned version and used only there. The icon is made from
`assets/mandy.png` by `tools/mandy_deps.py` (`png_to_ico`, standard library). The repository's Python tools stay
standard library only.

`tools/mandy_deps.py` (what Mandy needs on the PC, how to find it and install it, the shortcut and the icon) is
shared with the launcher: the Setup and the launcher look in the same places and install the same packages.

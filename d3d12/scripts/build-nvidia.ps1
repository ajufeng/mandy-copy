# Builds the layer the way scripts\play-nvidia.ps1 expects it (the diag profile with diagnostics: the F1 menu,
# the F3 panel and several NVIDIA settings are diagnostics switches).
#   scripts\build-nvidia.ps1            with DLSS when nvidia-sdk\DLSS is there (Get-NVIDIA-DLSS.cmd fetches it),
#                                       without it otherwise
#   scripts\build-nvidia.ps1 -NoDlss    without DLSS even then
#   scripts\build-nvidia.ps1 -DlssSdk <your checkout of github.com/NVIDIA/DLSS>
# A build with DLSS links NVIDIA's loader library: it is for your own use, not for passing on.
param(
    [string]$DlssSdk,
    [switch]$NoDlss
)
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $DlssSdk) { $DlssSdk = Join-Path $root 'nvidia-sdk\DLSS' }
# mimalloc is the process allocator: with the system heap a quarter of the submitting thread's running time was
# in the heap (profile of 2026-11-27), and the same view took 95 ms a frame against 78 with it.
$features = 'diagnostics,mimalloc'
if (-not $NoDlss -and (Test-Path (Join-Path $DlssSdk 'lib\Windows_x86_64\x64\nvsdk_ngx_d.lib'))) {
    $env:LEONIDA_DLSS_SDK = (Resolve-Path $DlssSdk).Path
    $features = 'diagnostics,dlss,mimalloc'
    Write-Host "Building with DLSS (SDK: $env:LEONIDA_DLSS_SDK)"
} else {
    Write-Host 'Building without DLSS (Get-NVIDIA-DLSS.cmd fetches its files; without them the picture is stretched to the screen)'
}
# cargo comes with Rust (rustup). One installed after this window opened is in CARGO_HOME\bin but not yet on the
# window's PATH; without Rust at all, say so here rather than leave PowerShell's localized "not recognized" error.
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    $cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $HOME '.cargo' }
    $env:PATH = (Join-Path $cargoHome 'bin') + [IO.Path]::PathSeparator + $env:PATH
}
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Host 'Rust is not installed (no cargo), so leonida.exe cannot be built. Install it from https://rustup.rs'
    Write-Host '(or: winget install Rustlang.Rustup), then close this window, open a new one and start again.'
    exit 1
}
# The toolchain's target is x86_64-pc-windows-msvc: it links with the Visual Studio C++ build tools, which vswhere
# finds (a Developer prompt sets VCINSTALLDIR instead). Without them cargo stops at its first link with link.exe.
if ($env:OS -eq 'Windows_NT' -and -not $env:VCINSTALLDIR) {
    # -prerelease: rustc also links with a Preview or Insiders Visual Studio.
    $vswhere = if (${env:ProgramFiles(x86)}) { Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe' }
    $vs = if ($vswhere -and (Test-Path -LiteralPath $vswhere -PathType Leaf)) {
        & $vswhere -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    }
    if (-not $vs) {
        Write-Host 'The Visual Studio Build Tools (2022 or later) with "Desktop development with C++" are not installed, so'
        Write-Host 'leonida.exe cannot be linked. Install them (winget install Microsoft.VisualStudio.2022.BuildTools --override'
        Write-Host '"--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"), then start again.'
        exit 1
    }
}
Push-Location $root
try { cargo build --locked --profile diag -p leonida --features $features } finally { Pop-Location }
if ($LASTEXITCODE -eq 0) { Set-Content -Path (Join-Path $root 'target\diag\built-with.txt') -Value $features -Encoding ascii }
if ($LASTEXITCODE -eq 0) { Write-Host "Built: $(Join-Path $root 'target\diag\leonida.exe'). Next: scripts\play-nvidia.ps1 -Exe <your copy's executable>" }

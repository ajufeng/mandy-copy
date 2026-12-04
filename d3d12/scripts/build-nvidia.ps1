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
# Players hit "The term 'cargo' is not recognized" (issue 3117): Rust missing, or installed from a window opened before
# rustup changed PATH. Take rustup's own folder when PATH does not have it yet, and say what to install otherwise.
# rustup puts cargo in %CARGO_HOME%\bin when CARGO_HOME is set, in %USERPROFILE%\.cargo\bin otherwise.
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    $homes = @($env:CARGO_HOME, $(if ($env:USERPROFILE) { Join-Path $env:USERPROFILE '.cargo' })) | Where-Object { $_ }
    $cargoBin = $homes | ForEach-Object { Join-Path $_ 'bin' } | Where-Object { Test-Path (Join-Path $_ 'cargo.exe') } |
        Select-Object -First 1
    if ($cargoBin) {
        $env:PATH = "$cargoBin;$env:PATH"
    } else {
        Write-Host 'cargo was not found: Rust is probably not installed. Install it from https://rustup.rs with the default options, then start again (the README lists what else the build needs).'
        exit 9009
    }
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

# cargo builds for the host of the toolchain rustup picks, and rust-toolchain.toml installs the msvc target without
# selecting it. With Rust set up by hand on a GNU host (rustup's default host x86_64-pc-windows-gnu; Mandy Setup
# installs rustup for the msvc host) leonida.exe came out a GNU build: about 128 MB, mostly DWARF debug information,
# against about 22, with no export table and d3d12.dll loaded at start instead of on first use (apps\leonida\build.rs
# gives the exports and the delay-load to the msvc linker only), so Direct3D 12 cannot take the Agility SDK from the
# D3D12 folder. There the msvc target is built, and its exe and pdb are copied to target\diag, where play-nvidia.ps1,
# play-d3d12.ps1 and the launcher take it (beside the D3D12 folder). rustc is asked in the d3d12 folder, so
# rust-toolchain.toml picks its toolchain as it does cargo's; when rustc cannot say, the build is the plain one.
$msvc = 'x86_64-pc-windows-msvc'
$targetArgs = @()
# rustc's output lines, or nothing when it fails. scripts\play-d3d12.ps1 runs this script with $ErrorActionPreference
# 'Stop'; when its output is also taken inside PowerShell (2>&1), Windows PowerShell makes a line rustup or rustc
# writes to stderr (a toolchain being synced) an error that ends the call: in here such a line is only shown.
function Get-RustcLines {
    $ErrorActionPreference = 'Continue'
    try { $lines = & rustc @args; if ($LASTEXITCODE -eq 0) { $lines } } catch {}
}
Push-Location $root
try {
    $rustHost = $null
    foreach ($line in @(Get-RustcLines '-vV')) { if ($line -match '^host: (\S+)') { $rustHost = $Matches[1]; break } }
    if ($rustHost -and $rustHost -notlike '*-pc-windows-msvc') {
        # The target's standard library is in the toolchain's sysroot once it is installed; without it cargo stops at
        # "can't find crate for `core`". A sysroot rustc does not give, or one that is not there (rustc prints it in
        # UTF-8 and Windows PowerShell reads it in the console's code page: a user folder with an accent), is left to
        # cargo.
        $sysroot = @(Get-RustcLines '--print' 'sysroot')[0]
        if ($sysroot -and (Test-Path -LiteralPath $sysroot -PathType Container)) {
            $libs = [IO.Path]::Combine($sysroot, 'lib', 'rustlib', $msvc, 'lib')
            if (-not (Get-ChildItem -LiteralPath $libs -Filter 'libcore-*.rlib' -ErrorAction SilentlyContinue)) {
                Write-Host "Rust's $msvc target is not installed (this Rust builds for $rustHost). In $root, run: rustup target add $msvc"
                exit 1
            }
        }
        Write-Host "This Rust builds for $rustHost, not MSVC: building the $msvc target, then copying leonida.exe to target\diag"
        $targetArgs = @('--target', $msvc)
    }
    cargo build --locked --profile diag -p leonida --features $features @targetArgs
} finally { Pop-Location }
if ($LASTEXITCODE -eq 0 -and $targetArgs) {
    $from = [IO.Path]::Combine($root, 'target', $msvc, 'diag')
    $to = [IO.Path]::Combine($root, 'target', 'diag')
    # cargo's own leonida.exe and leonida.pdb in target\diag are hard links to its files in deps: each is removed
    # first, so the copy does not write the msvc build through it into cargo's file.
    $exe = Join-Path $to 'leonida.exe'
    $built = Join-Path $from 'leonida.exe'
    try {
        # None there (cargo wrote elsewhere: CARGO_TARGET_DIR): the old files stay.
        if (-not (Test-Path -LiteralPath $built -PathType Leaf)) { throw "there is no $built" }
        New-Item -ItemType Directory -Force -Path $to -ErrorAction Stop | Out-Null
        if (Test-Path -LiteralPath $exe -PathType Leaf) { Remove-Item -LiteralPath $exe -Force -ErrorAction Stop }
        Copy-Item -LiteralPath $built -Destination $to -ErrorAction Stop
        # Dated now: play-nvidia.ps1 refreshes leonida_sm.exe only from a newer leonida.exe, and a build cargo found up
        # to date keeps the date it was made, which can be older than the GNU build it replaces.
        (Get-Item -LiteralPath $exe).LastWriteTime = Get-Date
    } catch {
        Write-Host "The $msvc build was not copied to ${to}: $($_.Exception.Message)"
        exit 1
    }
    # The pdb only gives the exe its symbols: one that cannot be replaced (held open by a debugger) is said, and the
    # build stands.
    $pdb = Join-Path $from 'leonida.pdb'
    $symbols = Join-Path $to 'leonida.pdb'
    if (Test-Path -LiteralPath $pdb) {
        try {
            if (Test-Path -LiteralPath $symbols -PathType Leaf) { Remove-Item -LiteralPath $symbols -Force -ErrorAction Stop }
            Copy-Item -LiteralPath $pdb -Destination $to -ErrorAction Stop
        } catch { Write-Host "leonida.pdb was not copied to $to (leonida.exe was): $($_.Exception.Message)" }
    }
}
if ($LASTEXITCODE -eq 0) { Set-Content -Path (Join-Path $root 'target\diag\built-with.txt') -Value $features -Encoding ascii }
if ($LASTEXITCODE -eq 0) { Write-Host "Built: $(Join-Path $root 'target\diag\leonida.exe'). Next: scripts\play-nvidia.ps1 -Exe <your copy's executable>" }
exit $LASTEXITCODE

# Report whether Rust's cargo is available, even if this shell predates the install. Only a build needs to
# keep the Cargo home bin directory on PATH after checking it.
param([switch]$AddToPath)

if (Get-Command cargo -ErrorAction SilentlyContinue) { return $true }

$profileHome = if ($env:USERPROFILE) { $env:USERPROFILE } else { $HOME }
$defaultCargoHome = if ($profileHome) { Join-Path $profileHome '.cargo' }
$originalPath = $env:PATH
foreach ($cargoHome in @($env:CARGO_HOME, $defaultCargoHome)) {
    if (-not $cargoHome) { continue }

    $cargoBin = Join-Path $cargoHome 'bin' -ErrorAction SilentlyContinue
    if (-not $cargoBin) { continue }

    $env:PATH = $cargoBin + [IO.Path]::PathSeparator + $originalPath
    if (Get-Command cargo -ErrorAction SilentlyContinue) {
        if (-not $AddToPath) { $env:PATH = $originalPath }
        return $true
    }
}
$env:PATH = $originalPath
return $false

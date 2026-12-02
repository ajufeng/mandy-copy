# Report whether Rust's cargo is available, even if this shell predates the install. Only a build needs to
# keep the Cargo home bin directory on PATH after checking it.
param([switch]$AddToPath)

if (Get-Command cargo -ErrorAction SilentlyContinue) { return $true }

$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $HOME '.cargo' }
$cargoBin = Join-Path $cargoHome 'bin' -ErrorAction SilentlyContinue
if (-not $cargoBin) { return $false }

$originalPath = $env:PATH
$env:PATH = $cargoBin + [IO.Path]::PathSeparator + $originalPath
$found = [bool](Get-Command cargo -ErrorAction SilentlyContinue)
if (-not $found -or -not $AddToPath) { $env:PATH = $originalPath }
return $found

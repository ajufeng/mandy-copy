param(
    [string]$PortableOutput
)

$ErrorActionPreference = 'Stop'
$runtime = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$source = Join-Path $runtime 'launcher\MandyLauncher.cs'
$profileImage = Join-Path $runtime 'launcher\mandy-profile.png'
$playScript = Join-Path $runtime 'scripts\play-nvidia.ps1'
$outputDir = Join-Path $runtime 'target\launcher'
$output = Join-Path $outputDir 'MandyLauncher.exe'
$runtimeExe = Join-Path $runtime 'target\diag\leonida.exe'
$runtimeFeatures = Join-Path $runtime 'target\diag\built-with.txt'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'

if (-not (Test-Path -LiteralPath $compiler)) {
    throw "The .NET Framework C# compiler was not found: $compiler"
}
if (-not (Test-Path -LiteralPath $source)) {
    throw "Launcher source was not found: $source"
}
if (-not (Test-Path -LiteralPath $profileImage)) {
    throw "Launcher profile image was not found: $profileImage"
}
if (-not (Test-Path -LiteralPath $playScript)) {
    throw "Portable launch script was not found: $playScript"
}

New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
$references = @(
    (Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\System.dll'),
    (Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\System.Drawing.dll'),
    (Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\System.Windows.Forms.dll')
)
$arguments = @('/nologo', '/target:winexe', '/platform:x64', "/out:$output")
if ((Test-Path -LiteralPath $runtimeFeatures) -and (Get-Content -LiteralPath $runtimeFeatures -Raw) -match 'dlss') {
    $arguments += '/define:MANDY_RUNTIME_DLSS'
}
foreach ($reference in $references) {
    $arguments += "/reference:$reference"
}
$arguments += "/resource:$playScript,MandyUpdateLauncher.play-nvidia.ps1"
$arguments += "/resource:$profileImage,MandyUpdateLauncher.profile.png"
$arguments += $source
& $compiler @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Mandy launcher compilation failed with exit code $LASTEXITCODE."
}

Write-Host "Built: $output"
if ($PortableOutput) {
    if (-not (Test-Path -LiteralPath $runtimeExe)) {
        throw "The runtime executable is missing: $runtimeExe"
    }
    $portable = [IO.Path]::GetFullPath($PortableOutput)
    New-Item -ItemType Directory -Force -Path $portable | Out-Null
    Copy-Item -LiteralPath $output -Destination (Join-Path $portable 'MandyLauncher.exe') -Force
    Copy-Item -LiteralPath $runtimeExe -Destination (Join-Path $portable 'victory.exe') -Force
    Write-Host "Portable pair: $portable\MandyLauncher.exe + victory.exe"
}

param(
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')][string]$Attempt,
    [ValidateSet('X','S')][string]$Profile = 'X',
    [string]$Worktree = 'C:\Users\Dean\leonida-d3d12',
    [switch]$Generated,
    [switch]$NoPrecompile,
    [string]$RunRoot = 'C:\Users\Dean\leonida-runs\d3d12',
    [string]$TempDir = 'D:\Leonida-d3d12-run\tmp'
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'runner_options.ps1')

$dir = Join-Path $RunRoot $Attempt
$guardTimeout = [datetime]::UtcNow.AddSeconds(20)
$identity = "$PID $((Get-Process -Id $PID).StartTime.ToUniversalTime().ToFileTimeUtc())"
while ((Get-Content -LiteralPath "$dir\guard-ready" -Raw -ErrorAction SilentlyContinue) -ne $identity) {
    if ([datetime]::UtcNow -gt $guardTimeout) { throw 'Capacity monitor did not start' }
    Start-Sleep -Milliseconds 100
}

$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$mutex = [Threading.Mutex]::new($false, "Global\Leonida.D3D12.Unattended.$sid")
$ownsMutex = $false
try {
    try { $ownsMutex = $mutex.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (-not $ownsMutex) { throw 'Another guarded game attempt is active' }
    if (Get-Process leonida,leonida_sm,gta6rt -ErrorAction SilentlyContinue) {
        throw 'Another game process is active'
    }

    $options = Read-UnattendedOptions "$dir\effective-options.json"
    Assert-UnattendedMenuOptions $Worktree $options
    $budget = Get-Content -LiteralPath "$dir\space.json" -Raw | ConvertFrom-Json
    foreach ($name in $unattendedPaths) {
        if ($options.ContainsKey($name) -and $options[$name] -notin $budget.extra_paths) {
            throw "Missing storage coverage for unattended option $name"
        }
    }
    if ($options.ContainsKey('LEONIDA_RECORD')) {
        $recordEstimate = @($budget.estimates | Where-Object {
            $_[0] -eq $options.LEONIDA_RECORD -and $_[1] -ge 12884901888L
        })
        if (-not $recordEstimate.Count) { throw 'Missing recording storage reserve' }
    }
    Assert-UnattendedActive $dir

    # All runtime options come from this worker or its checked manifest.
    Clear-UnattendedRuntimeEnvironment
    $env:LOCALAPPDATA = "$dir\local"
    $env:TEMP = $TempDir
    $env:TMP = $TempDir
    $env:CARGO_TARGET_DIR = Join-Path $Worktree 'd3d12\target'
    $env:CARGO_BUILD_BUILD_DIR = $env:CARGO_TARGET_DIR
    if ($env:CARGO_HOME) { $env:CARGO_HOME = Get-RunnerDirectoryPath $env:CARGO_HOME }
    if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME = Get-RunnerDirectoryPath $env:RUSTUP_HOME }
    if ($env:SCCACHE_DIR) { $env:SCCACHE_DIR = Get-RunnerDirectoryPath $env:SCCACHE_DIR }

    $seed = Join-Path $RunRoot 'save-seed'
    $runData = Join-Path $dir 'profile'
    $cache = Join-Path $RunRoot 'state\cache-2'
    New-Item -ItemType Junction -Path "$runData\cache-2" -Target $cache | Out-Null
    robocopy $seed "$runData\data" /E /XJ /R:1 /W:1 /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "Copying the private save failed ($LASTEXITCODE)" }

    $inputPath = Join-Path $dir 'input.txt'
    $inputFile = Get-Item -LiteralPath $inputPath -ErrorAction SilentlyContinue
    if ($inputFile -and ($inputFile.PSIsContainer -or ($inputFile.Attributes -band [IO.FileAttributes]::ReparsePoint))) {
        throw 'The synthetic input needs an ordinary attempt-local file'
    }
    $more = @{LEONIDA_CAPTURE="$dir\capture"; LEONIDA_KEYS_FILE=$inputPath}
    foreach ($option in $options.GetEnumerator()) { $more[$option.Key] = $option.Value }
    $launch = @{Game='C:\Users\Dean\gta6xbox\src'; Data=$runData; Log=$true; More=$more}
    if ($Profile -eq 'S') { $launch.SeriesS = $true }
    if (-not $Generated) { $launch.NoFrameGen = $true }
    if ($NoPrecompile) { $launch.NoPrecompile = $true }
    Add-UnattendedPresentationOptions $launch $options $Worktree
    $launch | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath "$dir\recipe.json"
    Get-Process cargo,rustc,cmake,cl,link -ErrorAction SilentlyContinue |
        Select-Object Id,Name,Path | ConvertTo-Json | Set-Content -LiteralPath "$dir\builds-at-launch.json"
    Set-Location -LiteralPath $Worktree
    & (Join-Path $Worktree 'scripts\play-d3d12.ps1') @launch
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}

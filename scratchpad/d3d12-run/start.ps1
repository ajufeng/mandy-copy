param(
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')][string]$Name,
    [ValidateSet('X','S')][string]$Profile = 'X',
    [switch]$Generated,
    [switch]$NoPrecompile,
    [string]$Source = 'C:\Users\Dean\leonida-d3d12',
    [string]$RunRoot = 'C:\Users\Dean\leonida-runs\d3d12',
    [string]$TempDir = 'D:\Leonida-d3d12-run\tmp',
    [string]$Python = 'C:\Python314\python.exe',
    [ValidateRange(0, 2147483647)][int]$SystemCommitTargetGiB = 62,
    [ValidatePattern('\A(?:[1-9]|[1-8][0-9]|90)\z')][string]$TimeLimitMinutes = '20',
    [switch]$PreflightOnly
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'runner_options.ps1')

# Start-Process joins ArgumentList into a Windows command line, so quote path arguments.
function Quote-RunnerPath([string]$Path) {
    return '"' + ($Path -replace '(\\+)$', '$1$1') + '"'
}

$Source = Get-RunnerDirectoryPath $Source
$RunRoot = Get-RunnerDirectoryPath $RunRoot
$TempDir = Get-RunnerDirectoryPath $TempDir
$dir = Join-Path $RunRoot $Name
[IO.Directory]::CreateDirectory($dir) | Out-Null
$reservation = [IO.File]::Open(
    (Join-Path $dir 'launch.lock'), [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::Write, [IO.FileShare]::None
)
try {
    if (Test-Path -LiteralPath "$dir\pid.txt") { throw 'Attempt already exists' }
    $optionsPath = Join-Path $dir 'options.json'
    if (-not (Test-Path -LiteralPath $optionsPath)) {
        @{LEONIDA_LOG='info,leonida_gpu::frame=debug'} | ConvertTo-Json | Set-Content -LiteralPath $optionsPath
    }
    $options = Read-UnattendedOptions $optionsPath
    Assert-UnattendedMenuOptions $Source $options

    $runtime = Join-Path $Source 'd3d12'
    if (-not (Test-Path -LiteralPath $runtime -PathType Container)) { throw "Missing D3D12 runtime directory: $runtime" }
    $budget = @{
        output = $dir
        temp = $TempDir
        cargo_target = Join-Path $runtime 'target'
        extra_paths = @($runtime, (Join-Path $RunRoot 'state\cache-2'))
        estimates = @()
        time_limit_minutes = [int]$TimeLimitMinutes
        # One title run used 15.5 GiB on C: abruptly. Retain room for that and the 4 GiB stop floor.
        minimum_start_system_gib = 20
        system_commit_target_gib = $SystemCommitTargetGiB
    }
    foreach ($path in @($TempDir, $budget.cargo_target, "$dir\capture", "$dir\local", "$dir\profile\data")) {
        [IO.Directory]::CreateDirectory($path) | Out-Null
    }
    $budget.extra_paths += @("$dir\capture", "$dir\local", "$dir\profile\data")
    $userProfile = if ($env:USERPROFILE) { $env:USERPROFILE } else { [Environment]::GetFolderPath('UserProfile') }
    $cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $userProfile '.cargo' }
    $rustupHome = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $userProfile '.rustup' }
    foreach ($homePath in @($cargoHome, $rustupHome)) {
        $budget.extra_paths += Get-RunnerExistingParent $homePath
    }
    if ($env:SCCACHE_DIR) { $budget.extra_paths += Get-RunnerExistingParent $env:SCCACHE_DIR }
    foreach ($key in $unattendedPaths) {
        if (-not $options.ContainsKey($key)) { continue }
        $path = $options[$key]
        [IO.Directory]::CreateDirectory($path) | Out-Null
        $budget.extra_paths += $path
        if ($key -eq 'LEONIDA_RECORD') { $budget.estimates += ,@($path, 12884901888L) }
    }
    $options | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 -LiteralPath "$dir\effective-options.json"
    $budget | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 -LiteralPath "$dir\space.json"
    & $Python -I (Join-Path $PSScriptRoot 'verify_space.py') $dir
    if ($LASTEXITCODE -ne 0) { throw 'Insufficient verified disk space for launch' }
    if ($PreflightOnly) { return }

    $argv = @(
        '-NoProfile','-ExecutionPolicy','Bypass','-File',(Quote-RunnerPath (Join-Path $PSScriptRoot 'run.ps1')),
        '-Attempt',$Name,'-Profile',$Profile,'-Worktree',(Quote-RunnerPath $Source),
        '-RunRoot',(Quote-RunnerPath $RunRoot),'-TempDir',(Quote-RunnerPath $TempDir)
    )
    if ($Generated) { $argv += '-Generated' }
    if ($NoPrecompile) { $argv += '-NoPrecompile' }
    $p = Start-Process powershell -PassThru -WindowStyle Hidden -ArgumentList $argv `
        -RedirectStandardOutput "$dir\out.log" -RedirectStandardError "$dir\err.log"
    $p.Id | Set-Content -LiteralPath "$dir\pid.txt"
    $p.StartTime.ToUniversalTime().ToFileTimeUtc() | Set-Content -LiteralPath "$dir\created.txt"
    $guardArgs = @('-I',(Quote-RunnerPath (Join-Path $PSScriptRoot 'monitor.py')),(Quote-RunnerPath $dir))
    $guard = Start-Process $Python -PassThru -WindowStyle Hidden -ArgumentList $guardArgs `
        -RedirectStandardOutput "$dir\monitor.log" -RedirectStandardError "$dir\monitor.err"
    $guard.Id | Set-Content -LiteralPath "$dir\monitor.pid"
    "run $($p.Id) monitor $($guard.Id)"
} finally {
    $reservation.Dispose()
}

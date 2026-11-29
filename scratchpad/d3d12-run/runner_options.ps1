$unattendedPaths = 'LEONIDA_CAPTURE', 'LEONIDA_RECORD', 'LEONIDA_CACHE_DIR', 'LEONIDA_DATA_DIR'
$unattendedOptions = @('LEONIDA_LOG') + $unattendedPaths
# Scalar entries written by the D3D12 F1 menu. Review new entries for storage effects before adding them.
$unattendedMenuScalars = @(
    'LEONIDA_UPSCALE', 'LEONIDA_RENDER_SCALE', 'LEONIDA_FRAME_GEN', 'LEONIDA_ASPECT', 'LEONIDA_PRESENT_SCALE',
    'LEONIDA_FPS_LINE', 'LEONIDA_FPS_CAP', 'LEONIDA_BVH_BUILDER', 'LEONIDA_DLSS_PRESET', 'LEONIDA_DLSS_SHARPNESS',
    'LEONIDA_MENU_SMOOTH_MOTION', 'LEONIDA_MENU_CONSOLE', 'LEONIDA_ADAPTER', 'LEONIDA_PANEL', 'LEONIDA_RELAY',
    'LEONIDA_RELAY_COPY', 'LEONIDA_FETCH_CHECK', 'LEONIDA_WIDE_BACK', 'LEONIDA_CARD_STEPS', 'LEONIDA_TEXTURE_NO_WAIT',
    'LEONIDA_HEAP_RECHECK_EVERY', 'LEONIDA_NULL_SAMPLER_LINEAR', 'LEONIDA_AMBIENT', 'LEONIDA_AMBIENT_AIR',
    'LEONIDA_NAN_SCRUB', 'LEONIDA_THIN', 'LEONIDA_JOIN_PARTS', 'LEONIDA_JOIN_COPIES', 'LEONIDA_UPLOAD_AHEAD',
    'LEONIDA_INDIRECT_WINDOW', 'LEONIDA_INDIRECT_BATCH', 'LEONIDA_CARD_REHASH_RUNS', 'LEONIDA_MAP_THREADS',
    'LEONIDA_TITLE_PRIORITIES', 'LEONIDA_CARD_AWAKE', 'LEONIDA_SHOW_AFTER', 'LEONIDA_PIPELINE_WAIT_MS',
    'LEONIDA_DYNAMIC_SLOTS', 'LEONIDA_CARD_BUFFERS_MB', 'LEONIDA_OWN_UPSCALER', 'LEONIDA_VIPATCH_NO_VIGNETTE',
    'LEONIDA_D3D12_DRED'
)

function Get-RunnerDirectoryPath([string]$Path) {
    $provider = $null
    $drive = $null
    $resolved = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path, [ref]$provider, [ref]$drive)
    if ($provider.Name -ne 'FileSystem') { throw "Expected a file system directory: $Path" }
    return $resolved
}

function Read-UnattendedOptions([string]$Path) {
    $source = Get-Content -LiteralPath $Path -Raw
    if ([string]::IsNullOrWhiteSpace($source) -or -not $source.TrimStart().StartsWith('{')) {
        throw 'The unattended options must be a JSON object.'
    }
    $options = @{}
    foreach ($option in (ConvertFrom-Json -InputObject $source).PSObject.Properties) {
        $name = $option.Name
        if ($name -notin $unattendedOptions) { throw "Unsupported unattended option: $name" }
        if ($option.Value -isnot [string] -or [string]::IsNullOrWhiteSpace($option.Value)) {
            throw "Unattended option $name needs a nonempty string."
        }
        $value = $option.Value
        if ($name -in $unattendedPaths) { $value = Get-RunnerDirectoryPath $value }
        $options[$name] = $value
    }
    return $options
}

function Get-RunnerExistingParent([string]$Path) {
    $directory = Get-RunnerDirectoryPath $Path
    while (-not (Test-Path -LiteralPath $directory -PathType Container)) {
        if (Test-Path -LiteralPath $directory) { throw "Expected a directory: $directory" }
        $parent = Split-Path -Parent $directory
        if (-not $parent -or $parent -eq $directory) { throw "No existing parent directory for $Path" }
        $directory = $parent
    }
    return $directory
}

function Assert-UnattendedMenuOptions([string]$Worktree, [hashtable]$Options) {
    $menu = Join-Path $Worktree 'd3d12\leonida-settings.txt'
    if (-not (Test-Path -LiteralPath $menu -PathType Leaf)) { return }
    foreach ($line in Get-Content -LiteralPath $menu) {
        if ($line -notmatch '^\s*(LEONIDA_[A-Z0-9_]+)\s*=(.*)$' -or -not $Matches[2].Trim()) { continue }
        $name = $Matches[1]
        if ($name -notin $unattendedOptions -and $name -notin $unattendedMenuScalars) {
            throw "Unsupported saved menu setting for an unattended run: $name"
        }
        if ($name -in $unattendedPaths -and -not $Options.ContainsKey($name)) {
            throw "Put saved menu output $name in options.json so the unattended run can budget its destination."
        }
    }
}

function Assert-UnattendedActive([string]$AttemptDirectory) {
    if (Test-Path -LiteralPath "$AttemptDirectory\stop") { throw 'Attempt stopped before launch' }
    $stopAt = Join-Path $AttemptDirectory 'stop-at.txt'
    if (Test-Path -LiteralPath $stopAt) {
        $deadline = [double]::Parse((Get-Content -LiteralPath $stopAt -Raw), [Globalization.CultureInfo]::InvariantCulture)
        if ([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0 -ge $deadline) {
            throw 'Attempt reached its configured stop time before launch'
        }
    }
}

function Clear-UnattendedRuntimeEnvironment {
    foreach ($variable in (Get-ChildItem Env: | Where-Object Name -Like 'LEONIDA_*')) {
        Remove-Item -LiteralPath "Env:$($variable.Name)"
    }
}

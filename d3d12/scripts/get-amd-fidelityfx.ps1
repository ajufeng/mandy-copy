# Fetches AMD's two signed FidelityFX DLLs that FSR 3 frame generation needs (about 29 MB) from AMD's own GitHub
# (GPUOpen-LibrariesAndSDKs/FidelityFX-SDK, Kits/FidelityFX/signedbin at a pinned tag) into amd-sdk\FidelityFX\bin
# here (git-ignored), the folder play-nvidia.ps1 reads by default. They are AMD's, under AMD's licence (saved beside
# them: read it); this repository does not and may not carry them, so each person gets them from AMD directly.
# Get-AMD-FidelityFX.cmd in the d3d12 folder runs this; so does the launcher's Tools > Fetch AMD FidelityFX files.
#   scripts\get-amd-fidelityfx.ps1
# Each DLL is checked before it is kept: its size and git blob hash are the pinned tag's, and its Authenticode
# signature is valid and AMD's (crates/leonida-gpu/src/fsr.rs checks the signature again before loading it). Any
# failure deletes what was fetched and ends with a non-zero code. -From takes the files from a local folder instead
# of the network (the tests).
# -Upscaler also fetches AMD's FSR 4 upscaler, amd_fidelityfx_upscaler_dx12.dll (about 55 MB more), for
# LEONIDA_UPSCALE=fsr4 on AMD cards (crates/leonida-gpu/src/fsr4.rs, after Darner's get-amd-fsr.ps1): checked the same
# way, and against its pinned SHA-256 as well.
#   scripts\get-amd-fidelityfx.ps1 -Upscaler
param(
    # The SDK whose structure versions fsr.rs speaks: FidelityFX SDK v2.4.0 (frame generation 4.0.2, its DX12 swap
    # chain 4.0.0). Another tag needs its sizes and hashes below, and fsr.rs's versions checked against its headers.
    [string]$Tag = 'v2.4.0',
    [string]$From,
    [switch]$Upscaler
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest's progress bar makes it many times slower
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$kit = Join-Path $root 'amd-sdk\FidelityFX'
$bin = Join-Path $kit 'bin'
$work = Join-Path $kit 'download'
$base = "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/$Tag/Kits/FidelityFX"
# The two files fsr.rs loads, with the pinned tag's size and git blob hash (git ls-tree; SHA-1 of "blob <size>\0"
# and the bytes).
$pins = @{
    'v2.4.0' = [ordered]@{
        'amd_fidelityfx_loader_dx12.dll' = @{ Size = 39184; Blob = 'f1afee09dd3bcded005c722b1e94befb3ee3f9e6' }
        'amd_fidelityfx_framegeneration_dx12.dll' = @{ Size = 29679376; Blob = '445674331676665f18b5acd1b3c8621629cb0e75' }
    }
}
# FSR 4's upscaler (-Upscaler), which fsr4.rs loads alone: its size and blob hash from the tag's tree, and the SHA-256
# of the copy at that tag (the same as Darner's scripts/get-amd-fsr.ps1 pins).
$upscalerPins = @{
    'v2.4.0' = [ordered]@{
        'amd_fidelityfx_upscaler_dx12.dll' = @{ Size = 57664272; Blob = '6d01d9f52c412fc336350f04e948eb1bee196a38'; Sha256 = 'AAD4FCCCCB29084A655F9A4F9F613BD22C8C03FB4A0F8840148CC6543B4CCACE' }
    }
}
$want = $pins[$Tag]
if (-not $want -or ($Upscaler -and -not $upscalerPins[$Tag])) {
    Write-Host "No sizes and hashes are pinned for FidelityFX SDK $Tag in this script."; exit 1
}
if ($Upscaler) {
    $all = [ordered]@{}
    foreach ($k in $want.Keys) { $all[$k] = $want[$k] }
    foreach ($k in $upscalerPins[$Tag].Keys) { $all[$k] = $upscalerPins[$Tag][$k] }
    $want = $all
}

# One file from a URL, with curl's progress line where Windows has curl (it has since Windows 10 1803).
function Get-File([string]$Url, [string]$To) {
    New-Item -ItemType Directory -Force (Split-Path $To) | Out-Null
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe --location --fail --silent --show-error --progress-bar --output $To $Url
        if ($LASTEXITCODE -ne 0) { throw "could not get $Url" }
    } else {
        Invoke-WebRequest -Uri $Url -OutFile $To -UseBasicParsing
    }
}

# git's hash of a file's bytes: SHA-1 of "blob <size>\0" and the bytes.
function Get-BlobHash([string]$Path) {
    $bytes = [IO.File]::ReadAllBytes($Path)
    $head = [Text.Encoding]::ASCII.GetBytes("blob $($bytes.Length)`0")
    $sha = [Security.Cryptography.SHA1]::Create()
    try {
        $all = New-Object byte[] ($head.Length + $bytes.Length)
        [Array]::Copy($head, $all, $head.Length)
        [Array]::Copy($bytes, 0, $all, $head.Length, $bytes.Length)
        -join ($sha.ComputeHash($all) | ForEach-Object { $_.ToString('x2') })
    } finally { $sha.Dispose() }
}

# Why a fetched DLL cannot be kept, or $null: the pinned size and blob hash, then a valid Authenticode signature
# whose signer is Advanced Micro Devices.
function Test-Dll([string]$Path, $Pin) {
    $size = (Get-Item $Path).Length
    if ($size -ne $Pin.Size) { return "it is $size bytes, not the pinned $($Pin.Size)" }
    $blob = Get-BlobHash $Path
    if ($blob -ne $Pin.Blob) { return "its hash is $blob, not the pinned $($Pin.Blob)" }
    if ($Pin.Sha256) {
        $sha256 = (Get-FileHash $Path -Algorithm SHA256).Hash
        if ($sha256 -ne $Pin.Sha256) { return "its SHA-256 is $sha256, not the pinned $($Pin.Sha256)" }
    }
    $sig = Get-AuthenticodeSignature -FilePath $Path
    if ($sig.Status -ne 'Valid') { return "its signature is not valid ($($sig.Status))" }
    if ("$($sig.SignerCertificate.Subject)" -notmatch 'O="?Advanced Micro Devices') {
        return "it is signed by $($sig.SignerCertificate.Subject), not by Advanced Micro Devices"
    }
    $null
}

$ready = @($want.Keys | Where-Object { Test-Path (Join-Path $bin $_) })
if ($ready.Count -eq $want.Count -and -not @($want.Keys | Where-Object { Test-Dll (Join-Path $bin $_) $want[$_] })) {
    Write-Host "AMD's FidelityFX DLLs ($Tag) are in $bin already, signatures valid."
    exit 0
}

$size = if ($Upscaler) { 'about 85 MB' } else { 'about 29 MB' }
Write-Host "AMD FidelityFX SDK $Tag, signed DLLs from github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK (${size}):"
Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
try {
    foreach ($name in $want.Keys) {
        $to = Join-Path $work $name
        Write-Host "  $name"
        if ($From) {
            New-Item -ItemType Directory -Force $work | Out-Null
            Copy-Item (Join-Path $From $name) $to
        } else {
            Get-File "$base/signedbin/$name" $to
        }
        $why = Test-Dll $to $want[$name]
        if ($why) { throw "$name cannot be kept: $why" }
    }
    # Every file checked: only now into bin, so a failure never leaves one of the pair there.
    New-Item -ItemType Directory -Force $bin | Out-Null
    foreach ($name in $want.Keys) { Move-Item (Join-Path $work $name) (Join-Path $bin $name) -Force }
    if (-not $From) {
        try { Get-File "$base/docs/license.md" (Join-Path $kit 'license.md') }
        catch { Write-Host "  AMD's licence could not be fetched ($($_.Exception.Message)): read it in the SDK on GitHub." }
    }
} catch {
    Write-Host "The FidelityFX DLLs were not kept: $($_.Exception.Message)"
    Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
    exit 1
}
Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "  in $bin, sizes, hashes and AMD's signatures checked"
if (Test-Path (Join-Path $kit 'license.md')) { Write-Host "  AMD's licence for these: $(Join-Path $kit 'license.md')" }
Write-Host ''
Write-Host 'Done. FSR 3 frame generation (Settings > Frame generation > FSR 3, or -FsrFrameGen) uses them from the next start.'
if ($Upscaler) { Write-Host "FSR 4 on an AMD card: scripts\play-nvidia.ps1 -More @{LEONIDA_UPSCALE='fsr4'} (d3d12\README.md, FSR 4 on AMD)." }
exit 0

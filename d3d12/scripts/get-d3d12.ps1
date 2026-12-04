# From trustno1-coder/VIctory-NVIDIA (GPL-3.0-or-later), scripts/get-d3d12.ps1 of v2026.11.27.9.
# Fetches Microsoft's newer Direct3D 12 runtime (the D3D12 Agility SDK, D3D12Core.dll, from Microsoft's own
# NuGet package Microsoft.Direct3D.D3D12) into a D3D12 folder: by default the one beside
# target\diag\leonida.exe, the build scripts\play-nvidia.ps1 runs; -To names another. Windows 10's own Direct3D 12
# stops at shader model 6.5, and every shader the layer translates is 6.6: without this runtime each pipeline is
# refused and the game closes within seconds. leonida.exe asks Windows for this runtime (it exports
# D3D12SDKVersion, set to the version of the file there, and D3D12SDKPath = .\D3D12\); Windows uses it only where
# its own is older. It is Microsoft's, under Microsoft's
# licence (saved beside it: read it); this repository does not carry it. The package and the DLL are checked
# against the SHA-256 pinned for the selected version, and the DLL against Microsoft's signature.
param(
    [string]$Version = '1.614.1',
    [string]$To = ''
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
# Keep the default D3D12Core.dll hash first for launchers that read it from this script.
# The launcher's Direct3D 12 menu offers only the versions marked on their first line: "# tested in game: PASS",
# "# experimental:" (listed after the tested ones) or "# preview:" (one at most, needs Windows Developer Mode).
switch ($Version) {
    '1.614.1' {
        # tested in game: PASS (the Windows 10 runtime since the start, d3d12/README.md; control of #3330's A/B)
        $core = '8A23D826B25B4329522FF451CB52B7F2B34D7F2913CFEB878371CE8BD765FE2D'
        $package = '9880AA91602DD51DD6CF7911A2BCA7A2323513B15338573CDE014B3356EEAFF2'
    }
    '1.621.0' {
        # experimental: present_gap FAIL on RTX 3090 (#3330); no fps gain on RTX 4070 Laptop
        $core = '156098A8827828F378FC62D1A148B44CD062429E7DEC14F109540F7B5B2048DF'
        $package = '560FB6B1904812529FB505A71840674EC1F34BBE48FBA47729170370CDAF0141'
    }
    '1.620.2' {
        # tested in game: PASS (RTX 3090, driver 621.40, 300 s in the world: 0 device lost, 0 crash; enlighted, 2026-12-04)
        # Hashes checked by enlighted against nuget.org's catalog (SHA-512 = packageHash, Microsoft signature) on 2026-12-04.
        $core = '70A6D47D335B4A15180544C01A35B84474522A369DC582D85FE057313A3AEAA0'
        $package = '70489669C2BBEAF318B62D72B0AC3E753D521387BFC848C9763791C4E920BFCC'
    }
    '1.722.1-preview' {
        # preview: needs Windows Developer Mode; hashes checked by enlighted against nuget.org's catalog on 2026-12-04
        # In game: PASS on RTX 3090, driver 621.40, 300 s in the world, 0 device lost, 0 crash (enlighted, 2026-12-04)
        $core = 'D8F34ED4BFEBE26F2DF1680E88AD95E25AAC43F79152EDB0E7F263D8F0E89EED'
        $package = 'FB20DCBE0FE51E489B0C3985FD8F7E4010E493153BBD99725C466A4B4932DA16'
    }
    default { throw "Unsupported Agility SDK version '$Version'. Choose 1.614.1, 1.620.2, 1.621.0 or 1.722.1-preview." }
}
$dir = if ($To) { $To } else { Join-Path (Resolve-Path (Join-Path $PSScriptRoot '..')).Path 'target\diag\D3D12' }
$url = "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/$Version/microsoft.direct3d.d3d12.$Version.nupkg"

$target = Join-Path $dir 'D3D12Core.dll'
if ((Test-Path $target) -and (Get-FileHash $target -Algorithm SHA256).Hash -eq $core) {
    Write-Host "Microsoft's Direct3D 12 runtime $Version is already in $dir"
    exit 0
}
Write-Host "Microsoft's Direct3D 12 runtime $Version (the Agility SDK), from nuget.org:"
New-Item -ItemType Directory -Force $dir | Out-Null
# Each run verifies and publishes its own staged files.
$nonce = [guid]::NewGuid().ToString('N')
$part = Join-Path $dir "microsoft.direct3d.d3d12.$Version.$nonce.nupkg.part"
$dll = "$target.$nonce.part"
$license = Join-Path $dir 'microsoft-d3d12-license.txt'
$licensePart = "$license.$nonce.part"
try {
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe --location --fail --silent --show-error --progress-bar --output $part $url
        if ($LASTEXITCODE -ne 0) { throw "could not get $url" }
    } else {
        Invoke-WebRequest -Uri $url -OutFile $part -UseBasicParsing
    }
    $hash = (Get-FileHash $part -Algorithm SHA256).Hash
    if ($hash -ne $package) { throw "unexpected SHA-256 for Agility SDK ${Version}: $hash; package was not kept" }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($part)
    try {
        $entry = $zip.Entries | Where-Object FullName -eq 'build/native/bin/x64/D3D12Core.dll'
        if (-not $entry) { throw 'the package has no build/native/bin/x64/D3D12Core.dll' }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dll)
        $lic = $zip.Entries | Where-Object FullName -eq 'LICENSE.txt'
        if ($lic) { [IO.Compression.ZipFileExtensions]::ExtractToFile($lic, $licensePart) }
    } finally { $zip.Dispose() }
    $hash = (Get-FileHash $dll -Algorithm SHA256).Hash
    if ($hash -ne $core) { throw "unexpected SHA-256 for D3D12Core.dll from Agility SDK ${Version}: $hash; DLL was not kept" }
    $sig = Get-AuthenticodeSignature $dll
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notlike 'CN=Microsoft Corporation,*') {
        throw "D3D12Core.dll is not validly signed by Microsoft ($($sig.Status)); not kept"
    }
    if ($lic) { Move-Item -LiteralPath $licensePart -Destination $license -Force }
    Move-Item -LiteralPath $dll -Destination $target -Force
} finally {
    Remove-Item -LiteralPath $part, $dll, $licensePart -Force -ErrorAction SilentlyContinue
}
Write-Host ('  D3D12Core.dll  {0:N1} MB, signed by Microsoft' -f ((Get-Item $target).Length / 1MB))
Write-Host "  in $dir (licence: microsoft-d3d12-license.txt beside it)"

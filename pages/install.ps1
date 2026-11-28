$ErrorActionPreference = 'Stop'

$BaseUrl = if ($env:FUGU_BASE_URL) { $env:FUGU_BASE_URL } else { '__BASE_URL__' }
$Version = '__VERSION__'
$InstallDir = if ($env:FUGU_INSTALL_DIR) { $env:FUGU_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'fugu' }

$Arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
if ($Arch -ne 'X64') {
    throw "Unsupported Windows architecture '$Arch'. Prebuilt Windows binaries target x86_64; build from source with cargo instead."
}

$Target = 'x86_64-pc-windows-msvc'
$Archive = "fugu-v$Version-$Target.zip"
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("fugu-install-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
    $ArchivePath = Join-Path $TmpDir $Archive
    $SumsPath = Join-Path $TmpDir 'SHA256SUMS.txt'

    Write-Host "Downloading $Archive..."
    Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/releases/$Archive" -OutFile $ArchivePath
    Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/releases/SHA256SUMS.txt" -OutFile $SumsPath

    $Expected = $null
    foreach ($Line in (Get-Content -Path $SumsPath)) {
        $Parts = ($Line.Trim() -split '\s+')
        if ($Parts.Count -ge 2 -and ($Parts[1] -eq $Archive -or $Parts[1] -eq "*$Archive")) {
            $Expected = $Parts[0].ToLowerInvariant()
            break
        }
    }
    if (-not $Expected) {
        throw "$Archive not listed in SHA256SUMS.txt"
    }

    $Actual = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Actual -ne $Expected) {
        throw "SHA-256 mismatch for $Archive (expected $Expected, got $Actual)"
    }

    $ExtractDir = Join-Path $TmpDir 'extract'
    Expand-Archive -Path $ArchivePath -DestinationPath $ExtractDir -Force

    $PkgDir = Join-Path $ExtractDir "fugu-v$Version-$Target"
    if (-not (Test-Path (Join-Path $PkgDir 'fugu.exe'))) {
        throw "Unexpected archive layout in $Archive"
    }

    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    Copy-Item -Path (Join-Path $PkgDir 'fugu.exe') -Destination (Join-Path $InstallDir 'fugu.exe') -Force

    if (Test-Path (Join-Path $PkgDir 'atoms')) {
        $AtomsDest = Join-Path $InstallDir 'atoms'
        if (Test-Path $AtomsDest) {
            Remove-Item -Path $AtomsDest -Recurse -Force
        }
        Copy-Item -Path (Join-Path $PkgDir 'atoms') -Destination $AtomsDest -Recurse -Force
    }

    Write-Host "Installed fugu.exe to $InstallDir\fugu.exe"

    $UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $Entries = if ($UserPath) { $UserPath -split ';' | Where-Object { $_ -ne '' } } else { @() }
    $AlreadyOnPath = $Entries | Where-Object { $_.TrimEnd('\') -ieq $InstallDir.TrimEnd('\') }
    if (-not $AlreadyOnPath) {
        $NewUserPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
        [Environment]::SetEnvironmentVariable('Path', $NewUserPath, 'User')
        $env:Path = "$env:Path;$InstallDir"
        Write-Host "Added $InstallDir to your user PATH. Open a new terminal if fugu is not recognized."
    }

    & (Join-Path $InstallDir 'fugu.exe') --version
    & (Join-Path $InstallDir 'fugu.exe') atom list | Out-Null
}
finally {
    if (Test-Path $TmpDir) {
        Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

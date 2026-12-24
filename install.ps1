# Ocak installer for Windows x86_64.
#
#   irm https://raw.githubusercontent.com/Mechres/ocak/master/install.ps1 | iex
#
# Downloads the latest release (or $env:OCAK_VERSION, e.g. v0.14.0), checks it against the release's SHA256SUMS.txt,
# installs ocak.exe and ocakd.exe into $env:OCAK_INSTALL_DIR (default %LOCALAPPDATA%\Programs\Ocak) and adds that
# folder to the user PATH. Works in Windows PowerShell 5.1 and PowerShell 7.

function Install-Ocak {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'  # the progress bar makes Invoke-WebRequest very slow in PowerShell 5.1
    $repo = 'Mechres/ocak'

    # $IsWindows only exists in PowerShell 6+; Windows PowerShell 5.1 runs on Windows only.
    $onWindows = ($PSVersionTable.PSEdition -eq 'Desktop') -or $IsWindows
    if (-not $onWindows) {
        throw 'This script installs the Windows build. On Linux use: curl -fsSL https://raw.githubusercontent.com/Mechres/ocak/master/install.sh | sh'
    }
    if ($onWindows -and -not [Environment]::Is64BitOperatingSystem) {
        throw 'Prebuilt binaries are x86_64 only; build from source (see README).'
    }
    if ($PSVersionTable.PSEdition -eq 'Desktop') {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    }

    $version = $env:OCAK_VERSION
    if (-not $version) {
        $release = Invoke-RestMethod -UseBasicParsing -Headers @{ 'User-Agent' = 'ocak-installer' } "https://api.github.com/repos/$repo/releases/latest"
        $version = $release.tag_name
        if (-not $version) { throw 'Could not find the latest release; set $env:OCAK_VERSION = "vX.Y.Z".' }
    }
    if (-not $version.StartsWith('v')) { $version = "v$version" }

    $installDir = $env:OCAK_INSTALL_DIR
    if (-not $installDir) { $installDir = Join-Path $env:LOCALAPPDATA 'Programs\Ocak' }

    $asset = "ocak-$version-x86_64-windows.zip"
    $base = "https://github.com/$repo/releases/download/$version"
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("ocak-install-" + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        Write-Host "Downloading Ocak $version..."
        $zip = Join-Path $tmp $asset
        $sums = Join-Path $tmp 'SHA256SUMS.txt'
        Invoke-WebRequest -UseBasicParsing -Uri "$base/$asset" -OutFile $zip
        Invoke-WebRequest -UseBasicParsing -Uri "$base/SHA256SUMS.txt" -OutFile $sums

        $want = $null
        foreach ($line in Get-Content $sums) {
            $parts = $line.Trim() -split '\s+', 2
            if ($parts.Count -eq 2 -and $parts[1].TrimStart('*') -eq $asset) { $want = $parts[0].ToLowerInvariant() }
        }
        if (-not $want) { throw "$asset is not listed in SHA256SUMS.txt" }
        $got = (Get-FileHash -Algorithm SHA256 -Path $zip).Hash.ToLowerInvariant()
        if ($want -ne $got) { throw "Checksum mismatch for $asset (expected $want, got $got)" }

        $x = Join-Path $tmp 'x'
        Expand-Archive -Path $zip -DestinationPath $x -Force
        New-Item -ItemType Directory -Force -Path $installDir | Out-Null
        foreach ($exe in 'ocak.exe', 'ocakd.exe') {
            $src = Join-Path $x $exe
            if (-not (Test-Path $src)) { throw "$exe is missing from $asset" }
            try {
                Copy-Item -Path $src -Destination (Join-Path $installDir $exe) -Force
            } catch {
                throw "Could not replace $exe in $installDir (is ocakd still running? stop it and run the installer again): $($_.Exception.Message)"
            }
        }
    } finally {
        Remove-Item -Recurse -Force -Path $tmp -ErrorAction SilentlyContinue
    }
    Write-Host "Installed ocak.exe and ocakd.exe $version to $installDir"

    if ($onWindows) {
        # Edit the registry value directly: [Environment]::SetEnvironmentVariable would expand %VARS% already in it.
        $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
        try {
            $userPath = [string]$key.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            $entries = @($userPath -split ';' | Where-Object { $_ })
            if ($entries -notcontains $installDir) {
                $key.SetValue('Path', (($entries + $installDir) -join ';'), [Microsoft.Win32.RegistryValueKind]::ExpandString)
                # Setting any user variable through .NET broadcasts WM_SETTINGCHANGE, so new terminals see the new PATH.
                [Environment]::SetEnvironmentVariable('OCAK_INSTALLER_REFRESH', '1', 'User')
                [Environment]::SetEnvironmentVariable('OCAK_INSTALLER_REFRESH', $null, 'User')
                Write-Host "Added $installDir to your user PATH (open a new terminal to use it)."
            }
        } finally {
            $key.Close()
        }
        if (($env:Path -split ';') -notcontains $installDir) { $env:Path = "$env:Path;$installDir" }

        # Ocak's GPU backend needs a Vulkan driver; vulkan-1.dll comes with current AMD, NVIDIA and Intel drivers.
        if (-not (Test-Path (Join-Path $env:SystemRoot 'System32\vulkan-1.dll'))) {
            Write-Warning 'vulkan-1.dll was not found: update your GPU driver for Vulkan support (until then only --backend cpu works).'
        }
    }

    Write-Host ''
    Write-Host 'Next steps:'
    Write-Host '  ocak hw                              # check that your GPU is found'
    Write-Host '  ocak pull unsloth/Qwen3-4B-GGUF      # download a model into %USERPROFILE%\models'
    Write-Host '  ocak chat Qwen3-4B                   # chat in the terminal'
    Write-Host '  ocakd --max-ctx 32768                # start the server (web UI at http://127.0.0.1:8090/ui)'
    # `ocak connect` arrived after v0.14.0: only suggest it when the installed build has it.
    # (Windows PowerShell 5.1 turns a native command's stderr into an error record, fatal under 'Stop'.)
    $hasConnect = $false
    $eap = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'SilentlyContinue'
        & (Join-Path $installDir 'ocak.exe') connect --help 2>&1 | Out-Null
        $hasConnect = ($LASTEXITCODE -eq 0)
    } catch {
    } finally {
        $ErrorActionPreference = $eap
        $global:LASTEXITCODE = 0
    }
    if ($hasConnect) {
        Write-Host '  ocak connect claude                  # use it from Claude Code (also: opencode, pi)'
    }
}

Install-Ocak

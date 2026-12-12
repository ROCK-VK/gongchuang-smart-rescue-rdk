# Build script for LocalizationConsole using PyInstaller

param([switch]$NonInteractiveBuild)

$ErrorActionPreference = "Stop"

$AppDir = $PSScriptRoot
$ProjectRoot = (Get-Item $AppDir).Parent.FullName

$RunningLocalizationProcesses = @(Get-Process -Name "LocalizationConsole" -ErrorAction SilentlyContinue)
while ($RunningLocalizationProcesses.Count -gt 0) {
    $ProcessList = ($RunningLocalizationProcesses | ForEach-Object { "PID $($_.Id)" }) -join ", "
    if ($NonInteractiveBuild) {
        throw "LocalizationConsole is still running ($ProcessList). Close it before building."
    }
    Add-Type -AssemblyName System.Windows.Forms
    $PromptText = "LocalizationConsole is still running ($ProcessList).`n`nClose the EXE window, then click Retry to build the new release. Click Cancel to leave the current release untouched."
    $Choice = [System.Windows.Forms.MessageBox]::Show(
        $PromptText,
        "LocalizationConsole build",
        [System.Windows.Forms.MessageBoxButtons]::RetryCancel,
        [System.Windows.Forms.MessageBoxIcon]::Warning
    )
    if ($Choice -eq [System.Windows.Forms.DialogResult]::Cancel) {
        throw "Build cancelled by user; the existing release was left untouched."
    }
    $RunningLocalizationProcesses = @(Get-Process -Name "LocalizationConsole" -ErrorAction SilentlyContinue)
}

# Resolve virtual environment python
$VenvPython = Join-Path $ProjectRoot "rdk_x5_vision\pc_client\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    $VenvPython = "python.exe"
}

Write-Host "Using Python: $VenvPython"

# Clean only this release's generated output. Keep versioned packages under dist/ intact.
$DistDir = Join-Path $AppDir "dist"
$BuildDir = Join-Path $AppDir "build"
$OutAppDir = Join-Path $DistDir "LocalizationConsole"
$OutBuildDir = Join-Path $BuildDir "LocalizationConsole"

foreach ($TargetPath in @($OutAppDir, $OutBuildDir)) {
    if (Test-Path -LiteralPath $TargetPath) {
        $ResolvedTarget = (Resolve-Path -LiteralPath $TargetPath).Path
        $ResolvedApp = (Resolve-Path -LiteralPath $AppDir).Path.TrimEnd('\') + '\'
        if (-not $ResolvedTarget.StartsWith($ResolvedApp, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to remove a build target outside the project: $ResolvedTarget"
        }
        Remove-Item -LiteralPath $ResolvedTarget -Recurse -Force
    }
}

Write-Host "Starting PyInstaller build for LocalizationConsole ..."

$IconPath = Join-Path $AppDir "app_icon.ico"
$PyInstallerArgs = @(
    "-m", "PyInstaller",
    "--noconfirm",
    "--clean",
    "--onedir",
    "--windowed",
    "--name", "LocalizationConsole",
    "--distpath", $DistDir,
    "--workpath", $BuildDir,
    "--paths", $AppDir,
    "--icon", $IconPath,
    "--add-data", "$IconPath;.",
    "--hidden-import", "state_debugger",
    "--exclude-module", "setuptools",
    "--exclude-module", "pkg_resources",
    "--exclude-module", "pip",
    "--exclude-module", "distutils",
    (Join-Path $AppDir "main.py")
)

& $VenvPython $PyInstallerArgs
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}

# state_debugger is imported by control_panel as a top-level local module.
# Fail the build instead of publishing an EXE if PyInstaller could not resolve it.
$WarnFile = Join-Path $BuildDir "LocalizationConsole\warn-LocalizationConsole.txt"
if ((Test-Path $WarnFile) -and
    (Select-String -LiteralPath $WarnFile -SimpleMatch "invalid module named state_debugger" -Quiet)) {
    throw "PyInstaller did not include state_debugger; refusing to publish the broken EXE. See $WarnFile"
}

# Post-build adjustments to prevent DLL conflicts
$OutAppDir = Join-Path $DistDir "LocalizationConsole"
$InternalDir = Join-Path $OutAppDir "_internal"

if (Test-Path $InternalDir) {
    # Qt6Core.dll imports the unversioned ICU API (for example, ucnv_open).
    # The bundled ICU 78 DLL exports version-suffixed symbols (ucnv_open_78), so
    # bundling it shadows Windows' compatible ICU and makes importing QtCore
    # fail with ERROR_PROC_NOT_FOUND. Keep ICU out of the app bundle.
    $BundledIcu = Get-ChildItem -LiteralPath $OutAppDir -Recurse -File |
        Where-Object { $_.Name -match '^icu.*\.dll$' }
    foreach ($IcuFile in $BundledIcu) {
        Remove-Item -LiteralPath $IcuFile.FullName -Force
        Write-Host "Removed incompatible bundled ICU DLL: $($IcuFile.FullName)"
    }

    # Ensure libexpat.dll matches conda environment
    $CondaExpat = Join-Path $ProjectRoot "rdk_x5_vision\.conda-train\Library\bin\libexpat.dll"
    if (Test-Path $CondaExpat) {
        Copy-Item -Force $CondaExpat (Join-Path $InternalDir "libexpat.dll")
        Write-Host "Ensured matching libexpat.dll from .conda-train."
    }
}

$ExePath = Join-Path $OutAppDir "LocalizationConsole.exe"
if (Test-Path $ExePath) {
    Write-Host "Running offline EXE startup smoke test..." -ForegroundColor Cyan
    $PreviousQtPlatform = $env:QT_QPA_PLATFORM
    $PreviousSmokeFlag = $env:LOCALIZATION_CONSOLE_STARTUP_SMOKE
    $PreviousSmokeLog = $env:LOCALIZATION_CONSOLE_STARTUP_SMOKE_LOG
    $SmokeLog = Join-Path $env:TEMP ("LocalizationConsole-startup-" + [guid]::NewGuid().ToString("N") + ".log")
    try {
        $env:QT_QPA_PLATFORM = "offscreen"
        $env:LOCALIZATION_CONSOLE_STARTUP_SMOKE = "1"
        $env:LOCALIZATION_CONSOLE_STARTUP_SMOKE_LOG = $SmokeLog
        $SmokeProcess = Start-Process -FilePath $ExePath -PassThru -WindowStyle Hidden
        if (-not $SmokeProcess.WaitForExit(15000)) {
            $SmokeProcess.Kill()
            $SmokeProcess.WaitForExit()
            throw "LocalizationConsole startup smoke test timed out after 15 seconds."
        }
        if ($SmokeProcess.ExitCode -ne 0) {
            $Detail = if (Test-Path -LiteralPath $SmokeLog) { Get-Content -LiteralPath $SmokeLog -Raw } else { "No startup traceback was written." }
            throw "LocalizationConsole startup smoke test failed with exit code $($SmokeProcess.ExitCode).`n$Detail"
        }
        Write-Host "Offline EXE startup smoke test passed." -ForegroundColor Green
    } finally {
        if ($null -eq $PreviousQtPlatform) { Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue } else { $env:QT_QPA_PLATFORM = $PreviousQtPlatform }
        if ($null -eq $PreviousSmokeFlag) { Remove-Item Env:LOCALIZATION_CONSOLE_STARTUP_SMOKE -ErrorAction SilentlyContinue } else { $env:LOCALIZATION_CONSOLE_STARTUP_SMOKE = $PreviousSmokeFlag }
        if ($null -eq $PreviousSmokeLog) { Remove-Item Env:LOCALIZATION_CONSOLE_STARTUP_SMOKE_LOG -ErrorAction SilentlyContinue } else { $env:LOCALIZATION_CONSOLE_STARTUP_SMOKE_LOG = $PreviousSmokeLog }
    }

    # PyInstaller leaves a runnable copy in the work directory. Keep the
    # published executable as the only launch target after a successful build.
    $WorkExe = Join-Path $OutBuildDir "LocalizationConsole.exe"
    if (Test-Path -LiteralPath $WorkExe -PathType Leaf) {
        Remove-Item -LiteralPath $WorkExe -Force
    }

    Write-Host "Build Succeeded!"
    Write-Host "Executable generated at: $ExePath"

    # Create shortcut at project root
    # Build the Chinese suffix from code points to avoid Windows PowerShell
    # source-encoding corruption in the .lnk filename.
    $ShortcutSuffix = -join ([char[]](0x5FEB, 0x6377, 0x65B9, 0x5F0F))
    $ShortcutPath = Join-Path $ProjectRoot ("LocalizationConsole.exe - " + $ShortcutSuffix + ".lnk")
    $WshShell = New-Object -ComObject WScript.Shell
    $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
    $Shortcut.TargetPath = $ExePath
    $Shortcut.WorkingDirectory = $OutAppDir
    $Shortcut.IconLocation = "$ExePath,0"
    $Shortcut.Save()
    Write-Host "Shortcut created with icon at: $ShortcutPath"
} else {
    Write-Error "Build failed: $ExePath not found."
}

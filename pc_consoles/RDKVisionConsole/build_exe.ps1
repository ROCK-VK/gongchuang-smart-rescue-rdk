param(
    [string]$VenvPython = "",
    [string]$BuildName = "RDKVisionConsole"
)

$ErrorActionPreference = "Stop"
$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $AppDir

if (Get-Process -Name $BuildName -ErrorAction SilentlyContinue) {
    throw "$BuildName is running. Close its window before rebuilding so the published files are not overwritten while in use."
}

if (-not $VenvPython) {
    $WorkspaceDir = Split-Path -Parent $AppDir
    $VenvPython = Join-Path $WorkspaceDir "rdk_x5_vision\pc_client\.venv\Scripts\python.exe"
}

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment python not found at: $VenvPython"
}

Write-Host "Using Python: $VenvPython" -ForegroundColor Green
Write-Host "Starting PyInstaller build for $BuildName ..." -ForegroundColor Cyan

$DistDir = Join-Path $AppDir "dist"
$BuildDir = Join-Path $AppDir "build"
$IconPath = Join-Path $AppDir "app_icon.ico"

& $VenvPython -m PyInstaller --noconfirm --clean --windowed --onedir `
    --distpath $DistDir `
    --workpath $BuildDir `
    --name $BuildName `
    --paths $AppDir `
    --icon $IconPath `
    --add-data "$IconPath;." `
    --hidden-import websocket `
    --hidden-import cv2 `
    --hidden-import numpy `
    --hidden-import PySide6.QtCore `
    --hidden-import PySide6.QtGui `
    --hidden-import PySide6.QtWidgets `
    --exclude-module setuptools `
    --exclude-module pkg_resources `
    --exclude-module pip `
    --exclude-module distutils `
    --exclude-module torch `
    --exclude-module torchvision `
    --exclude-module ultralytics `
    (Join-Path $AppDir "main.py")

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}

$BundledInternal = Join-Path $DistDir "$BuildName\_internal"

# Remove any conflicting external ICU DLLs picked up from PATH
foreach ($Name in @("icuuc.dll", "icudt78.dll", "icuin.dll")) {
    $ConflictingIcu = Join-Path $BundledInternal $Name
    if (Test-Path -LiteralPath $ConflictingIcu) {
        Remove-Item -LiteralPath $ConflictingIcu -Force
        Write-Host "Removed conflicting $Name from bundle." -ForegroundColor Yellow
    }
}

# If libexpat.dll was copied from wrong path, ensure it matches .conda-train Python DLLs
$CorrectExpat = Join-Path (Split-Path -Parent $AppDir) "rdk_x5_vision\.conda-train\Library\bin\libexpat.dll"
$TargetExpat = Join-Path $BundledInternal "libexpat.dll"
if (Test-Path -LiteralPath $TargetExpat) {
    if (Test-Path -LiteralPath $CorrectExpat) {
        Copy-Item -LiteralPath $CorrectExpat -Destination $TargetExpat -Force
        Write-Host "Ensured matching libexpat.dll from .conda-train." -ForegroundColor Green
    }
}

$ExePath = Join-Path $DistDir "$BuildName\$BuildName.exe"
if (Test-Path $ExePath) {
    Write-Host "Running offline EXE startup smoke test..." -ForegroundColor Cyan
    $PreviousQtPlatform = $env:QT_QPA_PLATFORM
    $PreviousOfflineStart = $env:RDK_VISION_OFFLINE_START
    $PreviousSmokeFlag = $env:RDK_VISION_STARTUP_SMOKE
    $PreviousSmokeLog = $env:RDK_VISION_STARTUP_SMOKE_LOG
    $SmokeLog = Join-Path $env:TEMP ("RDKVisionConsole-startup-" + [guid]::NewGuid().ToString("N") + ".log")
    try {
        $env:QT_QPA_PLATFORM = "offscreen"
        $env:RDK_VISION_OFFLINE_START = "1"
        $env:RDK_VISION_STARTUP_SMOKE = "1"
        $env:RDK_VISION_STARTUP_SMOKE_LOG = $SmokeLog
        $SmokeProcess = Start-Process -FilePath $ExePath -PassThru -WindowStyle Hidden
        if (-not $SmokeProcess.WaitForExit(15000)) {
            $SmokeProcess.Kill()
            $SmokeProcess.WaitForExit()
            throw "RDKVisionConsole startup smoke test timed out after 15 seconds."
        }
        if ($SmokeProcess.ExitCode -ne 0) {
            $Detail = if (Test-Path -LiteralPath $SmokeLog) { Get-Content -LiteralPath $SmokeLog -Raw } else { "No startup traceback was written." }
            throw "RDKVisionConsole startup smoke test failed with exit code $($SmokeProcess.ExitCode).`n$Detail"
        }
        Write-Host "Offline EXE startup smoke test passed." -ForegroundColor Green
    } finally {
        if ($null -eq $PreviousQtPlatform) { Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue } else { $env:QT_QPA_PLATFORM = $PreviousQtPlatform }
        if ($null -eq $PreviousOfflineStart) { Remove-Item Env:RDK_VISION_OFFLINE_START -ErrorAction SilentlyContinue } else { $env:RDK_VISION_OFFLINE_START = $PreviousOfflineStart }
        if ($null -eq $PreviousSmokeFlag) { Remove-Item Env:RDK_VISION_STARTUP_SMOKE -ErrorAction SilentlyContinue } else { $env:RDK_VISION_STARTUP_SMOKE = $PreviousSmokeFlag }
        if ($null -eq $PreviousSmokeLog) { Remove-Item Env:RDK_VISION_STARTUP_SMOKE_LOG -ErrorAction SilentlyContinue } else { $env:RDK_VISION_STARTUP_SMOKE_LOG = $PreviousSmokeLog }
    }

    Write-Host "Build Succeeded!" -ForegroundColor Green
    Write-Host "Executable generated at: $ExePath" -ForegroundColor Green

    # Create / update root shortcut
    $ProjectRoot = Split-Path -Parent $AppDir
    $ShortcutSuffix = -join ([char[]](0x5FEB, 0x6377, 0x65B9, 0x5F0F))
    $ShortcutPath = Join-Path $ProjectRoot ("{0}.exe - {1}.lnk" -f $BuildName, $ShortcutSuffix)
    $WshShell = New-Object -ComObject WScript.Shell
    $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
    $Shortcut.TargetPath = $ExePath
    $Shortcut.WorkingDirectory = Split-Path $ExePath -Parent
    $Shortcut.IconLocation = "$ExePath,0"
    $Shortcut.Save()
    Write-Host "Shortcut created with icon at: $ShortcutPath" -ForegroundColor Green
} else {
    throw "Executable was not found at expected path: $ExePath"
}

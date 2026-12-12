param(
    [string]$RdkIp = ""
)

$ErrorActionPreference = "Stop"
$ServerDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$SettingsPath = Join-Path $env:APPDATA "RDKVisionConsole\settings.json"

if ([string]::IsNullOrWhiteSpace($RdkIp) -and (Test-Path $SettingsPath)) {
    try {
        $RdkIp = (Get-Content -Raw -LiteralPath $SettingsPath | ConvertFrom-Json).last_rdk_ip
    } catch {
        $RdkIp = ""
    }
}
if ([string]::IsNullOrWhiteSpace($RdkIp)) {
    $RdkIp = Read-Host "输入 RDK 当前 Wi-Fi IP"
}
if ([string]::IsNullOrWhiteSpace($RdkIp)) { throw "RDK IP is required." }

$SshExe = Join-Path $env:WINDIR "System32\OpenSSH\ssh.exe"
$ScpExe = Join-Path $env:WINDIR "System32\OpenSSH\scp.exe"
if (-not (Test-Path $SshExe) -or -not (Test-Path $ScpExe)) {
    throw "Windows OpenSSH Client is required (ssh.exe/scp.exe)."
}
$Remote = "root@$RdkIp"
$Target = "/userdata/rdk_vision_console"
$SshOptions = @("-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=8")

& $SshExe @SshOptions $Remote "mkdir -p $Target"
if ($LASTEXITCODE -ne 0) { throw "Cannot SSH to $RdkIp. Check the IP and board Wi-Fi." }

& $ScpExe -r @SshOptions $ServerDir "${Remote}:$Target/"
if ($LASTEXITCODE -ne 0) { throw "Could not copy the RDK server files." }

$InstallCommand = "set -e; systemctl stop rdk-vision-console.service 2>/dev/null || true; rm -f $Target/rdk_server/mediamtx.yml $Target/rdk_server/install_mediamtx.sh $Target/rdk_server/image_bgr_bridge.py $Target/rdk_server/bin/mediamtx; rmdir $Target/rdk_server/bin 2>/dev/null || true; rm -rf $Target/rdk_server/__pycache__; install -m 0644 $Target/rdk_server/rdk-vision-console.service /etc/systemd/system/rdk-vision-console.service; systemctl daemon-reload; systemctl enable rdk-vision-console.service; systemctl start rdk-vision-console.service; systemctl is-active rdk-vision-console.service"
& $SshExe @SshOptions $Remote $InstallCommand
if ($LASTEXITCODE -ne 0) { throw "Could not enable/start rdk-vision-console.service." }

Write-Host "RDK service deployed. API: http://${RdkIp}:8765."
Write-Host "Source package: $ServerDir"

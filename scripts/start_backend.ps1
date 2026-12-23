param(
    [string]$RuntimeHome = "",
    [int]$Port = 0,
    [int]$TimeoutSeconds = 120
)

# Starts the backend detached in the background, logs to $RuntimeHome\logs, waits for /health.
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $RuntimeHome) {
    if ($env:HIKASHA_HOME) { $RuntimeHome = $env:HIKASHA_HOME } else { $RuntimeHome = Join-Path $env:USERPROFILE "HikashaAI" }
}
$RuntimeHome = [System.IO.Path]::GetFullPath($RuntimeHome)
$Py = Join-Path $RuntimeHome "venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "Backend virtual environment not found at $Py. Run scripts\setup.ps1 first." }
$LogDir = Join-Path $RuntimeHome "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$env:HIKASHA_HOME = $RuntimeHome
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = $ProjectRoot
if ($Port -gt 0) { $env:HIKASHA_PORT = "$Port" }
$HttpPort = if ($Port -gt 0) { $Port } elseif ($env:HIKASHA_PORT) { [int]$env:HIKASHA_PORT } else { 8765 }

# Stop an older managed instance first (graceful /api/shutdown, then fallbacks).
& (Join-Path $PSScriptRoot "stop_backend.ps1") -Port $HttpPort -Quiet

# Never start a second backend on a busy port: it would fail to bind while the
# health poll happily reports the stale instance as "ready".
$freeDeadline = (Get-Date).AddSeconds(10)
while ((Get-Date) -lt $freeDeadline -and (Get-NetTCPConnection -LocalPort $HttpPort -State Listen -ErrorAction SilentlyContinue)) {
    Start-Sleep -Milliseconds 400
}
$busy = Get-NetTCPConnection -LocalPort $HttpPort -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($busy) {
    throw "Port $HttpPort is still in use by pid $($busy.OwningProcess) after stop. Refusing to start a second backend; stop that process or call POST http://127.0.0.1:$HttpPort/api/shutdown first."
}

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$p = Start-Process -FilePath $Py -ArgumentList "-m", "backend" -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput (Join-Path $LogDir "backend_stdout.log") `
    -RedirectStandardError (Join-Path $LogDir "backend_stderr.log") `
    -PassThru -WindowStyle Hidden
Write-Host "Launched backend launcher pid=$($p.Id); waiting for http://127.0.0.1:$HttpPort/health ..."

$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 2
    $p.Refresh()
    if ($p.HasExited) {
        throw "Backend launcher exited early (exit code $($p.ExitCode)). Check $LogDir\backend.log and $LogDir\backend_stderr.log."
    }
    try {
        $h = Invoke-RestMethod "http://127.0.0.1:$HttpPort/health" -TimeoutSec 3
        if ($h.ready) {
            Write-Host "Backend ready in $([math]::Round($sw.Elapsed.TotalSeconds, 1))s. WebSocket: ws://127.0.0.1:$HttpPort/ws/chat"
            exit 0
        }
    } catch { }
}
throw "Backend did not become ready within $TimeoutSeconds s. See $LogDir\backend.log"

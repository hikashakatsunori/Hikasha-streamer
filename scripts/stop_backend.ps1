param(
    [switch]$Quiet,
    [int]$Port = 0
)

# Stops the managed backend launcher/child and the llama-server it owns.
#
# 1) Ask the running backend to shut down gracefully via POST /api/shutdown.
#    This runs lifespan shutdown (stops llama-server, flushes embeddings,
#    closes SQLite) and works even when this shell cannot inspect/kill the
#    backend processes (for example when the backend was started elevated,
#    where Win32_Process.CommandLine is empty and Stop-Process is denied).
# 2) Wait for the backend port to close.
# 3) Fallback best-effort: kill matching managed processes and/or the owners
#    of the dedicated backend port + their child llama-server.
$ErrorActionPreference = "SilentlyContinue"
if ($Port -le 0) {
    if ($env:HIKASHA_PORT) {
        try { $Port = [int]$env:HIKASHA_PORT } catch { $Port = 8765 }
    } else {
        $Port = 8765
    }
}
$LlmPort = 8080
if ($env:LLM_PORT) {
    try { $LlmPort = [int]$env:LLM_PORT } catch { }
}

function Test-PortOpen([int]$p) {
    $c = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
    return [bool]$c
}

function Wait-PortClosed([int]$p, [int]$timeoutSec) {
    $deadline = (Get-Date).AddSeconds($timeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (-not (Test-PortOpen $p)) { return $true }
        Start-Sleep -Milliseconds 400
    }
    return (-not (Test-PortOpen $p))
}

$llmWasOpen = Test-PortOpen $LlmPort
$backendOwner = $null
if (Test-PortOpen $Port) {
    $c0 = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c0) { $backendOwner = $c0.OwningProcess }
}

# 1) Graceful API shutdown (primary path).
if (Test-PortOpen $Port) {
    try {
        $req = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$Port/api/shutdown")
        $req.Method = "POST"
        $req.Timeout = 5000
        $req.ReadWriteTimeout = 5000
        $req.ContentLength = 0
        $resp = $req.GetResponse()
        $resp.Close()
        if (-not $Quiet) { Write-Host "Asked backend on port $Port to shut down gracefully." }
    } catch { }
    [void](Wait-PortClosed $Port 20)
}

# 2) Best-effort kill of managed processes whose command line is visible.
$procs = Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -match 'python' -and $_.CommandLine -match '\-m\s+backend') -or
    ($_.Name -match 'llama-server' -and $_.CommandLine -match 'hika-brain|Qwen3\.5-4B|qwen-3\.5-4b')
}
foreach ($proc in $procs) {
    if (-not $Quiet) { Write-Host "Stopping pid=$($proc.ProcessId) $($proc.Name)" }
    Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
}

# 3) Fallback: port owners + child llama-server (only if the port is still open).
if (Test-PortOpen $Port) {
    $all = Get-CimInstance Win32_Process
    $owners = @()
    $c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($c) {
        foreach ($o in ($c | Select-Object -ExpandProperty OwningProcess)) {
            $owners += $o
            $owners += ($all | Where-Object { $_.ParentProcessId -eq $o -and $_.Name -match 'llama-server|python' } | Select-Object -ExpandProperty ProcessId)
        }
    }
    $targets = $owners | Where-Object { $_ } | Sort-Object -Unique
    foreach ($t in $targets) {
        if (-not $Quiet) { Write-Host "Stopping port owner pid=$t" }
        Stop-Process -Id $t -Force -ErrorAction SilentlyContinue
    }
    [void](Wait-PortClosed $Port 8)
}

# Wait briefly for the llama-server port to release too.
if ($llmWasOpen) {
    [void](Wait-PortClosed $LlmPort 5)
}

# The listening port closes just before uvicorn's lifespan finishes writing
# SQLite/checkpointing; give the backend process a moment to fully exit so
# callers can safely touch runtime files right after this script returns.
if ($backendOwner) {
    $exitDeadline = (Get-Date).AddSeconds(10)
    while ((Get-Date) -lt $exitDeadline -and (Get-Process -Id $backendOwner -ErrorAction SilentlyContinue)) {
        Start-Sleep -Milliseconds 250
    }
}

if (-not (Test-PortOpen $Port)) {
    if (-not $Quiet) { Write-Host "Backend stopped (port $Port closed)." }
    exit 0
}

$ownerPid = (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty OwningProcess)
Write-Host "ERROR: backend is still listening on port $Port (owner pid=$ownerPid)."
exit 1

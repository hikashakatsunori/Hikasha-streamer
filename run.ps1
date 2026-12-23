param(
    [string]$RuntimeHome = "",
    [int]$Port = 0
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

if (-not $RuntimeHome) {
    if ($env:HIKASHA_HOME) { $RuntimeHome = $env:HIKASHA_HOME } else { $RuntimeHome = Join-Path $env:USERPROFILE "HikashaAI" }
}
$RuntimeHome = [System.IO.Path]::GetFullPath($RuntimeHome)
$Py = Join-Path $RuntimeHome "venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Backend virtual environment not found at $Py. Run scripts\setup.ps1 first."
}

$env:HIKASHA_HOME = $RuntimeHome
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = $ProjectRoot
if ($Port -gt 0) { $env:HIKASHA_PORT = "$Port" }

Set-Location $ProjectRoot
Write-Host "Starting Hikasha backend on http://127.0.0.1:$(if ($Port -gt 0) { $Port } else { 8765 }) (Ctrl+C to stop)"
& $Py -m backend

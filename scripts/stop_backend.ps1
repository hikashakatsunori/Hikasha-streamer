param([switch]$Quiet)

# Stops the managed backend launcher/child and the llama-server it owns.
$procs = Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -match 'python' -and $_.CommandLine -match '\-m\s+backend') -or
    ($_.Name -match 'llama-server' -and $_.CommandLine -match 'hika-brain|Qwen3\.5-4B|qwen-3\.5-4b')
}
foreach ($proc in $procs) {
    if (-not $Quiet) { Write-Host "Stopping pid=$($proc.ProcessId) $($proc.Name)" }
    Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
}
if (-not $procs -and -not $Quiet) { Write-Host "No managed backend or Hika llama-server process found." }

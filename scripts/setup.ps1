param(
    [string]$RuntimeHome = "$env:USERPROFILE\HikashaAI",
    [string]$Python = "3.12",
    [switch]$SkipModels,
    [switch]$SkipLlama
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$RuntimeHome = [System.IO.Path]::GetFullPath($RuntimeHome)
$Venv = Join-Path $RuntimeHome "venv"
$Py = Join-Path $Venv "Scripts\python.exe"
$LlamaDir = Join-Path $RuntimeHome "bin\llama"

Write-Host "Project root : $ProjectRoot"
Write-Host "Runtime home : $RuntimeHome"

foreach ($d in @($RuntimeHome, (Join-Path $RuntimeHome "models"), (Join-Path $RuntimeHome "hf"), (Join-Path $RuntimeHome "torch_cache"), (Join-Path $RuntimeHome "logs"), (Join-Path $RuntimeHome "tmp"), (Join-Path $RuntimeHome "data\voices"), (Join-Path $RuntimeHome "bin"))) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is required (https://docs.astral.sh/uv/). Install uv, then re-run scripts\setup.ps1."
}

if (-not (Test-Path $Py)) {
    Write-Host "`n[1/5] Creating Python $Python virtual environment..."
    uv venv --python $Python $Venv
} else {
    Write-Host "`n[1/5] Using existing virtual environment $Venv"
}

Write-Host "`n[2/5] Installing PyTorch 2.8.0 (CUDA 12.8 wheels)..."
uv pip install --python $Py torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128

Write-Host "`n[3/5] Installing backend requirements (VoXtream3 stack, FireRedVAD, Audio8 deps)..."
uv pip install --python $Py -r (Join-Path $ProjectRoot "requirements.txt")
uv pip install --python $Py "voxtream==0.3.0" --no-deps

Write-Host "`n[4/5] Downloading llama.cpp server (CUDA 13.5 build b13412)..."
if (-not $SkipLlama) {
    if (-not (Test-Path (Join-Path $LlamaDir "llama-server.exe"))) {
        $tag = "b13412"
        $base = "https://github.com/ggml-org/llama.cpp/releases/download/$tag"
        $files = @("llama-$tag-bin-win-cuda-13.5-x64.zip", "cudart-llama-bin-win-cuda-13.5-x64.zip")
        foreach ($f in $files) {
            $zip = Join-Path $LlamaDir $f
            if (-not (Test-Path $zip)) {
                Write-Host "  downloading $f ..."
                curl.exe -L --fail --retry 3 -o $zip "$base/$f"
                if ($LASTEXITCODE -ne 0) { throw "failed to download $f" }
            }
            Expand-Archive -Path $zip -DestinationPath $LlamaDir -Force
        }
    } else {
        Write-Host "  llama-server.exe already present"
    }
} else {
    Write-Host "  skipped"
}

Write-Host "`n[5/5] Downloading the five model components..."
if (-not $SkipModels) {
    & $Py (Join-Path $ProjectRoot "scripts\download_models.py") --home $RuntimeHome
    if ($LASTEXITCODE -ne 0) { throw "model download failed" }
} else {
    Write-Host "  skipped"
}

Write-Host "`nSetup complete."
Write-Host "Start everything with:  $ProjectRoot\start.bat"
Write-Host "(install.bat runs the frontend install/build and final verification afterwards.)"

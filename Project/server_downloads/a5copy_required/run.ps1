# Run experiments with caches and token loaded from .env
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Error "Virtual env not found. Create it first: python -m venv .venv"
}

if (-not (Test-Path ".env")) {
    Write-Warning "No .env file. Copy .env.example to .env and set CACHE_ROOT / HUGGINGFACE_TOKEN."
}

& .\.venv\Scripts\python.exe @args

# Phase 1 end-to-end run (Windows PowerShell). Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File scripts\run_phase1.ps1
# Assumes the virtual environment is activated and dependencies are installed (README section 2).
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Step([string]$Name, [scriptblock]$Cmd) {
    Write-Host "`n==> $Name" -ForegroundColor Cyan
    & $Cmd
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Name (exit code $LASTEXITCODE)" }
}

Invoke-Step "Check environment"            { python scripts/check_env.py }
Invoke-Step "Unit tests"                   { python -m pytest -q }
Invoke-Step "Download COCO annotations"    { python scripts/download_coco_annotations.py }
Invoke-Step "Build COCO subset (seed 42)"  { python -m annotool.data.make_subset }
Invoke-Step "Fetch 400 subset images"      { python scripts/fetch_images.py }
Invoke-Step "Download SAM 2.1 Hiera-Tiny"  { python scripts/download_checkpoint.py }
Invoke-Step "SAM 2 CPU inference demo"     { python -m annotool.sam.demo_inference --split dev --n-images 20 }

Write-Host "`nPhase 1 pipeline finished. Interactive prototype: python -m annotool.tool.click_demo" -ForegroundColor Green

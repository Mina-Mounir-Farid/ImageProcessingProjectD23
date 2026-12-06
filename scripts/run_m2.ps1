# Phase 2 automated pipeline (Windows PowerShell). Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File scripts\run_m2.ps1 [-LimitImages 100] [-SkipQualitative]
# Assumes the virtual environment is activated and dependencies are installed (README section 2).
# The human timing sessions are interactive and run separately (README section 5).
param(
    [int]$LimitImages = 0,
    [switch]$SkipQualitative
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Step([string]$Name, [scriptblock]$Cmd) {
    Write-Host "`n==> $Name" -ForegroundColor Cyan
    & $Cmd
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Name (exit code $LASTEXITCODE)" }
}

$limit = @()
if ($LimitImages -gt 0) { $limit = @("--limit-images", "$LimitImages") }
$qual = @()
if ($SkipQualitative) { $qual = @("--no-qualitative") }

Invoke-Step "Check environment"            { python scripts/check_env.py }
Invoke-Step "Unit tests"                   { python -m pytest -q }
Invoke-Step "Download COCO annotations"    { python scripts/download_coco_annotations.py }
if (-not (Test-Path "data/subset/subset_ids.json")) {
    Invoke-Step "Build COCO subset (seed 42)" { python -m annotool.data.make_subset }
}
Invoke-Step "Fetch 400 subset images"      { python scripts/fetch_images.py }
Invoke-Step "Download SAM 2.1 Hiera-Tiny"  { python scripts/download_checkpoint.py }
if (-not (Test-Path "data/subset/timing_tasks.json")) {
    Invoke-Step "Timing task file"         { python -m annotool.data.make_timing_tasks }
}
Invoke-Step "Automated evaluation (test)"  { python -m annotool.eval.run_auto_eval --split test @limit }
Invoke-Step "Tables"                       { python -m annotool.eval.make_tables --split test }
if (Get-ChildItem "outputs/sessions/*.jsonl" -ErrorAction SilentlyContinue) {
    Invoke-Step "Timing analysis"          { python -m annotool.eval.timing_analysis }
}
Invoke-Step "Figures"                      { python -m annotool.eval.make_figures --split test @qual }
Invoke-Step "Report numbers (LaTeX macros)" { python -m annotool.eval.report_numbers --split test }

Write-Host "`nPhase 2 automated pipeline finished. Tables: outputs/tables, figures: outputs/figures (copied to report/), numbers: report/generated/m2_numbers.tex." -ForegroundColor Green

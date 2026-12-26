# Phase 3 pipeline (Windows PowerShell).
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -VerifyOnly
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
#
# --verify-only is also accepted. Assumes the virtual environment is activated (.\setup.ps1).
# Phase 2 raw results (outputs\auto_eval\test, outputs\tables\m2_*) are never written by this script.
param(
    [switch]$VerifyOnly,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if ($Rest -contains "--verify-only") { $VerifyOnly = $true }
$env:PYTHONPATH = (Join-Path (Get-Location) "src")
$env:MPLBACKEND = "Agg"
$Py = if ($env:PYTHON) { $env:PYTHON } elseif (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

function Step([string]$Name, [scriptblock]$Cmd) {
    Write-Host ""
    Write-Host "==> $Name"
    & $Cmd
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Name (exit $LASTEXITCODE)" }
}

function Verify-Artifacts {
    Write-Host ""
    Write-Host "==> Verify Phase 3 artifacts"
    $fail = $false
    $files = @(
        "outputs/env.txt", "requirements.lock.txt",
        "outputs/auto_eval_m3/test/per_instance.csv",
        "outputs/ablations/a1_prompts.csv", "outputs/ablations/a2_multimask.csv",
        "outputs/ablations/a3_tiny.csv", "outputs/ablations/a3_small.csv", "outputs/ablations/a4_morphology.csv",
        "outputs/tables/m3_main.csv", "outputs/tables/m3_main.tex", "outputs/tables/m3_noc.csv", "outputs/tables/m3_noc.tex",
        "outputs/tables/m3_latency.tex", "outputs/tables/m3_by_size.tex",
        "outputs/tables/m3_ablation_a1.tex", "outputs/tables/m3_ablation_a2.tex",
        "outputs/tables/m3_ablation_a3.tex", "outputs/tables/m3_ablation_a4.tex",
        "outputs/figures/m3_miou_biou_vs_clicks.png", "outputs/figures/m3_iou_biou_distribution.png",
        "outputs/figures/m3_by_size_and_category.png", "outputs/figures/m3_qualitative_examples.png",
        "outputs/figures/m3_ablation_a1.png", "outputs/figures/m3_ablation_a2.png",
        "outputs/figures/m3_ablation_a3.png", "outputs/figures/m3_ablation_a4.png",
        "outputs/figures/m3_study_tasks_overview.png", "outputs/figures/m3_study_tasks_samples.png",
        "data/subset/study_tasks.json",
        # M3 submission deliverables
        "README.md", "docs/DATASET.md", "docs/stock_demo_comparison.md",
        "report/generated/m3_numbers.tex", "report/m3_final.tex", "report/m3_final.pdf",
        "presentation/slides.tex", "presentation/slides.pdf", "presentation/demo_video_link.txt")
    foreach ($f in $files) {
        if ((Test-Path $f) -and ((Get-Item $f).Length -gt 0)) { Write-Host "  [ok]   $f" }
        else { Write-Host "  [FAIL] missing or empty: $f"; $fail = $true }
    }

    # the consent form must carry a real contact before anyone is recruited
    if ((Get-Content "docs/consent_form.md" -Raw) -match "\[Organizer Name") {
        Write-Host "  [FAIL] docs/consent_form.md still has the organizer-contact placeholder"; $fail = $true
    } else { Write-Host "  [ok]   docs/consent_form.md has a real organizer contact" }

    # the backup demo link is a human step; warn, do not fail the build
    if ((Get-Content "presentation/demo_video_link.txt" -Raw) -match "<paste the share URL") {
        Write-Host "  [WARN] presentation/demo_video_link.txt: backup demo not recorded yet"
    } else { Write-Host "  [ok]   presentation/demo_video_link.txt has a link" }

    # M3 human study: report progress toward the 3-5 annotator target without ever faking it
    $studyLogs = @(Get-ChildItem "outputs/study_sessions/*.jsonl" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notmatch "practice" })
    $participants = @($studyLogs | ForEach-Object { ($_.BaseName -split "_")[0] } | Sort-Object -Unique)
    if ($participants.Count -ge 3) {
        Write-Host "  [ok]   M3 study: $($participants.Count) participants ($($participants -join ', '))"
    } else {
        Write-Host "  [WARN] M3 study: $($participants.Count) of 3-5 participants ($($participants -join ', ')) - study incomplete"
    }
    if ((Test-Path "outputs/study_sessions/sus.csv") -and
        ((Import-Csv "outputs/study_sessions/sus.csv" | Measure-Object).Count -ge 1)) {
        Write-Host "  [ok]   outputs/study_sessions/sus.csv has responses"
    } else { Write-Host "  [WARN] outputs/study_sessions/sus.csv has no responses yet" }
    foreach ($t in Get-ChildItem "outputs/tables/m3_*.tex") {
        $r = Join-Path "report/tables" $t.Name
        if ((Test-Path $r) -and ((Get-FileHash $t.FullName).Hash -eq (Get-FileHash $r).Hash)) { Write-Host "  [ok]   $($t.Name) synced with report/tables" }
        else { Write-Host "  [FAIL] $($t.Name) differs from report/tables (or copy missing)"; $fail = $true }
    }
    $demos = Get-ChildItem "outputs/sessions" -Filter "*demo*" -ErrorAction SilentlyContinue
    if ($demos) { Write-Host "  [FAIL] scratch *demo* files in outputs/sessions/"; $fail = $true }
    else { Write-Host "  [ok]   no scratch *demo* files in outputs/sessions/" }
    if ($fail) { throw "Artifact verification FAILED." }
    Write-Host ""
    Write-Host "All Phase 3 artifacts verified."
}

Step "Check environment"  { & $Py scripts/check_env.py --allow-missing-data }
Step "Environment report" { & $Py scripts/env_report.py }
Step "Unit tests"         { & $Py -m pytest -q }

if ($VerifyOnly) {
    Verify-Artifacts
    Write-Host ""
    Write-Host "Verify-only run finished successfully."
    exit 0
}

Step "M3 automated benchmark (test)" { & $Py -m annotool.eval.run_auto_eval --split test --out outputs/auto_eval_m3/test }
Step "M3 tables"                     { & $Py -m annotool.eval.make_m3_tables --split test --input outputs/auto_eval_m3/test --prefix m3 }
Step "M3 benchmark figures"          { & $Py -m annotool.eval.plot_m3_benchmark --split test --input outputs/auto_eval_m3/test }

Step "Ablations A1, A2, A3-tiny, A4" { & $Py -m annotool.eval.ablations --ablation tiny_all --split test }
if (Test-Path "checkpoints/sam2.1_hiera_small.pt") {
    Step "Ablation A3 (Hiera-Small)" { & $Py -m annotool.eval.ablations --ablation a3 --model sam2.1_hiera_small --split test }
} else {
    Write-Host ""
    Write-Host "==> Ablation A3 (Hiera-Small) skipped: checkpoints/sam2.1_hiera_small.pt missing"
}
Step "Ablation tables"   { & $Py -m annotool.eval.ablations --ablation tables }
Step "Ablation figures"  { & $Py -m annotool.eval.plot_ablations }

Step "Study task sets"   { & $Py -m annotool.data.make_study_tasks }
if (Get-ChildItem "outputs/study_sessions/*.jsonl" -ErrorAction SilentlyContinue) {
    Step "User-study statistics" { & $Py -m annotool.eval.user_study_stats }
} else {
    Write-Host ""
    Write-Host "==> User-study statistics skipped: no real M3 session logs (*.jsonl) in outputs/study_sessions/ yet."
}

Verify-Artifacts
Write-Host ""
Write-Host "Phase 3 pipeline finished."

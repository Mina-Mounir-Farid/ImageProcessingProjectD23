# Run the project inside the .venv created by .\setup.ps1 (Windows PowerShell).
#
#   .\run.ps1 menu                     graphical launcher: guided study sessions + free annotation
#   .\run.ps1 tool                     same as `menu` (add arguments to open the annotator directly)
#   .\run.ps1 sam                      SAM 2 interactive tool directly
#   .\run.ps1 polygon                  manual polygon tool on the dev split
#   .\run.ps1 tool --split test ...    any extra arguments are passed to annotool.tool.annotate
#   .\run.ps1 tests                    full pytest suite
#   .\run.ps1 verify                   scripts\run_all.ps1 --verify-only
#   .\run.ps1 study <P#> <sam|polygon> <practice|S3|S4>    one user-study session
#   .\run.ps1 bench                    M3 automated benchmark (test split) + tables + figures
#   .\run.ps1 ablations                ablations A1-A4 + tables + figures
#   .\run.ps1 pipeline                 full Phase 3 pipeline
#   .\run.ps1 python <args...>         run python inside the environment
param(
    [Parameter(Position = 0)][string]$Command = "help",
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not $Rest) { $Rest = @() }

# The project needs Python 3.11 specifically (the pinned torch 2.5.1 / sam2 build). Without the
# venv, falling back to whatever `python` is on PATH produces a confusing "No module named 'torch'"
# several steps later, so say what is actually wrong instead.
if (Test-Path ".venv\Scripts\python.exe") { $Py = ".venv\Scripts\python.exe" }
elseif ($env:VIRTUAL_ENV) { $Py = "python" }
else {
    Write-Host "No .venv found in $PSScriptRoot." -ForegroundColor Yellow
    Write-Host "Run .\setup.ps1 first: it creates .venv with Python 3.11 and installs the pinned"
    Write-Host "dependencies, the SAM 2.1 Hiera-Tiny checkpoint and the COCO subset."
    $sys = (Get-Command python -ErrorAction SilentlyContinue)
    if ($sys) {
        $v = (& python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null)
        if ($v -and $v.Trim() -ne "3.11") {
            Write-Host ""
            Write-Host "Note: the python on your PATH is $($v.Trim()), not 3.11. setup.ps1 looks for" -ForegroundColor Yellow
            Write-Host "3.11 via 'py -3.11' or 'uv', so installing 3.11 does not disturb this one."
        }
    } else {
        Write-Host ""
        Write-Host "No python on PATH at all. Install Python 3.11 from" -ForegroundColor Yellow
        Write-Host "https://www.python.org/downloads/release/python-3119/ (tick 'py launcher')."
    }
    exit 1
}
$env:PYTHONPATH = (Join-Path (Get-Location) "src")

function Show-Usage { Get-Content $PSCommandPath | Select-Object -Skip 1 -First 14 | ForEach-Object { $_ -replace '^# ?', '' } }
function Run([string[]]$CmdArgs) { & $Py @CmdArgs; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
function Ensure-Ckpt {
    if (-not (Test-Path "checkpoints\sam2.1_hiera_tiny.pt")) {
        Write-Host "==> SAM 2.1 Hiera-Tiny checkpoint missing; downloading it now"
        Run @("scripts/download_checkpoint.py")
    }
}
function Ensure-Images {
    if (-not (Test-Path "data\coco\val2017_subset") -or -not (Get-ChildItem "data\coco\val2017_subset" -Filter *.jpg -ErrorAction SilentlyContinue)) {
        Write-Host "==> COCO subset images missing; downloading them now"
        Run @("scripts/fetch_images.py")
    }
}

switch ($Command.ToLower()) {
    { $_ -in "menu", "gui", "launcher" } {
        Ensure-Ckpt; Ensure-Images
        Run (@("-m", "annotool.tool.launcher") + $Rest)
    }
    "tool" {
        Ensure-Images
        # With no extra arguments this is the graphical launcher (guided study + free annotation).
        # Passing arguments means the caller wants the annotator directly, so honour that.
        if ($Rest.Count -eq 0) {
            Ensure-Ckpt
            Run @("-m", "annotool.tool.launcher")
        } else {
            Run (@("-m", "annotool.tool.annotate") + $Rest)
        }
    }
    "sam" {
        Ensure-Ckpt; Ensure-Images
        if ($Rest.Count -eq 0) { $Rest = @("--mode", "sam", "--split", "dev", "--annotator", "user") }
        Run (@("-m", "annotool.tool.annotate") + $Rest)
    }
    "polygon" {
        Ensure-Images
        if ($Rest.Count -eq 0) { $Rest = @("--mode", "polygon", "--split", "dev", "--annotator", "user") }
        Run (@("-m", "annotool.tool.annotate") + $Rest)
    }
    { $_ -in "tests", "test" } { Run (@("-m", "pytest") + $Rest) }
    "verify" { $env:PYTHON = $Py; & powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 --verify-only; exit $LASTEXITCODE }
    "study" {
        if ($Rest.Count -lt 3) { Write-Host "Usage: .\run.ps1 study <P1..P5> <sam|polygon> <practice|S3|S4>"; exit 2 }
        $P = $Rest[0]; $Mode = $Rest[1]; $Set = $Rest[2]
        $Extra = @(); if ($Rest.Count -gt 3) { $Extra = $Rest[3..($Rest.Count - 1)] }
        if ($Mode -eq "sam") { Ensure-Ckpt }
        Ensure-Images
        New-Item -ItemType Directory -Force "outputs\study_sessions" | Out-Null
        Run (@("-m", "annotool.tool.annotate", "--tasks", "data/subset/study_tasks.json", "--annotator", $P, "--set", $Set, "--mode", $Mode, "--out", "outputs/study_sessions") + $Extra)
    }
    "bench" {
        Ensure-Ckpt; Ensure-Images
        Run (@("-m", "annotool.eval.run_auto_eval", "--split", "test", "--out", "outputs/auto_eval_m3/test") + $Rest)
        Run @("-m", "annotool.eval.make_m3_tables", "--split", "test", "--input", "outputs/auto_eval_m3/test", "--prefix", "m3")
        Run @("-m", "annotool.eval.plot_m3_benchmark", "--split", "test", "--input", "outputs/auto_eval_m3/test")
    }
    "ablations" {
        Ensure-Ckpt; Ensure-Images
        Run @("-m", "annotool.eval.ablations", "--ablation", "tiny_all", "--split", "test")
        if (Test-Path "checkpoints\sam2.1_hiera_small.pt") {
            Run @("-m", "annotool.eval.ablations", "--ablation", "a3", "--model", "sam2.1_hiera_small", "--split", "test")
        } else { Write-Host "==> A3 Hiera-Small skipped (run .\setup.ps1 -WithSmall)" }
        Run @("-m", "annotool.eval.ablations", "--ablation", "tables")
        Run @("-m", "annotool.eval.plot_ablations")
    }
    "pipeline" { $env:PYTHON = $Py; & powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 @Rest; exit $LASTEXITCODE }
    "python" { Run $Rest }
    { $_ -in "help", "-h", "--help" } { Show-Usage }
    default { Write-Host "Unknown command: $Command"; Show-Usage; exit 2 }
}

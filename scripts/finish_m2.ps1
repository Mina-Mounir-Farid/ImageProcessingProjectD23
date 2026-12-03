# Finish Phase 2 after the human timing sessions (README section 5).
# Run AFTER every annotator has completed their schedule and the session
# logs exist in outputs/sessions/*.jsonl.
#
# It does the post-session steps in one go:
#   timing_analysis -> make_figures -> report_numbers -> compile the PDF.
#
# Usage (from the repository root, no need to activate the venv):
#   powershell -ExecutionPolicy Bypass -File scripts\finish_m2.ps1
#
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

# --- locate the venv python -------------------------------------------------
$py = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $py) -and $env:VIRTUAL_ENV) {
    $activeVenvPy = Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"
    if (Test-Path $activeVenvPy) { $py = $activeVenvPy }
}
if (-not (Test-Path $py)) {
    $activePython = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($activePython) { $py = $activePython.Source }
}
if (-not (Test-Path $py)) {
    throw "Python environment not found. Create the repository venv (README section 2) or activate a working environment."
}

# --- locate pdflatex / bibtex (MiKTeX) --------------------------------------
$pdflatex = (Get-Command pdflatex.exe -ErrorAction SilentlyContinue).Source
$bibtex   = (Get-Command bibtex.exe   -ErrorAction SilentlyContinue).Source
if (-not $pdflatex) {
    $miktexBin = "$env:LOCALAPPDATA\Programs\MiKTeX\miktex\bin\x64"
    if (Test-Path "$miktexBin\pdflatex.exe") {
        $pdflatex = "$miktexBin\pdflatex.exe"
        $bibtex   = "$miktexBin\bibtex.exe"
    }
}

function Invoke-Step([string]$Name, [scriptblock]$Cmd) {
    Write-Host "`n==> $Name" -ForegroundColor Cyan
    & $Cmd
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Name (exit code $LASTEXITCODE)" }
}

# Fail early if the selected interpreter cannot run the repository environment.
Invoke-Step "Check environment" { & $py scripts/check_env.py }

# --- 1. timing analysis (needs the session logs) ----------------------------
$sessions = Get-ChildItem "outputs/sessions/*.jsonl" -ErrorAction SilentlyContinue
if (-not $sessions) {
    Write-Warning "No outputs/sessions/*.jsonl found. Run the timing sessions first (README section 5)."
    Write-Warning "Continuing anyway: the timing table/figure will stay as 'pending' placeholders."
} else {
    Write-Host ("Found {0} session log(s)." -f $sessions.Count) -ForegroundColor Green
    Invoke-Step "Timing analysis" { & $py -m annotool.eval.timing_analysis }
}

# --- 2. figures (adds the timing box plot; skip slow qualitative re-runs) ----
Invoke-Step "Figures (incl. timing box plot)" { & $py -m annotool.eval.make_figures --split test --no-qualitative }

# --- 3. regenerate all \res{} macros last -----------------------------------
Invoke-Step "Report numbers (LaTeX macros)" { & $py -m annotool.eval.report_numbers --split test }

# --- 4. compile the PDF -----------------------------------------------------
if (-not $pdflatex) {
    Write-Warning "pdflatex not found. Install MiKTeX/TeX Live or use Overleaf, then compile report/m2_progress.tex."
    Write-Host "`nDone (numbers/tables/figures regenerated; PDF not compiled)." -ForegroundColor Green
    return
}

Push-Location report
try {
    Write-Host "`n==> Compile m2_progress.pdf" -ForegroundColor Cyan
    # pdflatex can write harmless notices to stderr; don't let them abort the script.
    $ErrorActionPreference = "Continue"
    & $pdflatex -interaction=nonstopmode m2_progress.tex *> compile.log
    if ($bibtex) { & $bibtex m2_progress *>> compile.log }
    & $pdflatex -interaction=nonstopmode m2_progress.tex *>> compile.log
    & $pdflatex -interaction=nonstopmode m2_progress.tex *>> compile.log
    Remove-Item compile.log -ErrorAction SilentlyContinue
    if (Test-Path m2_progress.pdf) {
        $pdf = Get-Item m2_progress.pdf
        Write-Host ("PDF OK: {0:N0} bytes, modified {1}" -f $pdf.Length, $pdf.LastWriteTime) -ForegroundColor Green
    } else {
        throw "pdflatex did not produce m2_progress.pdf (see report/m2_progress.log)."
    }
} finally {
    Pop-Location
}

Write-Host "`nPhase 2 finished. Check report/m2_progress.pdf for any remaining red [key] / [missing] marks," -ForegroundColor Green
Write-Host "then do the manual edits in README section 6 (date, task table, challenges) before submitting." -ForegroundColor Green

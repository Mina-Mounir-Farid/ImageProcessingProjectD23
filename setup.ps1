# One-command local setup (Windows PowerShell).
#
#   .\setup.ps1                 # create .venv (Python 3.11), install CPU PyTorch 2.5.1 + pinned deps + SAM 2,
#                               # install annotool, download SAM 2.1 Hiera-Tiny and the 400 COCO subset images
#   .\setup.ps1 -WithSmall      # also download SAM 2.1 Hiera-Small (only needed for ablation A3)
#   .\setup.ps1 -NoCoco         # skip downloading the COCO subset images
#   .\setup.ps1 -Recreate       # delete an existing .venv first
#
# If scripts are blocked, run:  powershell -ExecutionPolicy Bypass -File .\setup.ps1
param([switch]$WithSmall, [switch]$NoCoco, [switch]$Recreate, [switch]$WithCoco)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Checked([string]$Exe, [string[]]$CmdArgs) {
    & $Exe @CmdArgs
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Exe  $($CmdArgs -join ' ')" }
}

if ($Recreate -and (Test-Path ".venv")) { Remove-Item -Recurse -Force ".venv" }

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "==> Creating virtual environment .venv"
    $created = $false
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.11 -m venv .venv
        if ($LASTEXITCODE -eq 0) { $created = $true }
    }
    if (-not $created -and (Get-Command uv -ErrorAction SilentlyContinue)) {
        & uv venv --python 3.11 .venv
        if ($LASTEXITCODE -eq 0) { $created = $true }
    }
    if (-not $created -and (Get-Command python -ErrorAction SilentlyContinue)) {
        $v = (& python -c "import sys; print('%d.%d' % sys.version_info[:2])").Trim()
        if ($v -eq "3.11") { & python -m venv .venv; if ($LASTEXITCODE -eq 0) { $created = $true } }
    }
    if (-not $created) { throw "Python 3.11 not found. Install it from https://www.python.org/downloads/ (tick 'py launcher') and re-run." }
}
$VPy = ".venv\Scripts\python.exe"
& $VPy --version

Write-Host "==> Upgrading pip, setuptools and wheel"
# wheel/setuptools are required by --no-build-isolation below (SAM 2 is built from source)
Invoke-Checked $VPy @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")

Write-Host "==> Installing CPU PyTorch 2.5.1 + torchvision 0.20.1"
Invoke-Checked $VPy @("-m", "pip", "install", "torch==2.5.1", "torchvision==0.20.1", "--index-url", "https://download.pytorch.org/whl/cpu")

Write-Host "==> Installing pinned dependencies (including SAM 2 at the pinned commit)"
$env:SAM2_BUILD_CUDA = "0"
Invoke-Checked $VPy @("-m", "pip", "install", "--no-build-isolation", "-r", "requirements.txt")

Write-Host "==> Installing annotool (editable)"
Invoke-Checked $VPy @("-m", "pip", "install", "-e", ".", "--no-deps")

Write-Host "==> Downloading SAM 2.1 Hiera-Tiny checkpoint"
Invoke-Checked $VPy @("scripts/download_checkpoint.py")
if ($WithSmall) {
    Write-Host "==> Downloading SAM 2.1 Hiera-Small checkpoint"
    Invoke-Checked $VPy @("scripts/download_checkpoint.py", "--name", "sam2.1_hiera_small")
}
if (-not $NoCoco) {
    Write-Host "==> Downloading the 400 COCO val2017 subset images"
    Invoke-Checked $VPy @("scripts/fetch_images.py")
}

Write-Host "==> Environment check"
Invoke-Checked $VPy @("scripts/check_env.py", "--allow-missing-data")

# A .lnk stores an absolute target, so it cannot be committed and reused elsewhere; it is built
# here instead, against whatever folder this copy of the project lives in.
Write-Host "==> Desktop shortcut"
try {
    if (-not (Test-Path "assets\annotool.ico")) { Invoke-Checked $VPy @("scripts/make_icon.py") }
    Invoke-Checked "powershell" @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "scripts\make_shortcut.ps1", "-Desktop") | Out-Null
    Write-Host "  [ok] 'SAM 2 Annotation Tool' created here and on the Desktop"
} catch {
    Write-Host "  [skip] could not create the shortcut ($($_.Exception.Message))"
    Write-Host "         use .\annotool.cmd or .\run.ps1 menu instead"
}

Write-Host ""
Write-Host "Setup finished. Next:"
Write-Host "  Double-click 'SAM 2 Annotation Tool' (or .\annotool.cmd) to open the tool"
Write-Host "  .\run.ps1 menu        # same thing from a terminal"
Write-Host "  .\run.ps1 tests       # unit tests"
Write-Host "  .\run.ps1 verify      # reproducibility checks"

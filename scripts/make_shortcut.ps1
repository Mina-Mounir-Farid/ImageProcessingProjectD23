# Create a double-clickable shortcut for the SAM 2 Annotation Tool.
#
#   powershell -ExecutionPolicy Bypass -File scripts\make_shortcut.ps1            # project folder
#   powershell -ExecutionPolicy Bypass -File scripts\make_shortcut.ps1 -Desktop   # also on Desktop
#   powershell -ExecutionPolicy Bypass -File scripts\make_shortcut.ps1 -StartMenu # also in Start
#
# The shortcut points at annotool.cmd, carries assets\annotool.ico, and opens the graphical menu
# with no visible terminal. It is NOT a standalone .exe: bundling torch + SAM 2 would be ~3.5 GB,
# take 20-40 minutes to build, start in 30-60 s and usually trip antivirus heuristics -- and the
# COCO images still could not be redistributed (per-image Flickr licences, see docs/DATASET.md).
param(
    [switch]$Desktop,
    [switch]$StartMenu
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Target = Join-Path $Root "annotool.cmd"
$Icon = Join-Path $Root "assets\annotool.ico"
$Name = "SAM 2 Annotation Tool.lnk"

if (-not (Test-Path $Target)) { throw "annotool.cmd not found at $Target" }
if (-not (Test-Path $Icon)) {
    Write-Host "assets\annotool.ico missing - generating it first"
    $py = Join-Path $Root ".venv\Scripts\python.exe"
    if (-not (Test-Path $py)) { $py = "python" }
    & $py (Join-Path $Root "scripts\make_icon.py")
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Icon)) {
        throw "Failed to generate shortcut icon at $Icon"
    }
}

function New-ToolShortcut([string]$Path) {
    $shell = New-Object -ComObject WScript.Shell
    $sc = $shell.CreateShortcut($Path)
    $sc.TargetPath = $Target
    $sc.WorkingDirectory = $Root
    $sc.IconLocation = "$Icon,0"
    $sc.Description = "SAM 2 interactive annotation tool - Team D23-G1, Project 23"
    $sc.WindowStyle = 7            # start minimised: the Tk window is the real UI
    $sc.Save()
    Write-Host "  [ok] $Path"
}

$made = @()
$here = Join-Path $Root $Name
New-ToolShortcut $here
$made += $here

if ($Desktop) {
    $p = Join-Path ([Environment]::GetFolderPath("Desktop")) $Name
    New-ToolShortcut $p
    $made += $p
}
if ($StartMenu) {
    $dir = Join-Path ([Environment]::GetFolderPath("Programs")) "SAM 2 Annotation Tool"
    New-Item -ItemType Directory -Force $dir | Out-Null
    $p = Join-Path $dir $Name
    New-ToolShortcut $p
    $made += $p
}

Write-Host ""
Write-Host "$($made.Count) shortcut(s) created. Double-click to open the tool."
if (-not (Test-Path (Join-Path $Root ".venv\Scripts\python.exe"))) {
    Write-Host ""
    Write-Host "Note: .venv does not exist yet, so the first double-click will offer to run setup." -ForegroundColor Yellow
}

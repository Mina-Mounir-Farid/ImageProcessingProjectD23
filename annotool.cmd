@echo off
rem ===================================================================
rem  SAM 2 Annotation Tool - double-click launcher
rem  Team D23-G1 . Catalogue Project 23 . CSE 681
rem
rem  Opens the graphical menu with no terminal interaction. Runs setup
rem  automatically the first time, and explains what is wrong instead of
rem  flashing a window shut if anything is missing.
rem ===================================================================
setlocal
cd /d "%~dp0"
title SAM 2 Annotation Tool

set "VPY=.venv\Scripts\pythonw.exe"
set "VPYC=.venv\Scripts\python.exe"

rem ---------------------------------------------------------------- first run
if not exist "%VPYC%" (
    echo.
    echo   SAM 2 Annotation Tool - first-time setup
    echo   =========================================
    echo.
    echo   No .venv found, so this looks like the first run on this machine.
    echo   Setup will create it with Python 3.11 and download the SAM 2
    echo   checkpoint and the COCO subset.
    echo.
    echo   This takes several minutes and needs an internet connection.
    echo   It only happens once.
    echo.
    choice /C YN /N /M "   Run setup now? [Y/N] "
    if errorlevel 2 goto :cancelled

    echo.
    powershell -NoProfile -ExecutionPolicy Bypass -File ".\setup.ps1"
    if errorlevel 1 goto :setupfailed
    if not exist "%VPYC%" goto :setupfailed
    echo.
    echo   Setup finished. Starting the tool...
    timeout /t 2 /nobreak >nul
)

rem ---------------------------------------------------------------- shortcut
rem A .lnk stores an absolute path, so refresh it for the current folder on every launch.
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\make_shortcut.ps1" >nul
if errorlevel 1 (
    echo   Warning: could not refresh the project shortcut. Launch annotool.cmd directly.
)

rem ---------------------------------------------------------------- launch
set "PYTHONPATH=%cd%\src"

rem pythonw.exe runs without a console window; fall back to python.exe if absent
if exist "%VPY%" (
    start "" "%VPY%" -m annotool.tool.launcher
    exit /b 0
)
"%VPYC%" -m annotool.tool.launcher
if errorlevel 1 goto :runfailed
exit /b 0

rem ---------------------------------------------------------------- problems
:cancelled
echo.
echo   Cancelled. Run this file again when you are ready,
echo   or run setup.ps1 yourself from PowerShell.
echo.
pause
exit /b 1

:setupfailed
echo.
echo   Setup did not complete.
echo.
echo   The most common cause is that Python 3.11 is not installed.
echo   This project needs 3.11 specifically - not 3.12 or 3.13 - because
echo   the pinned torch 2.5.1 and SAM 2 wheels are built for it.
echo.
echo   Install it from:
echo     https://www.python.org/downloads/release/python-3119/
echo   and tick "Add python.exe to PATH" and "py launcher" during install.
echo.
echo   Installing 3.11 will not disturb any other Python you have.
echo.
pause
exit /b 1

:runfailed
echo.
echo   The tool exited with an error. See the message above.
echo   If it mentions a missing module, delete the .venv folder and run
echo   this file again to reinstall.
echo.
pause
exit /b 1

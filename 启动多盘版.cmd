@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" -MultiDisc
if errorlevel 1 (
    echo.
    echo Check the messages above. For first-time setup, run setup.ps1 -MultiDisc in this folder.
    pause
    exit /b 1
)
exit /b 0

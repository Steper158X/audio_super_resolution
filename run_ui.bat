@echo off
REM Double-click to open the AudioSR web UI at http://127.0.0.1:7860
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo AudioSR is not installed yet. Double-click install.bat first.
    pause
    exit /b 1
)
set PYTHONUTF8=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
".venv\Scripts\python.exe" app.py %*
pause

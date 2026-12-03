@echo off
REM ---------------------------------------------------------------------------
REM  AudioSR installer for Windows. Double-click it, or run:
REM     install.bat            auto: CUDA PyTorch if an NVIDIA GPU is found, else CPU
REM     install.bat --cpu      force the CPU-only PyTorch build
REM  Optional: set TORCH_INDEX=https://download.pytorch.org/whl/cu130 to pick a
REM  specific PyTorch build yourself.
REM ---------------------------------------------------------------------------
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
title AudioSR installer
set PYTHONUTF8=1
set PIP_DISABLE_PIP_VERSION_CHECK=1

set "FORCE_CPU="
if /i "%~1"=="--cpu" set "FORCE_CPU=1"

echo.
echo === AudioSR installer ===
echo.

REM ---------------------------------------------------------------- 1. Python
echo [1/5] Looking for Python 3.10 - 3.14 ...
set "PY="
for %%v in (3.12 3.13 3.11 3.10 3.14) do (
    if not defined PY (
        py -%%v -c "import sys" >nul 2>&1 && set "PY=py -%%v"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 14) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo.
    echo ERROR: Python 3.10 - 3.14 was not found.
    echo Install it from https://www.python.org/downloads/ - tick "Add python.exe to PATH" - then run this again.
    goto :fail
)
for /f "delims=" %%i in ('%PY% -c "import sys; print(sys.version.split()[0])"') do set "PYVER=%%i"
echo       using %PY%  [Python %PYVER%]

REM PyTorch contains files ~150 characters deep; Windows refuses paths over 260
REM characters unless "long paths" is enabled. Stop early with a clear message.
set "LONGPATHS="
reg query "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled 2>nul | find "0x1" >nul && set "LONGPATHS=1"
if not defined LONGPATHS %PY% -c "import os, sys; sys.exit(len(os.getcwd()) // 91)"
if errorlevel 1 (
    echo.
    echo ERROR: this folder's path is too long for Windows:
    echo        !CD!
    echo Move the folder somewhere shorter, for example C:\AudioSR, and run install.bat again.
    echo Or enable Windows long paths: https://pip.pypa.io/warnings/enable-long-paths
    goto :fail
)

REM ---------------------------------------------------------- 2. virtual env
echo [2/5] Creating the virtual environment in .venv ...
if exist ".venv\Scripts\python.exe" (
    echo       .venv already exists, reusing it
) else (
    %PY% -m venv .venv || goto :fail
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip --version >nul 2>&1 || "%VPY%" -m ensurepip --upgrade >nul || goto :fail
"%VPY%" -m pip install --upgrade pip --quiet || goto :fail

REM ---------------------------------------------------------------- 3. torch
echo [3/5] Installing PyTorch ...
set "HAS_GPU="
if not defined FORCE_CPU (
    where nvidia-smi >nul 2>&1 && set "HAS_GPU=1"
)

REM Already fine? (CUDA works, or CPU was requested and torch imports)
if defined HAS_GPU (
    "%VPY%" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1 && (
        echo       PyTorch with CUDA is already installed
        goto :deps
    )
    REM A CPU-only torch would shadow the CUDA build: remove it first.
    "%VPY%" -m pip uninstall -y torch torchvision torchaudio >nul 2>&1
) else (
    "%VPY%" -c "import torch" >nul 2>&1 && (
        echo       PyTorch is already installed
        goto :deps
    )
)

if defined TORCH_INDEX (
    set "INDEX=%TORCH_INDEX%"
) else if defined HAS_GPU (
    REM RTX 50xx and newer need CUDA 12.8 wheels; older cards use CUDA 12.6 wheels.
    set "INDEX=https://download.pytorch.org/whl/cu126"
    for /f "tokens=1 delims=." %%c in ('nvidia-smi --query-gpu^=compute_cap --format^=csv^,noheader 2^>nul') do (
        if %%c GEQ 10 set "INDEX=https://download.pytorch.org/whl/cu128"
    )
) else (
    set "INDEX=https://download.pytorch.org/whl/cpu"
)
if defined HAS_GPU (echo       NVIDIA GPU found) else (echo       no NVIDIA GPU - CPU build, processing will be slow)
echo       from !INDEX!  [about 2.5 GB for CUDA builds, please wait]
"%VPY%" -m pip install torch --index-url !INDEX!
if errorlevel 1 (
    if "!INDEX!"=="https://download.pytorch.org/whl/cu126" (
        echo       cu126 failed, trying cu128 ...
        "%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128 || goto :fail
    ) else (
        goto :fail
    )
)

:deps
REM ------------------------------------------------------- 4. the app itself
echo [4/5] Installing AudioSR and the web UI ...
set PYTHONWARNINGS=ignore
"%VPY%" -m pip install -e ".[app]" --quiet || goto :fail
set PYTHONWARNINGS=

REM ---------------------------------------------------------------- 5. check
echo [5/5] Checking ...
"%VPY%" -c "import torch, gradio, audio_sr; gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU mode)'; print(f'      torch {torch.__version__}, gradio {gradio.__version__}, GPU: {gpu}')" || goto :fail
if defined HAS_GPU (
    "%VPY%" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1 || (
        echo.
        echo WARNING: an NVIDIA GPU is present but PyTorch cannot use it.
        echo          Update the NVIDIA driver from https://www.nvidia.com/drivers and run install.bat again.
    )
)
where ffmpeg >nul 2>&1 || (
    echo       note: ffmpeg not found - WAV/FLAC/OGG/MP3 work, but M4A/AAC/video files need ffmpeg
    echo             install it with:  winget install Gyan.FFmpeg
)

echo.
choice /c YN /n /m "Download the AI model now (about 6 GB)? Otherwise it downloads on first use. [Y/N] "
if errorlevel 2 goto :done
"%VPY%" -c "from audio_sr.models.diffusion import resolve_checkpoint as r; print('      saved to', r('basic'))" || goto :fail

:done
echo.
echo === Done. Double-click run_ui.bat to start. ===
echo.
pause
exit /b 0

:fail
echo.
echo === Installation FAILED - see the messages above. ===
echo.
pause
exit /b 1

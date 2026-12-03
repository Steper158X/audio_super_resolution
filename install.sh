#!/usr/bin/env bash
# AudioSR installer for Linux and macOS.
#   ./install.sh          default PyTorch (CUDA on Linux x86_64, Metal/MPS on Apple Silicon)
#   ./install.sh --cpu    CPU-only PyTorch (Linux)
#   TORCH_INDEX=https://download.pytorch.org/whl/cu128 ./install.sh   pick a build yourself
set -euo pipefail
cd "$(dirname "$0")"
export PIP_DISABLE_PIP_VERSION_CHECK=1

echo "[1/5] Looking for Python 3.10 - 3.14 ..."
PY=""
for c in python3.12 python3.13 python3.11 python3.10 python3.14 python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,14) else 1)' 2>/dev/null; then
        PY="$c"; break
    fi
done
if [ -z "$PY" ]; then
    echo "ERROR: Python 3.10 - 3.14 not found. Install it (e.g. 'sudo apt install python3.12 python3.12-venv' or 'brew install python@3.12')."
    exit 1
fi
echo "      using $PY ($("$PY" -V))"

echo "[2/5] Creating the virtual environment in .venv ..."
[ -x .venv/bin/python ] || "$PY" -m venv .venv
VPY=.venv/bin/python
"$VPY" -m pip --version >/dev/null 2>&1 || "$VPY" -m ensurepip --upgrade >/dev/null
"$VPY" -m pip install --upgrade pip --quiet

echo "[3/5] Installing PyTorch ..."
if "$VPY" -c 'import torch' 2>/dev/null; then
    echo "      PyTorch is already installed"
elif [ -n "${TORCH_INDEX:-}" ]; then
    "$VPY" -m pip install torch --index-url "$TORCH_INDEX"
elif [ "${1:-}" = "--cpu" ] && [ "$(uname)" = "Linux" ]; then
    "$VPY" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
else
    "$VPY" -m pip install torch   # Linux: CUDA build; macOS: MPS build
fi

echo "[4/5] Installing AudioSR and the web UI ..."
"$VPY" -m pip install -e ".[app]" --quiet

echo "[5/5] Checking ..."
"$VPY" -c "import torch, gradio, audio_sr
mps = getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()
dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ('Apple GPU (MPS)' if mps else 'none (CPU mode)')
print(f'      torch {torch.__version__}, gradio {gradio.__version__}, GPU: {dev}')"
command -v ffmpeg >/dev/null 2>&1 || echo "      note: ffmpeg not found - M4A/AAC/video input needs it (apt install ffmpeg / brew install ffmpeg)"

read -r -p "Download the AI model now (about 6 GB)? [y/N] " ans || ans=n
if [[ "$ans" =~ ^[Yy] ]]; then
    "$VPY" -c "from audio_sr.models.diffusion import resolve_checkpoint as r; print('      saved to', r('basic'))"
fi
echo "=== Done! Start the UI with ./run_ui.sh ==="

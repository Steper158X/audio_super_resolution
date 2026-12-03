#!/usr/bin/env bash
# Start the AudioSR web UI at http://127.0.0.1:7860
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "AudioSR is not installed yet. Run ./install.sh first."
    exit 1
fi
exec .venv/bin/python app.py "$@"

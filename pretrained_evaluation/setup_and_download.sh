#!/usr/bin/env bash
# Run on the user's Mac Terminal with ordinary network access. No sudo.
set -euo pipefail
cd "$(dirname "$0")"
export UV_CACHE_DIR="$PWD/.cache/uv"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1
export PYTHONDONTWRITEBYTECODE=1
if ! command -v uv >/dev/null; then echo 'uv is required'; exit 1; fi
if [ ! -x .venv/bin/python ]; then uv venv --python 3.12 .venv; fi
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python src/download_assets.py "$@"
uv pip freeze --python .venv/bin/python > results/environment.lock.txt
.venv/bin/python -m unittest discover -s src -p 'test_*.py' -v
printf '\nSetup complete. Run: .venv/bin/python src/run_pilot.py --documents 4 --lengths 64,128,256\n'

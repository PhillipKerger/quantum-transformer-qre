#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
ML_PY="${ML_PY:-../pretrained_evaluation/.venv/bin/python}"
SCI_PY="${SCI_PY:-/Users/sanewu/analytics/.venv/bin/python}"
mkdir -p results "$MPLCONFIGDIR"
if [ "${1:-}" = "--recapture" ]; then
    "$ML_PY" src/capture.py >results/capture.log 2>&1
fi
"$SCI_PY" src/study.py >results/study.log 2>&1
"$SCI_PY" src/operating_points.py >results/operating_points.log 2>&1
"$SCI_PY" src/smooth.py >results/smooth.log 2>&1
"$SCI_PY" src/verify_polys.py >results/verification.log 2>&1
"$ML_PY" src/local_check.py >>results/verification.log 2>&1
"$SCI_PY" src/access.py >>results/study.log 2>&1
"$SCI_PY" src/figures.py
"$SCI_PY" -m unittest discover -s src -p 'test_*.py' -v >results/tests.log 2>&1
tail -4 results/tests.log

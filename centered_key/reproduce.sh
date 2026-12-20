#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ML_PY="${ML_PY:-../pretrained_evaluation/.venv/bin/python}"
SCI_PY="${SCI_PY:-/Users/sanewu/analytics/.venv/bin/python}"
mkdir -p results
if [ "${1:-}" = "--recapture" ];then
    "$ML_PY" src/collect.py >results/capture.log 2>&1
fi
"$SCI_PY" src/study.py >results/study.log
"$SCI_PY" src/check_circuit.py >results/check.log
"$ML_PY" src/high_precision.py >>results/check.log
"$SCI_PY" src/baseline.py >>results/check.log
"$SCI_PY" src/figure.py
"$SCI_PY" -m unittest discover -s src -p 'test_*.py' -v >results/tests.log 2>&1
tail -4 results/tests.log

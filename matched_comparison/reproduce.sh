#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P="${ML_PY:-../pretrained_evaluation/.venv/bin/python}"
A="${SCI_PY:-/Users/sanewu/analytics/.venv/bin/python}"
mkdir -p results .cache cross_family/results
case "${1:-}" in ""|--recapture) ;; *) echo "usage ./reproduce.sh [--recapture]"; exit 2 ;; esac
"$A" src/row_contracts.py
if [[ ${1:-} == --recapture ]]; then
    "$P" -u src/evaluate.py validation >results/validation.log 2>&1
fi
"$A" src/selection.py validation
if [[ ${1:-} == --recapture ]]; then
    "$P" -u src/evaluate.py test >results/test.log 2>&1
fi
"$A" src/selection.py test
if [[ ${1:-} == --recapture ]]; then
    "$P" -u src/time_decode.py >results/time.log 2>&1
    VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$P" -W error::RuntimeWarning -u src/replay.py >results/replay.log 2>&1
    for i in assets anchors run audit precision; do
        o="$i"
        if [ "$i" = assets ]; then o=smoke; fi
        "$P" -u "cross_family/src/$i.py" >"cross_family/results/$o.log" 2>&1
    done
fi
"$P" src/check_poly.py
"$A" src/extensions.py
"$A" src/figures.py
"$A" cross_family/src/report.py >cross_family/results/report.log
"$A" cross_family/src/precision_summary.py
"$A" -m unittest discover -s src -p 'test_*.py' -v >results/tests.log 2>&1
tail -5 results/tests.log

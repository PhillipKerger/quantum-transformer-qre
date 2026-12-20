# Phase 11A–11B · Matched attention outputs and quality constraints

[Main study](docs/13_matched_comparison.md) · [Cross-family follow-up](cross_family/docs/14_cross_family.md) · [Handoff](docs/QC_HANDOFF_PHASE11AB_2026-12-19.md)

This directory is additive to the local QC repository. It contains two distinct, sequential experiments. The GPT-2 experiment uses two older checkpoints, its original protocol and one 18-article test. The extension uses three newly matched checkpoint bundles and 32 news articles. Never pool the two test cohorts as a single sample.

## Reproduction

Run from this directory. The first command rebuilds summaries, plots and checks from captured files. The second replays five checkpoints and regenerates the captures. Both commands write into this directory. Make a snapshot first to preserve the exact delivered timings, archives and PDFs.

~~~bash
./reproduce.sh
./reproduce.sh --recapture
~~~

The ML_PY default is ../pretrained_evaluation/.venv/bin/python with PyTorch 2.7.1 and Transformers 4.51.3, plus pyarrow, mpmath and NumPy. SCI_PY defaults to /Users/sanewu/analytics/.venv/bin/python with NumPy, SciPy, pandas and matplotlib. Both paths can be overridden. Full capture assumes the pinned Transformers attention interfaces. All inference runs locally in eager mode. The saved logs include harmless PyArrow warnings about restricted macOS cache-size probes.

Earlier phases supply model assets, the article parser, norm interventions, scale estimates, QROM and state-preparation helpers, and fixed audit examples. The defaults read the previously delivered Phase 8 through 10D manifests for integrity tests. New locally staged models, corpora and input IDs in cross_family/assets are ignored by Git. If omitted, cross_family/src/assets.py can stage the original downloads from QC_DOWNLOADS or ~/Downloads using the exact names and digests in cross_family/results/assets.json. Restore the pinned inputs before a full replay. The staging code refuses conflicting large files and uses local weights-only loading.

## Evidence map

| File | Purpose |
|---|---|
| protocol.json, results/locked.json | Original thresholds, validation choices and digests |
| src/row_contracts.py | Direct preparation, matrix controls, shot counts and thresholds |
| src/evaluate.py, src/data11.py | Frozen policy runs, cached parity, native comparisons and document checks |
| src/selection.py, src/extensions.py | Validation-only choice, paired intervals, frontier, exploratory routing |
| src/poly.py, src/check_poly.py, src/replay.py | Stable tail subtraction, high-precision checks, sampled hybrid predictions |
| src/time_decode.py | Paired randomized warm CPU measurements |
| results/decision_test.csv, results/replay_summary.csv | Locked choices and numerical readout sensitivity |
| cross_family/protocol.json, cross_family/results/locked.json | Cross-family calibration and held-out news rules |
| cross_family/src/anchors.py, cross_family/src/run.py | Tokenizer boundary alignment and three attention adapters |
| cross_family/src/audit.py, cross_family/src/precision.py | Independent scale and precision diagnostics |
| cross_family/results/transfer.csv, cross_family/results/precision_summary.csv | Transfer uncertainty and explicit row precision failures |
| results/tests.log | Software and data-integrity checks, independent of experimental pass rates |

The original failing 0.001 row-TV precision criterion remains visible in precision_summary.csv. A passing regression test verifies the integrity of that result. Large resource fields use base-10 logarithms. NLL and log partition sums use natural logarithms. All layer and head indices are zero-based.

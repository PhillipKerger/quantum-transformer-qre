# Phase 8 — real pretrained-model A/B/C intervention

2026-12-19 — Sane Wu. Additive experiment, using actual DistilGPT2 weights and held-out WikiText-2 test documents, not the synthetic Phase 7 model and not a simulation of a quantum circuit.

Read `docs/09_pretrained_evaluation.md` and `results/pilot20/tables.md` first. The first 20-document paired pilot is complete. Model and corpus snapshot identifiers and SHA-256 hashes are recorded in `results/pilot20/config.json`; cached weights and environments are excluded from Git.

## Reproducibility

The user completed `./setup_and_download.sh` in Terminal after sandbox DNS prevented dependency installation. Exact dependencies in `requirements.txt`, transitive freeze in `results/environment.lock.txt`. All experiment code reads only local pinned assets and disables network access. No user-wide Python environment was modified.

```bash
# From pretrained_evaluation/; install/download only if needed
./setup_and_download.sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s src -v
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/run_pilot.py --documents 20 --lengths 64,128,256,512,1024 --run-name replicate20
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python src/numerical_audit.py
```

The pilot runner refuses to overwrite an existing run directory. To reproduce identical random anchors use seed 20261219. The audit script uses `pilot20`'s preselected first 3 anchors and writes `numerical_audit.json` there. Hardware timing is neither measured as a controlled comparison nor used in the QRE claims.

- `src/gpt2_adapter.py`: exact pretrained standard A, Guo-scaled B (augmented affine Q/K/V projections, valid headwise Frobenius factors), C masked value mean. Only next-token logits from independently evaluated prefixes are interpreted for B.
- `src/run_pilot.py`: offline evaluation, stock model parity gate, document-level paired target selection, head/layer diagnostics, bootstrap intervals (exploratory).
- `src/numerical_audit.py`: 1024-token stock A last-logit parity and float64 sensitivity check.
- `results/smoke/`: four-document smoke test.
- `results/pilot20/`: 100 paired observations, 14,400 head-level diagnostics, 3,600 layer records, summary, tables and precision audit.

No retraining, full-corpus perplexity claim, physical resource conclusions, commit, push or Overleaf update. All new files are additive.

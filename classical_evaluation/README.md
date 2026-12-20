# Phase 7 — paired classical evaluation and bounded-logit sampling

**2026-12-19; Sane Wu.** Additive follow-up after `../mean_pooling_followup/`. The parent repository's existing tracked files and Overleaf are unchanged.

Start with [`docs/07_classical_evaluation.md`](docs/07_classical_evaluation.md) and [`results/evaluation_tables.md`](results/evaluation_tables.md). The experiment is synthetic, not an assessment of a pretrained language model. The new rejection-sampling result is in [`docs/08_bounded_softmax_sampling.md`](docs/08_bounded_softmax_sampling.md).

## Run (NumPy only)

```bash
# From classical_evaluation/
PYTHONDONTWRITEBYTECODE=1 /Users/sanewu/analytics/.venv/bin/python -m unittest discover -s src -v
PYTHONDONTWRITEBYTECODE=1 /Users/sanewu/analytics/.venv/bin/python src/run_evaluation.py
PYTHONDONTWRITEBYTECODE=1 /Users/sanewu/analytics/.venv/bin/python src/run_sampling.py
```

- `src/evaluation.py`: faithful idealized post-LN single-head A/B/C comparisons, exact causal/full attention and prefix-mean surrogate, fixed-input vs free-rollout diagnostics, hand-designed labeled retrieval stress task.
- `src/run_evaluation.py`: paired 3-layer synthetic evaluation and retrieval experiment; 6 model replicates, 144 layer/length/mask/replicate records; 1,280 retrieval episodes across paired distractor conditions.
- `src/rejection_sampling.py`: lazy row-access sampling without an explicit partition function; testable assumptions.
- `results/layerwise.csv`, `results/layerwise.json`, `results/retrieval.csv`, `results/summary.json`, `results/evaluation_tables.md`, `results/sampling.csv`: full reproducible results.
- `results/test_run.txt`: 17 new unit tests (all passed). Existing mean-pooling follow-up independently passed its 17 tests after import.

No package installation, checkpoint download, shared document update, commit or push was made. Python `3.14.6` / NumPy `2.5.1` were already installed in `~/analytics/.venv`.

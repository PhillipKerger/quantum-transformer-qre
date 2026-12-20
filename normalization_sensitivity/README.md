# Phase 9 — normalization sensitivity and attention temperature

Frozen GPT-2-family diagnostic extending Phase 8, not a quantum simulator. Compare input/weight Frobenius (F) versus spectral (S) normalization (FF, FS, SF, SS), and a scalar multiplier `t` of the stock attention logits (`0` = causal mean, `1` = native). Each prediction uses a separately supplied prefix and its held-out target; the original Phase 8 anchors are reused without resampling.

## Reproduction

From this directory, with the existing Phase 8 PyTorch environment and pretrained assets:

```bash
# One-time download (network required); caches excluded from git.
./download_gpt2.sh
# Tests
PYTHONDONTWRITEBYTECODE=1 ../pretrained_evaluation/.venv/bin/python -m unittest discover -s src -p 'test_*.py' -v
# Choose unused run names: runner deliberately refuses to overwrite runs.
PYTHONDONTWRITEBYTECODE=1 ../pretrained_evaluation/.venv/bin/python src/run_sweep.py --model distil --documents 20 --lengths 64,256,512 --batch 4 --run-name distil20_repro
PYTHONDONTWRITEBYTECODE=1 ../pretrained_evaluation/.venv/bin/python src/run_sweep.py --model gpt2 --documents 20 --lengths 64,256,512 --batch 4 --run-name gpt220_repro
PYTHONDONTWRITEBYTECODE=1 ../pretrained_evaluation/.venv/bin/python src/repair_audit.py --run distil20_repro
PYTHONDONTWRITEBYTECODE=1 ../pretrained_evaluation/.venv/bin/python src/repair_audit.py --run gpt220_repro
MPLCONFIGDIR=/tmp/qc-mpl /Users/sanewu/analytics/.venv/bin/python src/analyze.py --runs distil20_repro gpt220_repro --output comparison_repro
```

Existing results are under `results/distil20`, `results/gpt220`, and `results/comparison`. `paired.csv` contains per-target outcomes, `norm_head_diagnostics.csv` contains per-layer/head scales and errors, `summary.json` contains paired document bootstrap intervals (3,000 resamples, descriptive), and `repair_audit.*` records the centered-score necessary-condition check. `config.json` records hashes, versions and stock parity. `results/comparison/tables.md` and the PNG/PDF illustrate the tradeoff. Read `docs/10_normalization_sensitivity.md` for interpretation, caveats, and proposed next step.

The asset download script records checkpoint revision and hashes; only local files are used for evaluation. A rerun from a later remote model revision need not be identical; consult the run's config for the pinned revision. No original source, resource ledger, or physical-resource estimate is changed by this experiment.

## Refined N=256 grid

```bash
GRID='0,1e-7,1e-6,1e-5,1e-4,0.001,0.0015,0.002,0.00225,0.0025,0.00275,0.003,0.005,0.01,0.03,0.05,0.075,0.1,0.15,0.2,0.35,0.5,0.65,0.7,0.725,0.75,0.775,0.8,0.825,0.85,0.875,0.9,0.925,0.95,0.975,1'
for m in distil gpt2; do
  PYTHONDONTWRITEBYTECODE=1 ../pretrained_evaluation/.venv/bin/python src/run_sweep.py --model "$m" --documents 20 --lengths 256 --grid "$GRID" --batch 4 --run-name "${m}_refined256_repro"
  PYTHONDONTWRITEBYTECODE=1 ../pretrained_evaluation/.venv/bin/python src/repair_audit.py --run "${m}_refined256_repro"
done
MPLCONFIGDIR=/tmp/qc-mpl /Users/sanewu/analytics/.venv/bin/python src/analyze.py --runs distil_refined256_repro gpt2_refined256_repro --output comparison_refined256_repro
MPLCONFIGDIR=/tmp/qc-mpl /Users/sanewu/analytics/.venv/bin/python src/plot_threshold_detail.py --runs distil_refined256_repro gpt2_refined256_repro --output comparison_refined256_repro
```

The existing refined runs are `results/distil_refined256`, `results/gpt2_refined256`, and `results/comparison_refined256`. They each contain 800 condition records on the same 20 anchors. The refinement confirms a large separation between the observed utility and emulation operating points.

# Scaled-attention mean surrogate: first follow-up

Read `docs/06_mean_pooling_followup.md`, then `results/pilot_tables.md`.

This additive follow-up derives attention-output error bounds, a stronger inverse-N specialization under explicit input-loading assumptions, a sufficient post-LayerNorm stability certificate, and a full-block counterexample to unconditional normalized-state closeness. It includes a synthetic, reproducible classical pilot, not a pretrained LLM evaluation.

## Run

```bash
python -m unittest discover -s src -p 'test_*.py' -v
python src/run_experiments.py
```

Dependencies: NumPy and Matplotlib. `unittest` is included with Python. The numerical run uses seed 20261219.

## Contents

- `docs/06_mean_pooling_followup.md`: full analytic report and limitations.
- `src/mean_pooling.py`: attention, bounds, prefix means, full-block certificates and counterexample.
- `src/test_mean_pooling.py`: 17 independent correctness/regression tests.
- `src/run_experiments.py`: synthetic pilot and figure/table generation.
- `src/verify_and_package.py`: final checks, SHA-256 manifest and portable ZIP creation.
- `results/`: CSVs, JSON, a generated table, and a PNG/vector-PDF figure.
- `latex/mean_pooling_followup.tex`: standalone mathematical summary.

The compiled four-page summary is `results/mean_pooling_followup.pdf`. To rebuild it after regenerating experiments, run `tectonic --only-cached --outdir ../results mean_pooling_followup.tex` from `latex/` (requires cached LaTeX resources). The full figure is supplied separately so its labels remain readable.

## Integration

Original repository: `/Users/sanewu/Desktop/Quantum Computing/quantum-transformer-qre`, reference HEAD `3f242993745c4d7f8be2bd4a5be0e0c76f58043b`.

The original repository and Overleaf were not modified. The Desktop folder was readable but rejected writes in this session. This package lives in the permitted QC workspace. To add it from your own Terminal without replacing any existing project files:

```bash
cp -Rn '/Users/sanewu/Documents/ChatGPT/QC/mean_pooling_followup' '/Users/sanewu/Desktop/Quantum Computing/quantum-transformer-qre/'
```

No automatic commit, push, email, or shared-document edit was performed. Run the package's own tests from its directory; its modules have no dependency on the old resource estimator.

The numerical conclusions are conditional and deliberately limited. In particular, attention near uniformity does not by itself guarantee a close final quantum state, and a chosen exponential LCU bound does not prove a universal exponential repair cost.

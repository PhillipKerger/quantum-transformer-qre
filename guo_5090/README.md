# Depth, width and paired training in a single-head Guo block

The [protocol](methods.md) describes the classical equations, controlled
recall and counting tasks, matched initialization, training and evaluation.
A common Frobenius scale is used over the whole sequence in each layer.
The mask remains causal. The [CPU tests](test_model.py) compare the PyTorch
block to [the existing NumPy code](../classical_evaluation/src/evaluation.py).

## Reproduction

Use the repository root and the PyTorch environment from
[training_5090](../training_5090/README.md). The pilot and study require
CUDA. The unit tests run on CPU. The report uses only Python and NumPy.

```sh
python -m unittest guo_5090.test_model guo_5090.test_report -v
python guo_5090/study.py --pilot
python guo_5090/study.py
python guo_5090/report.py
```

Use `--results DIRECTORY` on all three scripts to write a fresh replication.
By default the GPU study verifies and skips completed runs in `results/`.
The local final weights default to `tmp/guo_5090/` under the repository
root. Set `--checkpoints DIRECTORY` to keep a separate model collection.
The study restarts interrupted runs from initialization. The source hash
covers the design, block, audit, GPU runner and shared training dependencies.
Training on GPU can vary slightly between executions.

## Outputs

* [Pilot timings](results/pilot.json) include the deepest and widest case
  as a separate device-memory check.
* [Summary tables](results/tables.md) and [the grid](results/grid.csv)
  contain three-seed means and ranges.
* [Scores](results/scores.csv) give per-seed FP32 task outcomes, agreement
  with the native and exact Guo laws, and FP32 vs FP64 discrepancies.
* [Sensitivity](results/sensitivity.csv) uses FP64 for initialization and
  both trained models. Rows compare a frozen swap to the exact Guo trajectory
  on that model's own weights. The worst-episode columns pair a trajectory's
  maximum final-query trace distance with both minimum residual norms
  anywhere along that episode. Empty fixed-input fields denote a comparison
  collected only for the two approximation rules.
* Each run writes a JSON record of optimization, timing, environment and
  digests alongside an NPZ archive. Logits have axes episode, inference rule,
  class. The archive stores rule names, synthetic targets, the all-episode
  FP32 logits and the initial and final FP64 audit logits. The two audit
  statistics arrays have axes episode, layer, metric, indexed by `columns`.
  Metric suffixes `last`, `mean`, `min` and `max` refer to token rows within
  each episode and layer. No checkpoint files are needed to rerun the report.

# Depth, width and paired training in a single-head Guo block

**Aligned recall stayed near chance under Guo's score rule with a global
Frobenius scale, even with a working key matcher at initialization.**
With the same starting parameters and data, the standard score rule
reached 99.87% accuracy across the grid. The Guo-trained models learned
counting in 17 of 18 width–depth combinations. This separates the
difficulty of selecting one value from that of estimating a proportion.

The [protocol](methods.md) describes the classical equations, controlled
recall and counting tasks, matched initialization, training and evaluation.
A common Frobenius scale is used over the whole sequence in each layer.
The mask remains causal. The [CPU tests](test_model.py) compare the PyTorch
block to [the existing NumPy code](../classical_evaluation/src/evaluation.py).

![Accuracy for matched training and reciprocal attention swaps, followed by trace distances for mean and Taylor rollouts](results/depth.png)

[Vector figure for the manuscript](results/depth.pdf) ·
[Tables and three-seed ranges](results/tables.md) ·
[Per-seed scores](results/scores.csv)

## Training and frozen swaps

We trained 216 models with widths 64, 128 and 256, depths 1 through 32
in powers of two, two tasks, two score rules and three paired seeds.
Each column below averages the same 18 architectures and three seeds.
Each task uses a fixed set of 2,048 held-out length-256 episodes. Arrows
in panel A indicate that we changed attention in every layer **after**
training. All weights, including the input representation and readout,
stay fixed during a swap.

| Training rule | Evaluation rule | Recall accuracy | Recall NLL | Counting accuracy | Counting NLL |
|---|---|---:|---:|---:|---:|
| Standard | Standard | 99.87% | 0.00185 | 93.18% | 0.159 |
| Guo | Guo | 6.03% | 2.775 | 95.82% | 0.105 |
| Standard | Guo | 6.38% | 9.320 | 25.68% | 10.876 |
| Guo | Standard | 6.07% | 2.775 | 24.84% | 14.909 |

* **Selection.** Across architectures, the three-seed mean recall accuracy
  ranged from 5.79% to 6.32% for Guo and 97.71% to 100% for standard.
  Uniform guessing gives 6.25% and NLL ln(16) ≈ 2.773 nats. As a
  post-hoc check on the saved logits, 40 of 54 Guo recall models predicted
  the same class on every episode. The input already places the key beside
  its value and the initialized first layer scores the matching pair highest.
  These results concern selection with that binding supplied.
* **Counting.** All 51 Guo runs outside the widest, deepest setting got
  every episode right. At width 256 and depth 32, all three seeds predicted
  only two classes and achieved 24.71% each. The final training losses
  remained at 1.88–1.91 nats. Standard training also struggled at width 256,
  averaging 27.59% at depth 16 and 49.67% at depth 32, with the latter
  spanning 24.37–99.95%. The fixed optimization schedule was unreliable
  there. These cells drive the difference in grid-average counting accuracy.
* **Adaptation.** Swapping a trained counting model's score rule in either
  direction often ruined accuracy. Training directly with the Guo rule
  usually succeeded. A frozen swap alone can therefore overstate what a
  model trained with that rule will lose.

## How closely do mean and Taylor track exact Guo attention?

Panel B compares the final query's hidden direction after replacing
attention in every block. Each rollout uses its own preceding states.
The reference always uses exact Guo softmax on the **same** weights.
The following are maxima across both tasks, architectures, seeds and
32 audited episodes in FP64. Each column takes its own maximum.

| Weights | Replacement | Final-query trace distance | Predictive TV | Trace distance over all rows and layers |
|---|---|---:|---:|---:|
| Initial | Mean | 8.94e−6 | 7.35e−7 | 1.15e−5 |
| Initial | Taylor | 1.91e−10 | 1.57e−11 | 2.13e−10 |
| Guo-trained | Mean | 1.71e−4 | 3.54e−7 | 5.69e−4 |
| Guo-trained | Taylor | 1.07e−9 | 6.43e−12 | 1.07e−9 |
| Standard-trained | Mean | 1.11e−4 | 4.77e−4 | 1.54e−2 |
| Standard-trained | Taylor | 7.45e−10 | 3.49e−9 | 2.95e−8 |

**Local and accumulated errors can differ.** At width 256 and depth 32,
the standard-trained counting model with seed 1702 reached a signed-vector
L2 error of 0.0154 at layer 18 under the mean rollout. Replacing only one
block on exact Guo inputs gave a maximum of 2.35e−5 in that model.
The final-query trace distance was at most 1.56e−11. Both residual
margins stayed above 0.57 on the exact path. A small final error can
hide substantially larger intermediate deviations.

**Precision limits the interpretation.** Across all 216 checkpoints and
2,048 episodes each in FP32, Taylor never changed Guo's top prediction.
The mean changed it once on standard-trained counting weights, with both
predictions wrong. The FP64 audit is the basis for the small-error
comparisons. On Guo-trained recall weights the average discrepancy between
FP32 and FP64 Guo predictions was 6.95e−9 in TV, larger than the maximum
audited Taylor TV. The dotted line marks machine epsilon at one for FP64,
a scale reference without a numerical error guarantee. Distances near 10⁻¹⁶ can
reflect rounding. Small errors on models with nearly constant predictions
also say little about useful computation.

This supports a classical approximation for the studied blocks and
inputs. The grid does not establish an impossibility theorem for selection,
a depth-uniform simulation guarantee, or a cost comparison with quantum
circuits. Different depths have separately trained weights and different
initialization scales. Each point in panel B summarizes a different
set of trained models.

## Reproduction

Use the repository root and the PyTorch environment from
[training_5090](../training_5090/README.md). The pilot and study require
CUDA. The unit tests run on CPU. The report uses only Python and NumPy.
The figure uses Matplotlib on CPU. All 216 measured runs took 27.6 minutes
in total on the RTX 5090, excluding pilot, startup and cleanup. Peak device
memory allocated by PyTorch was 3.48 GiB.

```sh
python -m unittest guo_5090.test_model guo_5090.test_report -v
python guo_5090/study.py --pilot
python guo_5090/study.py
python guo_5090/report.py
python guo_5090/plot.py
```

Use `--results DIRECTORY` on the study, report and plot scripts to write a fresh replication.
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

# Score radius, value cancellation and language-model scale

This study connects three questions about normalized attention. Does
training at the largest allowed row norm restore retrieval? Can a signed
combination amplify the residual signal? How do the language-model
gaps change with width and depth? The [design and formulas](methods.md)
specify the comparisons and the limits of their interpretation.

### A small signal can still encode the answer

In the [balanced construction](methods.md#an-explicit-balanced-example)
both softmax and Taylor retrieve the right class in exact arithmetic.
At 65,537 visible tokens the top-two class gap is only **1.20 × 10⁻¹⁰**.
The direct GPU FP32 reduction retrieved 3 of 16 classes. Subtracting
the zero-sum component analytically recovered 16 of 16 even in BF16.
Adding independent noise with standard deviation 10⁻⁶ to the exact
output dropped accuracy to 6.08%, close to the 6.25% chance level.
The construction uses increasing width and reads out attention directly.
It shows why a bound on attention flatness alone cannot rule out retrieval.

![Balanced retrieval, rounding and noise](results/witness.png)

## Reproduction

Run from the repository root in the [matched training](../training_5090/README.md)
environment. Keep the previous FF, mean, standard and SS final checkpoints
and their matching logs in `tmp/trained/` and `tmp/tight_models/`.
The [tighter study](../tight_5090/README.md) documents the SS solver.
These four controls × four tasks × three seeds account for 48 reused
fits. The 198 new checkpoints live under `tmp/boundary_models/`.
No checkpoints, corpus tokens or generated text are part of the report.

```sh
python -m unittest discover -s boundary_5090 -p 'test*.py' -v
python boundary_5090/witness.py --cpu-test
python boundary_5090/study.py --pilot
python boundary_5090/witness.py
python boundary_5090/study.py
python boundary_5090/assess.py
python boundary_5090/report.py
python boundary_5090/figures.py
```

The [throughput pilot](results/pilot.json) times 22 language-model or
60 synthetic updates after ten warmup steps at each length. The training
runner resumes at fit boundaries. The evaluator checks the parameter
digest before using each checkpoint. Use a fresh output and checkpoint
directory when changing the training or evaluation source.

For a partial run use `--groups` on the training, evaluation and reporting
commands. Groups are `radius`, `escape`, `precision`, `language` and
`scale`. Add `controls` on the last two commands to include the reused fits.
Reporting a subset should also specify `--output` with a separate folder.
The [sequential driver](../experiments_5090.py) does this automatically.

## Reading the data

The report runs on CPU with NumPy alone. The numeric archives under
`results/raw/` contain per-episode or per-article totals, training traces,
diagnostics and numerical checks. Scores are NLL in nats, accuracy,
total variation and top-1 changes. Each archive contains the field order.
The diagnostic batch sizes are 16 for language modeling and the smaller
of 256 and 65,536 divided by context length for synthetic tests.

* `runs.csv`, `learning.csv` and `runtime.csv` hold the training audit,
  learning curves and device timings. `reused` marks prior training.
* `metrics.csv` and `summary.csv` give individual fits and three-seed
  summaries. A change is relative to the trained rule on the same weights.
  Reported top-1 counts sum over all three fits.
* `paired.csv` compares independently trained models with the same
  initialization. `swaps.csv` holds within-fit substitutions. Both use
  the same 10,000 paired article draws conditional on the three fits.
* `diagnostics.csv` describes underlying attention, gain and magnitude.
  `precision.csv` and `perturbations.csv` have matching seed-level files.
  `witness.csv` is a separate analytical construction.
* `language.tex` and `retrieval.tex` are LaTeX table fragments.
  R0125, R025 and R05 denote radii 0.125, 0.25 and 0.5, respectively.
  d10w512 denotes ten layers of width 512.

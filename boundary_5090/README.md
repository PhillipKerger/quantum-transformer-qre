# Score radius, value cancellation and language-model scale

This study connects three questions about normalized attention. Does
training at the largest allowed row norm restore retrieval? Can a signed
combination amplify the residual signal? How do the language-model
gaps change with width and depth? The [design and formulas](methods.md)
specify the comparisons and the limits of their interpretation.

## Where retrieval returns

**Without a signed correction, aligned retrieval stayed near chance
through radius one.** Increasing the radius from 1 to 4 raised accuracy
from 6.10% to 85.03%. With the earlier numerical spectral scales (SS),
subtracting the uniform head and amplifying the difference recovered
86.72%. On the same weights a first-order Taylor rule preserved that
recovery. A mean substitution removed it.

![Radius, alignment and sensitivity to noise](results/retrieval.png)

Each point is a three-seed mean, with vertical lines for seed ranges.
Panel A shades the region satisfying the necessary score-row bound.
The aligned condition sets the initial key map equal to the query map,
then trains them independently. The paired condition supplies the same
key-value binding but starts with independent maps. Panel B uses the
128-episode precision subset and four paired noise draws per seed.

| Training rule | Paired | Aligned | Aligned with Taylor | Aligned with mean |
|---|---:|---:|---:|---:|
| Standard | 67.95% | 99.98% | 6.77% | 6.46% |
| R1 | 6.18% | 6.10% | 6.10% | 6.12% |
| R2 | 6.25% | 21.06% | 17.51% | 6.07% |
| R4 | 5.97% | 85.03% | 42.42% | 5.94% |
| R8 | 5.92% | 98.76% | 22.25% | 6.41% |
| R1center | 5.58% | 50.75% | 42.58% | 6.38% |
| FFgain | 6.32% | 45.95% | 45.95% | 5.86% |
| SScenter | 6.20% | 13.28% | 13.25% | 6.04% |
| SSdiff | 6.56% | 16.93% | 16.89% | 6.30% |
| SSgain | 6.33% | 86.72% | 86.67% | 6.12% |

These [length-256 tests](results/retrieval.tex) use 2,048 held-out
episodes per seed. Chance is 6.25%. Every trained rule scored 100%
on the eight-class counting control at this length. Taylor is guarded
for standard attention and radii greater than one. The changes there
measure the effect of the guarded substitution. The results depend on
initialization and the training schedule. The unaligned paired runs
show substantial variation between seeds even at high radii.

### How much amplification?

The modified SSgain block multiplies the signed difference by t² and
a learned per-head factor. At t = 256 its average probe multiplier
was 59,254. The underlying softmax put an average maximum of 0.3911%
on a key, close to the uniform 0.3906%. The three seeds obtained
83.89–89.40% aligned accuracy. Taylor changed three of 6,144 choices
and gave 0.000557 predictive TV. Replacing both terms by the mean
zeroed the branch and gave 0.929 TV. Independent FP32 training
also recovered 86.49%.

The recovery depended on aligned initialization and weakened at longer
contexts. SSgain accuracy at lengths 64, 128, 256, 512 and 1,024 was
99.98%, 98.99%, 86.72%, 53.21% and 29.26%. The longest two lengths
extrapolate beyond training. On the precision subset, adding noise
with component standard deviation 10⁻⁴ times the visible value RMS
before amplification lowered accuracy from 86.46% to 40.17%.
At 10⁻² it was 6.38%. These interventions change the architecture
and the error budget. Guo's original block lacks this explicit gain.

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

## Language modeling at 40M parameters

At fixed training order and token budget, SSgain recovered **39.0%**
of the SS loss gap to standard attention. Its remaining gap was 0.4106
nats per token (paired 95% article interval 0.3915–0.4338). The three
individual seed gaps were 0.4055, 0.4110 and 0.4153. The comparisons
use 322,009 test targets across 60 WikiText-103 articles per seed.

| Trained rule | Nats/token | Perplexity | Taylor TV | Mean TV |
|---|---:|---:|---:|---:|
| Mean | 3.95124 | 52.00 | 0 | 0 |
| FF | 3.95175 | 52.03 | 0.000030 | 0.00113 |
| SS | 3.94913 | 51.89 | 0.000272 | 0.01790 |
| **SSgain** | **3.68665** | **39.91** | **0.001012** | **0.60945** |
| R1 | 3.82913 | 46.02 | 0.02522 | 0.16996 |
| R4 | 3.62462 | 37.51 | 0.20312 | 0.42186 |
| R8 | 3.44381 | 31.31 | 0.37918 | 0.52621 |
| R16 | 3.32408 | 27.77 | 0.51705 | 0.59417 |
| Standard | 3.27608 | 26.47 | 0.55955 | 0.61452 |

![Held-out loss above standard and predictive errors on fixed weights](results/boundary.png)

Intervals resample articles, holding the three fitted seeds fixed.
Some are narrower than the plotting symbols. The TV columns refer to
frozen replacements. For R4, R8, R16 and standard, Taylor rescales
each row where necessary to preserve positivity. This guard uses
the observed minimum score, unlike the conservative Cauchy guard
in the earlier temperature study. At R16, the guard was active on
94.9% of the final rows in the diagnostic batch.

### A mean replacement loses information that Taylor preserves

On SSgain, Taylor changed 1,441 of 966,027 top predictions. Its NLL
change was +0.000010 nats per token, with a paired 95% interval of
−0.000002 to +0.000020. The mean changed 692,784 top predictions
and increased NLL by 1.7623. The mean substitution here removes the
signed attention branch, unlike training a mean model from scratch.
The modified block can exploit a nonuniform signal that is well
approximated by a first-order term.

On two numerical-check windows per seed, stable FP32 inference differed
from FP64 by 0.00000088 TV. Subtracting the two FP32 averages directly
gave 0.0040 TV, larger than the FP64 Taylor effect of 0.00097.
Adding pre-gain noise at 10⁻⁶ times the value RMS gave 0.023 TV and
at 10⁻⁴ gave 0.720. These perturbation checks use a small subset and
do not estimate hardware error rates.

## Scaling at a fixed token budget

**Every model improved with scale, and the gap to standard attention
persisted.** All training runs used 100,663,296 targets. Each cell below
averages three final checkpoints. FF uses Frobenius bounds on the
causal input and shared per-head projection weights. R1 sets each
nonzero score row to unit Euclidean norm. The last column subtracts
standard NLL from R1 NLL on paired articles, in nats per token.

| Layers × width | Parameters | FF perplexity | R1 perplexity | Standard perplexity | R1 gap [95% interval] |
|---|---:|---:|---:|---:|---:|
| 6 × 256 | 8.92M | 72.64 | 65.85 | 37.99 | 0.5501 [0.5242, 0.5768] |
| 10 × 256 | 12.07M | 67.48 | 61.87 | 35.59 | 0.5531 [0.5266, 0.5812] |
| 6 × 512 | 27.28M | 57.44 | 49.83 | 28.21 | 0.5690 [0.5420, 0.5968] |
| 10 × 512 | 39.87M | 52.03 | 46.02 | 26.47 | 0.5531 [0.5252, 0.5816] |
| 14 × 768 | 111.72M | 44.06 | 39.20 | 22.94 | 0.5357 [0.5083, 0.5647] |

![Loss and frozen attention substitutions over five model sizes](results/scale.png)

Increasing depth from 6 to 10 layers changed the R1 gap by +0.0030
nats at width 256 and −0.0160 at width 512. The largest point changes
both dimensions. Across all five sizes, the FF loss gap ranged from
0.6400 to 0.7112 nats. In all 15 shape-seed pairs standard attention
had the lowest NLL, R1 came second and FF came third.
Neither the training compute nor the number of
tokens per parameter is constant. The [paired intervals](results/paired.csv)
condition on the three fits and do not establish an asymptotic trend.

At 111.72M parameters Taylor produced 0.0000171 predictive TV on FF
and 0.0268 on R1. A mean substitution gave 0.00111 and 0.1804,
respectively. The R1 Taylor substitution changed 3.99% of top tokens.
Replacing R1 by Taylor increased NLL by 0.01267 nats per token
(paired 95% interval 0.01204–0.01329). The corresponding change
on FF was −0.00000072. Here the higher-order terms mattered more
to the model trained at unit radius.

[LaTeX model table](results/language.tex) · [All metrics](results/summary.csv) ·
[Within-model intervals](results/swaps.csv) · [Fit audit](results/runs.csv)

Vector figures for the manuscript include [scaling](results/scale.pdf),
[the 40M comparison](results/boundary.pdf), [retrieval](results/retrieval.pdf)
and [the balanced example](results/witness.pdf).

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

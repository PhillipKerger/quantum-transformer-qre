# Does tighter normalization restore selective attention?

**No recovery of selective retrieval was visible under this training
budget.** In the 40M language model, tightening both norms raised the
median score multiplier 69-fold relative to Frobenius bounds on the
same inputs and weights. It recovered only **0.39% of the loss gap**
between Frobenius-normalized and standard attention. A first-order
Taylor substitution remained much closer to the fitted model's
predictions than a running mean.

The study varies the score denominator in the [earlier training study](../training_5090/README.md)
based on [Guo et al., Theorem S9](https://arxiv.org/pdf/2402.16714v3#page=24).
The first letter denotes the causal input norm and the second the common
per-head Q/K/V weight norm. F means Frobenius. S means a **numerical
upper estimate of the spectral norm**. The models are classical causal
adaptations of the attention rule. The experiment supports claims
about these score scales, data and training budgets. It does not prove
a universal expressivity limit or efficient classical simulation of
arbitrary quantum transformers.

## WikiText-103

Each law uses three matched seeds, 39,867,392 parameters and 100,663,296
training targets per seed. The first two numeric columns evaluate the
trained softmax. The last two are average total variation (TV) in the
full predictive distribution when every attention layer is replaced
while keeping the weights frozen. Each seed covers all 322,009 test
targets across 60 articles.

| Trained rule | Nats/token | Perplexity | Linear swap TV | Mean swap TV |
|---|---:|---:|---:|---:|
| FF | 3.95175 | 52.03 | 0.000030 | 0.001125 |
| FS | 3.95162 | 52.02 | 0.000064 | 0.002416 |
| SF | 3.95074 | 51.97 | 0.000065 | 0.009374 |
| SS | 3.94913 | 51.89 | 0.000272 | 0.017895 |
| 0.031 × standard | 3.41079 | 30.29 | 0.559005 | 0.596499 |
| 0.125 × standard | 3.34450 | 28.35 | 0.570450 | 0.600033 |
| 0.750 × standard | 3.28031 | 26.58 | 0.590703 | 0.610334 |
| Standard | 3.27608 | 26.47 | 0.596153 | 0.614521 |

A separately trained running mean had perplexity 52.00. The SS minus
FF loss difference was −0.00261 nats/token (paired 95% article interval
−0.00320 to −0.00206). The SS minus standard difference remained
**+0.67305** (0.64471 to 0.70065). The [intervals](results/paired.csv)
hold training seeds fixed. Each seed showed the same ordering.

Under SS, first-order Taylor changed **408 of 966,027** top-token choices
(99.958% agreement). Mean changed 27,523. Their respective loss increases
were 0.000017 and 0.00318 nats/token. This distinction matters even when
the separately trained mean and SS models have similar test losses.

![WikiText loss gaps and prediction changes](results/language.png)

### How much do the spectral estimates matter?

In a one-window-per-checkpoint [numerical check](results/precision.csv)
the SS squared input estimates overshot the exact spectral values by
11.1% at the 95th percentile and 26.6% at worst. Roundoff also produced
tiny undershoots (below 0.00004% in magnitude). It would be misleading
to describe this training run as exact spectral normalization.

We therefore ran a [separate FP64 inference check](results/direct_summary.csv)
with direct eigensolves at every prefix of the first 256-token window in
each of the 60 test articles. Holding the three SS models fixed, direct
spectral softmax gave **3.68542** nats/token versus **3.68565** for the
training estimators on these same 46,080 predictions. With direct spectral
scales on its own path, Taylor had TV **0.000732** relative to direct
spectral softmax and changed 34 top choices. This checks the sensitivity
of inference on article openings. Training with exact spectral gradients
is an open question.

## Selective retrieval versus global counting

Accuracy at 256 tokens averages three seeds and 2,048 fresh examples per
seed. Each retrieval input encodes 64 explicit pairs with perfectly
balanced values. Chance is 6.25%. The aligned task gives query and key
weights the same initialization, then allows independent updates.

| Trained rule | Paired recall | Aligned recall | Counting |
|---|---:|---:|---:|
| FF | 5.94% | 5.71% | 100% |
| FS | 6.15% | 5.91% | 100% |
| SF | 5.91% | 5.81% | 100% |
| SS | 6.25% | 5.89% | 100% |
| 0.031 × standard | 5.89% | 6.10% | 100% |
| 0.125 × standard | 5.63% | 99.90% | 100% |
| 0.750 × standard | 68.54% | 99.95% | 100% |
| Standard | 67.95% | 99.98% | 100% |

The independent-initialization mean masks large seed variation. At
0.750 ×, the individual paired accuracies ranged from 5.62% to 100%.
At 0.125 ×, **all** aligned runs reached at least 99.8%. The grid
locates a transition for this particular task and optimizer. It does
not identify a universal critical temperature. The [full table](results/retrieval.tex)
includes all fractions and both extrapolation lengths.
At 1,024 tokens the aligned task still gave **87.47%** at 0.125 ×,
compared with **6.07%** for SS and **76.84%** for standard attention.

![Retrieval and counting accuracy with seed ranges](results/retrieval.png)

## Small fixed multipliers behave differently

With a trainable projection, a fixed scale leaves room to increase query
and key magnitudes. In the LM's [last-position diagnostics](results/diagnostics.csv),
SS gave a mean maximum attention probability of 0.00392 at 256 tokens,
close to uniform (0.00391). At just 0.031 × standard, it was 0.242.
For that multiplier, 94.5% of the sampled rows had at least one negative
unguarded first-order weight. Outside the four constrained laws, the
linear swap therefore uses a positivity guard that also changes the
effective scale. Its large TV cannot rule out other approximations.

The [resource estimates](results/resources.csv) depend strongly on
the encoding. At ε = 0.001 the SS matrix LCU schedule has a median
35 score-block calls per probed LM row. At 0.031 × the estimated
log₁₀ count is 1,376 under SS matrix access, but 3.92 under the
centered direct-diagonal schedule. These are conditional budgets for
different primitives. They exclude producing the encodings and
end-to-end inference. They cannot establish a quantum lower bound.

## Reproduction

The [protocol](methods.md) gives the algorithms, matching, selection of
LM fractions, uncertainty calculation and interpretation. Numerical
archives contain the training records, diagnostics and per-window or
per-example outcomes. Weights, source texts and token IDs stay local.

Rebuild the summaries from [raw archives](results/raw/) on CPU with
NumPy and Matplotlib. The [LaTeX LM table](results/language.tex) and
[retrieval table](results/retrieval.tex) use booktabs.

```bash
python tight_5090/report.py
python tight_5090/diagnostics.py
python tight_5090/tables.py
python -m unittest tight_5090.test_results
```

To train afresh, use the [original training environment](../training_5090/README.md#reproduce)
and run the following from the repository root. Reuse the original
baseline checkpoints if already present. Use a fresh output directory
when changing code, seeds or data.

```bash
python -m unittest tight_5090.test_norms
python training_5090/textdata.py --download
python training_5090/train.py --tasks paired aligned count lm
python tight_5090/study.py --pilot --results tmp/tight_replay
python tight_5090/study.py
python tight_5090/study.py --tasks lm --modes FS SF SS t031 t125 t750
python tight_5090/assess.py --results tmp/tight_replay
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tight_5090/exact.py --results tmp/tight_replay
python tight_5090/report.py --results tmp/tight_replay
python tight_5090/diagnostics.py --results tmp/tight_replay
python tight_5090/tables.py --results tmp/tight_replay
```

The [pilot](results/pilot.json) projected 101 minutes of LM optimization.
On one RTX 5090 the 90 synthetic fits took 6 min 37 s and the 18 LM fits
took 1 h 42 min 52 s including checkpoint writes. Another 36 matched
controls came from earlier runs. The [run log](results/runs.csv) separates
training from evaluation times and identifies all reused controls.
The per-run evaluation times sum to another 9 min 25 s. The
supplementary FP64 audit took 16 min 16 s on CPU, partly overlapping
the GPU workload.

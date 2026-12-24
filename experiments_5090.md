# On limitations and classical simulability of quantum transformer architectures

**The experiments separate retrieval from approximation.** A single-head
Guo block with global Frobenius scaling learned counting and stayed near
chance on aligned recall. A modified multi-head decoder recovered much
of the recall by subtracting the uniform component and amplifying the
remainder. A classical first-order approximation preserved that recovery.
Replacing attention by a mean erased it.

## Six experiments on one RTX 5090

### 1. Saturating the score-row constraint

In the [radius sweep](boundary_5090/README.md#where-retrieval-returns),
length-256 aligned recall rose from 6.10% at radius one to 21.06% at
two, 85.03% at four and 98.76% at eight. The last three exceed the
necessary unit-row bound. For the 40M language model, moving from
radius one to sixteen reduced test perplexity from 46.02 to 27.77.
Standard attention reached 26.47. Bounding each row individually is
a relaxation of a matrix norm constraint.

### 2. Recovering a weak selection signal

[Cancellation and amplification](boundary_5090/README.md#how-much-amplification)
raised aligned recall from 5.89% to 86.72% with the earlier numerical
spectral bounds. On those weights Taylor scored 86.67% and uniform
attention scored 6.12%. The model used a signed difference with an
explicit squared-prefix-length multiplier and a learned gain. Accuracy
declined to 29.26% at 1,024 tokens. With independent query and key
initialization, the same modification achieved only 6.33% at 256 tokens.

On WikiText-103 the modification recovered 39.0% of the 40M loss gap
to standard attention. Taylor changed 0.15% of top tokens and a mean
replacement changed 71.71%. An [analytical example](boundary_5090/methods.md#an-explicit-balanced-example)
isolates a retrieval signal whose margin decays as inverse squared length.

### 3. Autoregressive fidelity on two pretrained checkpoints

The [Qwen3-4B and Gemma 4 E4B study](rollout_5090/README.md) compares
continuation distributions after normalizing projected queries and
keys in every layer. With 4,096 prompt tokens and 1,024 generated
tokens, estimated path TV was 0.0216 for Taylor and 0.1731 for mean
on Qwen. Gemma gave 0.0018 and 0.0341. Paired comparisons favored
Taylor for both initial lengths on both models.

These are approximations to the **modified** reference. Its greedy
continuations were highly repetitive. Each prompt contributed one
sampled path. The [earlier Qwen](qwen_5090/scale/README.md) and
[Gemma](gemma_5090/README.md) studies separately test the intervention
against the native checkpoints.

### 4. Depth and error propagation in the Guo block

The [single-head comparison](guo_5090/README.md) uses the classical
target in [Guo et al., Appendix B](https://arxiv.org/pdf/2402.16714v3#page=18)
with a global Frobenius scale, a causal mask, two residuals and ideal
post-normalization. Across 18 width and depth settings, aligned recall
averaged 6.03% under Guo scaling and 99.87% under standard scaling.
Chance is 6.25%. Guo counting was perfect at 17 settings. Both training
rules struggled on counting in the largest setting. The [FP64 audit](guo_5090/results/tables.md)
tracks hidden directions as well as the output distribution.

### 5. Classical sampling and cached summaries

At 131,072 tokens under direct spectral normalization, a tight bound
required 1.000045 proposals per accepted index on average. After 15,625
accepted draws, relative vector RMS error was still 5.31%. A cached
first-order estimate reached 1.45 × 10⁻¹¹. The [measurements](sampling_5090/results/summary.md)
separate preprocessing from repeated queries. This is a test of first-layer
final rows on ten long books, extrapolated beyond training length.

### 6. Language-model width and depth

The [five-size comparison](boundary_5090/README.md#scaling-at-a-fixed-token-budget)
uses identical training targets and paired initialization within each
architecture. From 8.92M to 111.72M parameters the unit-radius deficit
remained between 0.536 and 0.569 nats per token. At the largest size
perplexities were 44.06 for Frobenius normalization, 39.20 for unit
radius and 22.94 for standard attention. All fits used 100,663,296
training targets. Compute and tokens per parameter vary with size.

## Scope for the paper

The evidence supports a limitation of specific score rules under
specified training budgets and a useful classical approximation in
several regimes. Nearly uniform weights can still carry information.
The signed readout illustrates why bounds on downstream sensitivity
matter. The classical experiments assume access to arrays or cached
statistics. They provide no general simulation theorem, proof of
inexpressibility or quantum-versus-classical runtime comparison.

## Reproduction and timing

Use the linked study instructions to prepare the local offline files
and Python environments. The [driver](experiments_5090.py) schedules
the studies on one GPU. Pass a separate Python executable for Gemma if
it uses a different Transformers version. Use fresh output folders
when replicating. The component studies check and reuse finished work.
All model checkpoints, source text and generated token IDs stay local.

```sh
python experiments_5090.py --dry-run
python experiments_5090.py --gemma-python /path/to/gemma/python
python boundary_5090/figures.py
python guo_5090/plot.py
python -m rollout_5090.influence
python -m rollout_5090.plot
```

| Sequential workload | Measured duration |
|---|---:|
| Sampling, resuming the 14 pilot cases | 2m 35s |
| Guo grid, 216 new fits and evaluation | 27m 52s |
| Retrieval, precision and reused controls | 36m 34s |
| Qwen and Gemma rollouts with loading and checks | 41m 15s |
| 15 new 40M fits with evaluation | 2h 11m 02s |
| 36 additional scaling fits with evaluation and final tables | 2h 54m 16s |

The main workloads totaled **6h 54m** on the RTX 5090, rounded to
the nearest minute. This excludes separate pilot jobs, code review and
publishing. The [training pilot](boundary_5090/results/pilot.json),
[Guo pilot](guo_5090/results/pilot.json), [per-fit records](boundary_5090/results/runs.csv)
and [generation timings](rollout_5090/results/timings.csv) give
component measurements. The 198 new multi-head fits and 48 reused
controls contribute 246 evaluation archives. The Guo grid is separate.

Manuscript tables are available for [retrieval](boundary_5090/results/retrieval.tex),
[language modeling](boundary_5090/results/language.tex) and
[generation](rollout_5090/results/table.tex). The first two use booktabs.

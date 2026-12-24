# Autoregressive fidelity after projected normalization

How long do two causal approximations track exact normalized attention once a
model generates its own inputs? This study extends the
[Qwen3-4B-Base](../qwen_5090/scale/README.md) and
[Gemma 4 E4B](../gemma_5090/README.md) teacher-forced comparisons. Each law
intervenes at every attention layer, including during prompt processing.

## Findings after 1,024 generated tokens

**The Taylor approximation tracked the normalized softmax continuation
distribution more closely than the mean in all four comparisons.**
The reference here is the checkpoint with projected normalization applied.
The test addresses agreement with that intervention. The greedy reference
itself became highly repetitive, making exact token agreement an incomplete
measure of fidelity.

| Checkpoint | Prompt tokens | Taylor path TV | Mean path TV | Paired Taylor − mean, 95% interval | Greedy survivors, Taylor / mean |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B | 1,024 | 0.0415 | 0.3663 | −0.3248 [−0.3958, −0.2528] | 34 / 3 |
| Qwen3-4B | 4,096 | 0.0216 | 0.1731 | −0.1515 [−0.2021, −0.1058] | 37 / 14 |
| Gemma 4 E4B | 1,024 | 0.0062 | 0.0702 | −0.0640 [−0.0919, −0.0391] | 63 / 46 |
| Gemma 4 E4B | 4,096 | 0.0018 | 0.0341 | −0.0324 [−0.0455, −0.0210] | 62 / 43 |

Each survival count is out of 64. Path TV estimates the total variation
distance between distributions of complete continuations, averaged over
prompts. Each prompt contributes one sampled path. See the
[per-horizon estimates](results/summary.csv) and [paired book intervals](results/paired.csv).

![Estimated continuation TV and paired differences across horizons](results/path_tv.png)

[Vector figure](results/path_tv.pdf). True path TV cannot decrease with
the horizon. Small empirical reversals reflect Monte Carlo uncertainty.
In a [post-hoc check](results/influence.csv), omitting any single book
preserved the direction of all four differences at 1,024 steps. The
absolute estimates are less stable. One sampled path supplied 18–32%
of the total Taylor TV contribution in each setting.

* **Accumulation.** On Qwen with 4,096-token prompts, Taylor's mean
  conditional TV was 0.000611 per step. Estimated full-path TV reached
  0.0216. Sequential maximal coupling kept the entire path identical
  with estimated probability 0.670. These two path measures answer
  different questions and need not sum to one.
* **Repetition.** At that prompt length, exact normalized greedy Qwen
  produced 5.28 distinct token IDs on average in 1,024 steps. Six prompts
  repeated just one token. Gemma averaged 3.33 distinct IDs with a maximum
  of seven. Neither the long exact matches nor the distributional
  comparison establishes useful language generation.
* **Numerics.** No top choice changed in 384 fresh-prefix checks on the
  test split. The maximum cached-versus-fresh TV was 0.000101 for Qwen
  and 0.0000109 for Gemma. On the checked sampled blocks the triangle
  bound on the change in mean conditional Taylor TV reached 13.2% and
  15.1% of the observed signal, respectively. This calculation is local
  to the sampled blocks. It gives no full-path rounding guarantee.

The two test jobs including loading and fresh-prefix checks took 18m 35s
and 22m 38s on the RTX 5090, respectively.

## Design

Use 64 prompts from [32 PG-19 test books](../qwen_5090/scale/books.csv),
two non-overlapping passages per book. Two separate validation books
supply four pilot prompts. The first generation starts where the earlier
study scored its first target, at Qwen token index $e-15$. The second
starts 8,192 Qwen tokens earlier, backing up to a whole-character boundary
if needed. Gemma uses the closest safe token start by character offset
(earlier on ties). Of 64 test starts, 62 coincide exactly. The other two
Gemma starts are one and two characters later. Text spans can differ across
tokenizers.

Each run begins with the preceding **1,024 or 4,096 model tokens** and
continues for 1,024 predictions. The initial context is the actual input
length for prediction one. There is no extra beginning-of-sequence token,
chat template, stop rule, special-token filtering or truncation of the
vocabulary. The fixed horizon includes any predictions after EOS. This
defines a comparison of laws over token IDs. It does not measure generated
text quality or task accuracy.

For each query head use the visible projected, post-rotary queries and
corresponding keys through $t$. With $I_t$ the visible indices, define

$$
z_{ti}=\frac{q_t^\top k_i}
 {\lVert Q_{I_t}\rVert_F \lVert K_{I_t}\rVert_F}.
$$

Global layers see the full causal prefix. Local Gemma layers see the
last 512 positions including the current one. All three laws normalize
their weights over the same visible keys.

| Law | Weight before row normalization | State for a global KV head |
|---|---|---|
| Exact reference | $\exp(z_{ti})$ | All keys and values plus squared norm sums |
| First-order Taylor | $1+z_{ti}$ | $\sum v_i,\sum k_i,\sum k_i v_i^\top$ plus squared norm sums |
| Mean | $1$ | $\sum v_i$ and count |

Each query head retains its own query norm when needed. Local layers keep
the required eviction histories. The reference is the **normalized
softmax** model. The earlier studies separately measured the change from
each native checkpoint. Agreement here does not establish native-model
fidelity, a cost bound for a quantum circuit, or simulability of all quantum
transformers.

## What the comparisons measure

Each batch packs three free greedy continuations and three evaluations of a
common sampled continuation into a single decoder pass per step.

* **Greedy.** Feed each law its own argmax after every prediction. Record
  the first disagreeing position (one-based, blank if censored), length of
  the common prefix, entire-sequence agreement through each horizon and
  fraction of equal tokens at the same position even after divergence.
  Distinct token counts at 1,024 steps flag repetitive outputs.
* **Sampling.** Draw one ancestral path per prompt, model and initial length
  from the exact normalized law $P$ at temperature 1. Feed that sampled
  prefix to all three laws. Each computes its own hidden states. Conditional
  TV, KL in nats and top-1 matches use the full vocabulary on these shared
  prefixes. Both approximations use the same draws.

Let $p_t,q_t$ be the conditional distributions under the normalized
reference $P$ and an approximation $Q$, given the sampled history.
Write $r_t=\log q_t(X_t)-\log p_t(X_t)$ for $X\sim P$. For a horizon
$T$, average the following per-prompt quantities over the 64 paths.

| Reported quantity | Per-path value | Interpretation in expectation |
|---|---|---|
| Conditional TV | $\frac1T\sum_t \mathrm{TV}(p_t,q_t)$ | Typical one-step error along reference paths |
| Path KL | $\sum_t D_{\mathrm{KL}}(p_t\Vert q_t)$ | $D_{\mathrm{KL}}(P_{1:T}\Vert Q_{1:T})$ by the chain rule |
| Path TV | $(1-\exp(\sum_t r_t))_+$ | $\mathrm{TV}(P_{1:T},Q_{1:T})$ |
| Coupled survival | $S_T=\exp(\sum_t\min(0,r_t))$ | Probability of no disagreement in a sequential maximal coupling |
| Coupled prefix | $\sum_{t=1}^T S_t$ | Expected number of identical leading tokens under that coupling |

The path TV identity follows by summing $P(x)(1-Q(x)/P(x))_+$ over
continuations. The full-vocabulary softmax laws have common support.
This is a Monte Carlo estimate, even at the first position where the
conditional TV is also known directly.

For the coupling, while both prefixes coincide, a reference draw $x$
can be accepted by the other law with probability
$\min(1,q_t(x)/p_t(x))$. On rejection, drawing from the normalized
positive part of $q_t-p_t$ completes a maximal coupling for that step.
The recorded product integrates out these extra draws. It is a conditional
probability given the reference path, so it need not be zero or one.
Sequential maximal coupling can be suboptimal for the entire sequence.
For each path the direct TV contribution is at most $1-S_T$. The
sequential disagreement rate thus provides an upper bound in expectation.

Summaries use 10,000 paired book bootstrap draws with seed 784319. Both
anchors move together. Percentile intervals are pointwise 95% intervals.
The same resampling indices apply to both lengths, laws, models and
horizons. Paired contrasts subtract mean attention from Taylor. Zero-width
bootstrap intervals can occur with no observed disagreements. They do
not exclude rare failures. One reference draw per prompt limits precision
for rare events and cannot isolate within-prompt sampling variance from
variation between books.

## Implementation and checks

* Reuse each family's verified FP32 prompt evaluation and checkpoint
  loader, with TF32 disabled. The Gemma per-layer lookup uses **every**
  BF16 checkpoint row and promotes retrieved values to FP32 before scaling.
  This covers IDs absent from the source prompts. Gemma's shared layers
  receive the fresh KV projections from their source layers.
* Both exact paths share global prompt KV storage. Each writes its own
  suffix slots and masks future slots. Local caches rotate through a fixed
  window. Taylor and mean sums update in place. CUDA graphs replay a fixed
  decoder step after two eager warm-up updates. Vocabulary log probabilities,
  inverse-CDF sampling and comparisons use FP64 after FP32 model inference.
  Independent NumPy streams keyed by model, split, length and prompt index
  use seed 914730. Resume preserves draws. Hardware and batch-dependent
  roundoff can change generated continuations.
* CPU tests compare individual updates with dense FP64 calculations,
  exercise tiny random Transformers through both paths, and enumerate a
  two-step example where sequential coupling and full-sequence TV differ.
  The checkpoint runner independently recomputes full causal prefixes for
  the first prompt at each length and split. It checks all six paths at
  predictions 3–10 and the last eight positions using the original
  family-specific evaluation. A maximum TV above 0.001 aborts the batch.
* FP32 evaluation order differs between prompt and packed decoder matrix
  products, split KV and full softmax, and streaming updates and block scans.
  The [sensitivity check](results/sensitivity.csv) compares each sampled
  block's mean TV with the sum of its two mean cached-versus-fresh TVs.
  By the triangle inequality that sum bounds the change in the block's
  mean TV if both laws are recomputed on **these same prefixes**. These
  checks do not certify other positions, real-arithmetic accuracy, greedy
  agreement after a token flip, or accumulated path errors.
* Timings refer to the combined experiment, including shared model passes.
  They cannot establish relative speedups between laws. Peak memory is
  PyTorch's peak allocation before separate fresh-prefix checks. The pilot
  uses the same 1,024-slot static capacity as the full study. Test batches
  are written atomically. A resume verifies configuration, source digest
  and diagnostics before skipping a batch.

## Reproduction

Run from the repository root. Use the separate
[Qwen](../qwen_5090/requirements.txt) and
[Gemma](../gemma_5090/requirements.txt) Python 3.12 environments with the
corresponding pinned Transformers versions and PyTorch 2.8.0 cu128. Prepare
the same local model files and PG-19 books as in the
[Qwen](../qwen_5090/scale/data.md) and [Gemma](../gemma_5090/data.md)
studies, including Gemma's local book archive. All commands below are
offline. Run the tests under each environment.

~~~bash
python -m unittest rollout_5090.test_decode rollout_5090.test_report -v
# Gemma environment, once for both families
python -m rollout_5090.prompts
# Qwen environment
python -m rollout_5090.run --family qwen --pilot
python -m rollout_5090.run --family qwen
# Gemma environment
python -m rollout_5090.run --family gemma --pilot
python -m rollout_5090.run --family gemma
# Either environment
python -m rollout_5090.report
~~~

Private prompt arrays and resumable batches are under the ignored tmp
directory. Published outputs contain no generated text or token IDs. To
recompute summary tables from the public prompt statistics alone, run
the following command with NumPy installed.

~~~bash
python -m rollout_5090.report --from-public
python -m rollout_5090.influence
# Figure also requires Matplotlib
python -m rollout_5090.plot
~~~

* [Per-prompt records](results/paths.csv) use the one-based position of
  each test book in the manifest. Successive horizons reuse a path.
* [Cell means and intervals](results/summary.csv) and
  [paired contrasts](results/paired.csv) give all seven horizons.
  The [LaTeX table](results/table.tex) reports 256 and 1,024 predictions.
* [Numerical comparisons](results/parity.csv), [batch timings](results/timings.csv)
  and [environment](results/environment.json) document each run.

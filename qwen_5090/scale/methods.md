# What the two experiments measure

## Normalization

[Guo et al., theorem S9](https://arxiv.org/pdf/2402.16714v3#page=24)
normalize a score block using input and weight norms. We study a related
constraint on the model's actual projected queries and keys. This avoids
assuming that Qwen's query/key RMS normalization and RoPE can be absorbed
into the paper's linear projections.

For query head h and its associated KV head g, take the post-RoPE vectors
up to and including t. The prefix length t starts at one. Define

```text
A_t = ‖Q_{h,1:t}‖F ‖K_{g,1:t}‖F
z_ti = s_t q_tᵀ k_i          i ≤ t
β_t = s_t A_t                β_native,t = A_t / √128
```

| CSV setting | Score multiplier s_t |
|---|---|
| norm | 1 / A_t |
| geo25, geo50, geo75 | β_native,t raised to 0.25, 0.50 or 0.75, divided by A_t |
| t125 through t975 | 0.125, 0.25, 0.50, 0.75, 0.875, 0.925 or 0.975 divided by √128 |
| native | 1 / √128 |

Each method recomputes its own hidden states and scales throughout the
prefix. No token sees future norms. The geometric settings interpolate
in log scale within a head and position. Their order relative to the fixed
fractions can vary. Increasing a logit multiplier lowers temperature.
Normalized scores satisfy ‖z_t‖₂ ≤ ‖q_t‖₂ ‖K₁:ₜ‖F / A_t ≤ 1 per row.
A single contraction for the entire causal matrix does not follow since
the prefix and scale change with t. A tiny positive floor in the code
prevents division by zero in the scale.

## Classical approximations

Exact attention uses causal softmax. The mean uses a running sum of values.
The first-order Taylor weights are proportional to 1 + z_ti. The summaries
are shared across each group of four query heads. With u = s_t q_t, the
corresponding output is

```text
(Σ v_i + uᵀ Σ k_i v_iᵀ) / (t + uᵀ Σ k_i) .
```

This needs O(d²) stored scalars per KV head independent of context length.
The prefill uses causal blocks of 64 with a prefix scan over complete
blocks. A decode step updates the matrix with one outer product. The
running mean needs O(d) scalars. Prefill still allocates temporary tensors
that grow with context. The implementation retains Qwen's projections,
including those unnecessary for a pure mean.

For normalized scores and t > 1, the Taylor row is nonnegative and its
mass is at least t − √t. For |x| ≤ 1, the remainder lies between zero
and (e − 2)x² by the series for exp(x). Thus the total remainder is at
most e − 2. The softmax row is a mixture of the normalized Taylor row
and the normalized remainder. Jensen gives Σ exp(z_i) ≥ t exp(−1/√t),
hence

```text
TV(softmax(z), normalize(1 + z)) ≤ (e − 2) exp(1/√t) / t .
```

At t = 1 any defined attention row is the singleton. The bound compares
rows on fixed inputs. It gives no end-to-end guarantee when subsequent
layers recompute their inputs. In particular, small t occurs within every
long prefill.

For the sweep outside norm, unconstrained first-order weights can be
negative. We use a conservative positive extension

```text
C_t = max(1, s_t ‖q_t‖₂ max_{i≤t}‖k_i‖₂ / 0.999)
w_ti = 1 + z_ti / C_t .
```

This is equivalent after normalization to shifting all scores by C_t−1
before taking a first-order expansion. It can flatten the approximation
even when the raw weights would have been positive. At norm, C_t is
exactly one by construction. The sweep tests this specific extension,
and cannot rule out more accurate classical algorithms.

## Comparisons and uncertainty

The [manifest and selection protocol](data.md) define 32 PG-19 test
books. For each of 16 teacher-forced targets per book, we score the true
token and compare full-vocabulary distributions. The model reads every
position causally through all 36 layers. NLL is in natural logarithms,
TV is half the L1 distance, and match is top-1 agreement with the
comparator, independent of the correct target. Each table cell averages
within books first. There are 512 target positions total, reused across
conditions. The book cohort and the 16-token scoring rule differ from
the CNN/DailyMail studies.

We reuse the earlier native fidelity criteria of +0.10 nat/token and
0.05 TV and add 0.01 TV as a descriptive approximation benchmark.
These are analysis choices. Loss can improve, so only the upper
endpoint matters. We use 10,000 paired book resamples with seed 20261223.
The same draw applies to all lengths and modes. Marginal intervals
are percentile intervals. The joint intervals use the
[Phase 11D](../../Phase11D/src/robustness.py) maximum absolute deviation
over the four threshold metrics at every available setting, standardized
by the original book standard error. A constant comparison has zero
interval width. Pass flags use joint upper endpoints. Intervals are
reported without clipping. These are exploratory comparisons on one
sample, with no separate confirmation cohort.

## Files and conventions

* `quality_N.npz` stores `values[setting,book,target,field]` with field
  names in `columns`. All raw deltas subtract the comparator from exact
  softmax at that setting. The summary CSV keeps that convention for
  `delta_native` and **reverses** the other two deltas so that
  `mean_minus_exact` and `linear_minus_exact` measure extra loss from
  approximating softmax. The hidden error is the Frobenius norm of the
  difference in final hidden states over the full prefix divided by the
  comparator's norm. It is repeated across targets. Off the three sweep
  lengths, the extra native-versus-guarded-linear comparison is omitted
  and its four fields are NaN.
* `diag[setting,book,reduction,metric]` stores mean, maximum and minimum
  over 36 × 32 final-position heads. These are local comparisons on the
  **exact trajectory**. The RMSE is across the 128 coordinates after
  weighting the same values. The guard fraction averages over all
  positions before head reduction. The Taylor bound applies only to norm.
  Very small local errors can approach FP32 roundoff.
* `rows_N.npz` contains `stats[setting,book,layer,query head,field]`.
  These are final-position measurements on the exact trajectories.
  See [resource conventions](resources.md) for interpretation.
  The fraction of final rows with a negative unguarded weight uses
  min(centered scores) + raw_logZ − logZ < −1, subject to FP32 rounding.
* `quality.csv` contains book means, marginal `_lo` / `_hi` and
  simultaneous `_joint_lo` / `_joint_hi` limits. The `local_` columns
  come from the diagnostics above. The end-to-end TV uses independent
  full-model passes for each intervention. `bootstrap.json` records the
  distinct nonconstant comparisons counted with multiplicity.
* `benchmark.csv` gives the raw times for three trials in randomized
  order after warmup. The first validation book is used at batch one.
  Prefill reads N−8 tokens. Eight single-token cached steps then consume
  the observed tokens, ending at N. Wall times include Python dispatch,
  the output projection and FP64 log-softmax on one prediction per call.
  The GPU synchronizes at the start, prefill boundary and end.
  `timings.csv` gives median times, peak PyTorch allocations and
  maximum TV from the corresponding uncached pass over the same nine
  predictions. Cache sizes count unique tensor storage across all layers
  after N tokens, excluding weights, temporaries and Python objects.
  Exact uses dynamic KV concatenation and grouped-head expansion. These
  timings characterize these FP32 implementations on this machine.
* `validation.json` compares the patched native path with stock eager
  Qwen and the normalized, mean and Taylor paths with dense FP64
  attention on both validation books at length 256. Projections and
  the rest of the model remain FP32.

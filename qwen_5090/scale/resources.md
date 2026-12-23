# Cost of one final-position attention state

From the repository root, run `python qwen_5090/scale/resources.py --results DIR` with NumPy.
It reads `rows_N.npz` from the exact softmax trajectories and writes `resources.csv`,
one record per length and mode. Each book contributes 36 layers × 32 query heads.
The target amplitudes are the square roots of the attention probabilities over
the N allowed keys of one head, with a state error budget of 0.001.

## Centered diagonal signal

The primary columns follow [Phase 10D](../../centered_key/docs/12_centered_key_audit.md).
For the final query q, let s be its score multiplier and c the mean of the first
7N/8 keys. The scores and envelope are

```text
y_i = s qᵀ(k_i − c)         B = s ‖q‖₂ max_i ‖k_i − c‖₂
logZ_lower = log(16 Σ_g exp(mean of y_i in group g))
```

The common shift preserves softmax. The oracle assumes a **known classical q**
and classical cached keys, with coherent access over key indices. Jensen's
inequality gives the lower bound above using disjoint groups of 16. A deployment
could dot q with cached group means. The audit computes the same statistic from
materialized scores. `log10_measured_calls` substitutes the measured log partition sum
for this bound as a sensitivity check.

The 128-dimensional loader has seven direction levels per vector plus one
magnitude rotation. Choose the smallest b ≥ 26 with δ = 15πB/2ᵇ ≤ 0.001/4.
Use `logZ_lower − δ` for the rounded score guarantee. The
[Phase 10A–C estimator](../../scale_aware/docs/11_scale_aware.md) supplies the
sufficient Chebyshev degree d and fixed-point amplification length L including
inverses. The signal count is L(d+1). Each polynomial has one controlled
signal. The loader CCX count uses the existing SelectSwap planner with 512
clean lookup wires available, including the extra control cost.

## Oracle controls

| Columns | Assumption and counted unit |
|---|---|
| `matrix_degree`, `log10_matrix_L`, `log10_matrix_calls` | Full-domain Taylor LCU with binary SELECT. Each call queries a hypothetical matrix block encoding of QKᵀ/(‖Q‖F ‖K‖F). |
| `log10_matrix_qsvt_calls` | Same block, with diagonal extraction before QSVT at two matrix calls per signal. |
| `log10_extrema_calls` | Direct diagonal QSVT with free midrange shift and half-range normalization. |

The matrix scale β = s ‖Q‖F ‖K‖F uses projected Q and K for this head's prefix,
with the final row's s fixed. It uses the **uncentered** log partition sum.
This is a Guo-style access assumption after projection and RoPE. It does not
supply a circuit for generating Qwen's hidden states or encoding every
prefix-dependent scale simultaneously. All three controls grant measured
partition sums and omit the cost of building their oracles.

## Reading the CSV

Summaries pool final-position rows. Entropy is in nats. Log columns give
quantiles **after** taking base-10 logs. The `log10_book_loader_ccx` columns first sum
1,152 individual loader counts within each book using log-sum-exp, then summarize
across books. Heads share data and should not be treated as independent samples.

These conditional budgets exclude classical preprocessing, phase synthesis,
amplification reflections, value aggregation, sampling and subsequent computation.
The estimates use floating-point diagnostics and assume adequate downstream
precision. They describe particular constructions. They establish neither lower
bounds nor hardware runtimes. With classical q and K available, classical scoring
and direct state preparation are also options.

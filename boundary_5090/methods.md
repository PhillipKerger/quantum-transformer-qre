# Score constraints, cancellation and scale

This analysis plan fixes the primary comparisons before full training. It is
an internal study plan, with no external registration. Use all three training
seeds 1701–1703. Save every final fit including optimization failures.
No development-set selection, test-set tuning or early stopping.

## Score radius

Within each causal prefix of length t, set z = r u / max(‖u‖₂, 10⁻¹²)
where u is the row of visible dot products. Use ordinary softmax.
Each nondegenerate row attains radius r. R1 relaxes the matrix constraint
on the score product of contractions. A matrix with individually bounded
rows need not be a contraction. No quantum implementation of this row
normalization is assumed.

Cross r = 1/8, 1/4, 1/2, 1, 2, 4, 8, 16, 32 with paired recall,
initially aligned paired recall and counting from the
[matched training study](../training_5090/README.md). Measure classification
accuracy at 256 tokens, the maximum seen during training. Also report
64, 128, 512 and 1,024. Chance on recall is 1/16. In language modeling
compare R1, R4, R8 and R16 with earlier matched standard, mean, FF and SS
controls. Primary endpoint is held-out negative log likelihood in nats
per token. FF and SS use [earlier norm conventions](../tight_5090/README.md)
with per-prefix input and shared Q/K/V per-head weight scales.

## Cancellation and precision

Compare the following attention outputs for each of the three synthetic
tasks. Every new branch has its own learned positive gain per head per
layer, initialized to one. The t² multiplier is fixed, chosen for a
single score perturbation of order 1/t among t keys.

| Rule | Score | Value mixing before the learned gain |
|---|---|---|
| FFcenter, SScenter, R1center | FF, SS, R1 | (p − uniform) V |
| FFgain, SSgain | FF, SS | t² (p − uniform) V |
| SSdiff | SS | t² (pᵢ − pᵢ₋₁) Vᵢ, cyclic over heads |

Use SSgain also in the 40M language model. Centering across the prefix
is equivalent to subtracting the value mean before averaging. Evaluate
the signed weights with expm1 to avoid subtracting two rounded means.
The signed combinations and extra amplification change the architecture.
They test whether residual selection can be decoded outside the original
block and at what sensitivity. The paired generator balances all classes.
The learned value projections themselves need not be centered.

Train with BF16 mixed precision and at least FP32 reductions on constrained
scores. Repeat aligned FF, SS, SSgain and standard training entirely in
FP32. At fixed weights compare stable FP32 with FP64 inference, BF16 mixed
precision and direct subtraction where applicable. Perturb the head output
independently per component **before** amplification using Gaussian noise
scaled by the visible value RMS. Record predictive TV and accuracy. These
are controlled numerical perturbations, without a quantum noise model.

## Width and depth

For FF, R1 and standard, train a factorial grid of widths 256 and 512
and depths 6 and 10, plus width 768 at depth 14. Keep head dimension
64. All cells use the same 100,663,296 WikiText-103 training targets,
optimizer schedule and per-seed order. Reuse the two earlier 10×512
controls and the R1 fits above. Report each matched NLL gap to standard,
parameter counts, seed ranges and wall times. This is fixed data and
step count, with unequal FLOPs. The joint high-end point cannot separate
width effects from depth effects or establish an asymptotic law.

## Frozen comparisons

Score every checkpoint in FP32 with its trained softmax, then replace
attention at all layers using the same weights and inputs. Mean removes
the entire signed branch for cancellation models. Taylor uses normalized
weights 1 + z. For standard and r > 1 only, divide z by
max(1, −min(z)/0.999) first to preserve positivity. This guarded extension
is a separate comparison. At length one the output is the only value.
Recompute hidden states and norms throughout. Report predictive total
variation, top-1 changes and loss. Diagnostics use final visible rows.

Use the original 2,048 held-out synthetic sequences per task and length,
and all 322,009 targets across 60 WikiText test articles, with no
cross-article context. Resample paired articles for language-model
intervals with training seeds held fixed. Inspect individual seed
differences separately. The three independently trained seeds are the
units of replication for optimization.

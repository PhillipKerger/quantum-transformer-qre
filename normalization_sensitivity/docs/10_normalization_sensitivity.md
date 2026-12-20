# Phase 9 — Normalization sensitivity and attention-temperature tradeoff

**Date:** 2026-12-19 · **Researcher:** Sane Wu · **Status:** exploratory frozen-pretrained controlled diagnostic.

## 1. Research question and design

Does tighter block-encoding normalization rescue the utility lost under Guo-type attention scaling, and can we retain that utility while still approximating the model with causal mean attention?

We independently execute two checkpoints on the **same** held-out WikiText-2 test anchors as Phase 8: DistilGPT2 (6 layers, 12 heads) and GPT-2 Small (12 layers, 12 heads). Twenty distinct long articles, one held-out target per article, three nested context lengths N=64, 256, 512, reset position indices. The N=1024 positional-edge case is excluded for this diagnostic. Each prefix has a separate forward pass; no target token is used for normalization. There are 60 matched target/length observations per checkpoint and 20 conditions per observation (16 scalar inverse temperatures plus four normalization variants), or **2,400 paired-condition records** in the wide scan. A separate N=256 refined scan adds 1,600 run records (including replicated wide-grid points and normalization controls); it uses the same anchors, not additional independent samples. Repeated lengths, heads, conditions and models are not independent samples.

Checkpoints, corpus and tokenizer identities were hash-verified. GPT-2 Small revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`; checkpoint SHA-256: `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`. DistilGPT2 revision: `2290a62682d06624634c1f46a6ad5be0f47f38aa`. Configurations contain complete asset manifests, the common corpus/anchor hashes, software versions, and explicit verification of every held-out target and supplied prefix with each checkpoint's tokenizer. All weights frozen. CPU FP32 forward; FP64 norm calculations and predictive metrics. Native A last-token logits exactly agree at N=1,17,64,512 for both checkpoints. Eight unit tests passed (including direct SVD comparison, A parity, Phase 8 Frobenius parity, batch agreement, and scale conditions).

This extends the Phase 8 affine pre-LN GPT-2 diagnostic, **not** a faithful implementation of the idealized post-LN quantum architecture. See `../../pretrained_evaluation/docs/09_pretrained_evaluation.md` for the experiment contract and the reference to Guo et al., arXiv:2402.16714v3, Appendix B.

## 2. Tightening the encoding normalizers

For per-layer pre-attention activations X, augment S=[X,1] and each head's affine Q/K/V matrix W with its bias row. Let Q=SWq, K=SWk, V=SWv. The original Guo-type denominator used in Phase 8 is generalized to

    alpha_s = ||S||_p,
    alpha_w,h = max(||Wq,h||_q, ||Wk,h||_q, ||Wv,h||_q),
    Z_h = Q_h K_h^T / (alpha_s^2 alpha_w,h^2),
    p,q in {F,2}.

Since the Frobenius norm bounds the spectral norm, all four normalizers imply ||Z_h||_2 <= 1 in exact arithmetic. FF is original Frobenius input and weight loading, FS uses spectral weight loading, SF uses spectral input loading, SS uses spectral loading for both. Input scales are recalculated at each layer on the current trajectory, so the four whole-model rollouts need not have identical X. This is a common per-head Q/K/V scale, not a claim that the corresponding block encoding, including arbitrary biases and spectral norm computation, is available inexpensively. For the FP64 computation use the largest eigenvalue of the smaller Gram matrix, multiply the squared norm by 1+1e-9 and round conversion of the denominator upward. These are numerical safeguards, not verified interval-arithmetic certificates.

Each normalized score has an effective multiplier relative to the native score, t_eff = sqrt(d_head)/(alpha_s^2 alpha_w,h^2) for these models. This multiplier depends on layer/head/prefix. It is an observed scale, not a scalar temperature applied to the whole network. Standard causal masks remain in place; value outputs are the original affine V. At each N=256 (mean across paired targets and head/layer scales):

| Model | Variant | NLL | Predictive TV from C | Mean effective t | Top-1 agreement with C |
|---|---|---:|---:|---:|---:|
| DistilGPT2 | A native | 4.16355 | 0.88295 | 1 | 5% |
| DistilGPT2 | C causal mean | 13.10218 | 0 | 0 | 100% |
| DistilGPT2 | FF | 13.10217 | 4.719e-6 | 4.744e-7 | 100% |
| DistilGPT2 | FS | 13.10206 | 4.607e-5 | 9.792e-6 | 100% |
| DistilGPT2 | SF | 13.10218 | 1.221e-5 | 1.737e-6 | 100% |
| DistilGPT2 | SS | 13.10208 | 1.510e-4 | 3.056e-5 | 100% |
| GPT-2 Small | A native | 3.48550 | 0.88209 | 1 | 0% |
| GPT-2 Small | C causal mean | 11.22773 | 0 | 0 | 100% |
| GPT-2 Small | FF | 11.22774 | 1.031e-5 | 4.190e-7 | 100% |
| GPT-2 Small | FS | 11.22769 | 4.783e-5 | 8.216e-6 | 100% |
| GPT-2 Small | SF | 11.22774 | 2.039e-5 | 1.144e-6 | 100% |
| GPT-2 Small | SS | 11.22767 | 1.387e-4 | 1.943e-5 | 100% |

The SS/FF ratio of mean effective t is about 64.4x for DistilGPT2 and 46.4x for GPT-2. Weight-only tightening yields ~20.6x and ~19.6x respectively, substantially larger than the input-only tightening (~3.7x and ~2.7x). Despite materially tighter norms, SS remains essentially a mean-pooling model. Both checkpoints and all three tested contexts have SS/C top-1 agreement of 100% (120 matched checkpoint/target/length observations). N=256 descriptive paired document bootstrap 95% intervals for the SS−A NLL gap: DistilGPT2 [7.514,10.273], GPT-2 Small [6.288,9.290]; for SS−C gap: [-0.000346,0.000121], [-0.000355,0.000255]. These intervals are not confirmatory equivalence tests.

## 3. Temperature sweep: utility versus classical emulation

The alternative intervention multiplies native scores **at every layer and head** by the same inverse-temperature multiplier t, i.e. softmax(t QK^T / sqrt(d_head)) over the causal support. Therefore t=1 corresponds to stock A, t=0 to mean C (temperature tending to infinity), and physical temperature relative to stock is 1/t for t>0. This is a full frozen-model replay, not interpolation of final logits or a rescaling of only one attention layer. The wide grid has 16 points spanning 0 and 1e-7 to 1. DistilGPT2 NLL decreases substantially as t grows; GPT-2 Small NLL is non-monotone (at N=256 its increase over A reaches 9.816 nats at t=0.1). Predictive TV to C rises sharply at moderate t. Do not assume monotonicity or infer unsampled operating points from lines between observations.

For interpretability only, use mean NLL increase over A <=0.1 nats as a utility tolerance, and mean predictive TV to C <=0.01 as a classical-emulation tolerance. These are post-design illustrative criteria, not universal or preregistered margins. On the common wide grid:

| Model | N | First t satisfying utility tolerance | TV(C) there | Last t satisfying TV tolerance | NLL gap there | Both observed? |
|---|---:|---:|---:|---:|---:|---|
| DistilGPT2 | 64 | 0.8 | 0.8826 | 0.003 | 7.916 | No |
| DistilGPT2 | 256 | 0.8 | 0.8746 | 0.001 | 8.930 | No |
| DistilGPT2 | 512 | 0.8 | 0.8613 | 0.001 | 7.387 | No |
| GPT-2 Small | 64 | 1 | 0.8622 | 0.003 | 6.079 | No |
| GPT-2 Small | 256 | 1 | 0.8821 | 0.001 | 7.750 | No |
| GPT-2 Small | 512 | 1 | 0.8910 | 0.001 | 8.003 | No |

The two conditions do not coexist at any measured wide-grid point. To avoid overinterpreting this coarse grid, a follow-up at N=256 uses 36 scalar t points (including all 16 original points). Refined measured operating points:

| Model | First utility t | NLL gap there | TV(C) there | Last near-mean t | TV(C) there | NLL gap there |
|---|---:|---:|---:|---:|---:|---:|
| DistilGPT2 | 0.75 | 0.07454 | 0.87131 | 0.00225 | 0.009250 | 8.91957 |
| GPT-2 Small | 0.85 | 0.09619 | 0.87823 | 0.00200 | 0.009036 | 7.75844 |

No refined point satisfies both criteria. In particular, near-mean t and utility-retaining t differ by factors of approximately 333 and 425. These are grid-defined operating points rather than exact continuous thresholds. DistilGPT2 happens to achieve a slightly lower sampled NLL than native around t=0.9–0.95; this is not a general performance improvement claim. The dense N=256 curve is in `../results/comparison_refined256/temperature_tradeoff.pdf`, and the local threshold curves in `../results/comparison_refined256/threshold_detail.pdf`.

 NLL is sampled held-out target mean in natural log units; the exponent of that average is NOT full-corpus benchmark perplexity. TV is computed between final vocabulary predictive distributions after full model rollout, not just attention probabilities.

## 4. A scale-aware repair audit

Can row-wise softmax invariance restore useful logits without leaving the unit-spectral-norm score contract? For the last query row z_h (all N entries are in its causal support), any alternate logits giving exactly the same softmax distribution must be z_h+c*1. The minimum row norm over c is ||z_h - mean(z_h)*1||_2. Every row norm of a matrix with operator norm <=1 is <=1. Consequently, if centered row norm >1, no row shift can represent these exact attention probabilities with a score matrix having spectral norm <=1. This necessary condition is invariant to a common offset and is stronger than simply inspecting raw score magnitudes.

At the first wide-grid t meeting the utility criterion, **all 12,960** sampled last-query head/layer rows (4,320 DistilGPT2 and 8,640 GPT-2 Small across three lengths) violate this necessary condition; none of the corresponding SS rows do. At N=256:

| Model | Condition | Mean centered score row L2 | Maximum | Fraction >1 |
|---|---|---:|---:|---:|
| DistilGPT2 | SS | 0.001582 | 0.007640 | 0% |
| DistilGPT2 | t=0.8 | 48.127 | 442.595 | 100% |
| GPT-2 Small | SS | 0.001132 | 0.008584 | 0% |
| GPT-2 Small | t=1 | 69.150 | 717.300 | 100% |

The refined operating points also violate the centered-row necessary condition in every tested head/target row at N=256: DistilGPT2 t=0.75 (1,440 rows, mean centered L2 45.287, max 411.563); GPT-2 Small t=0.85 (2,880 rows, mean 60.139, max 628.035). The wide-grid finding is not an artifact of rounding the useful operating point upward to 0.8 or 1.

These results show the observed useful scores cannot be recovered merely by replacing Frobenius with spectral loading or by a row shift under the **unit-scale score contract**. They do not rule out scale-aware polynomial approximations, data-dependent encodings, nonidentical but utility-preserving attention, or entirely different quantum algorithms. If an algorithm instead encodes Z/alpha with alpha>1 to realize the target softmax exp(alpha Z/alpha), the above centered norm lower-bounds alpha for that row (and the maximum across rows lower-bounds a shared scale). Such a lower bound is on scaling, **not** on quantum gate count or runtime. A new approximation, normalization, and amplification analysis is necessary.

## 5. Interpretation and next step

The frozen-model evidence suggests the near-uniformity effect is not simply a consequence of choosing a loose Frobenius bound in the tested shared-normalizer setup. Directly restoring stock utility takes the tested score trajectory far outside the unit-scale encoding contract, while small-scale scores are highly amenable to classical mean emulation. This is evidence about these interventions, not an impossibility theorem for quantum Transformers. The two checkpoints belong to the same GPT-2 family (DistilGPT2 is distilled), so the second-checkpoint replication is not family-independent. Twenty correlated long-article targets, no retraining, shared pretrained architecture, finite grid, and computationally optimistic spectral loading limit generalization. No hardware advantage, training performance or resource crossover has been assessed.

Recommended next: (i) audit a scale-parameterized softmax implementation on the exact Guo oracle contract, including approximation domain and polynomial degree, output subnormalization, amplification, preparation and readout; (ii) compare classical alternatives (exact reassociated single-query attention, mean surrogate, low-rank/kernel approaches) at matched predictive accuracy; (iii) expand to predeclared margins, independent anchors, and a different model family; (iv) only after that, propagate the realistic scale/precision assumptions to the shared resource ledger and physical scenarios. Train a paper-contract architecture separately if evaluating representational utility rather than frozen perturbations.

All original runs, raw paired samples, diagnostics, figures and reproduction commands are preserved under `../results` and `../README.md`. No earlier tracked files have been modified.

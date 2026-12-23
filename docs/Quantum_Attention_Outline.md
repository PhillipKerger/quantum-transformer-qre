# Classical approximation and resource limits of quantum attention

> When does normalization make attention simple enough to approximate classically, and what does it cost to recover the predictive behavior of the original model?

## 1   Introduction and scope

Guo et al.'s Quantum Transformer motivates a comparison that depends on the attention scores used by the algorithm. Strong normalization can suppress the differences between scores that make attention selective. Restoring those differences changes the cost of preparing the quantum state. We study both regimes for one decoding query with cached keys and values.

We compare two outputs separately. For a coherent state with amplitudes √pᵢ, the baseline computes rotation angles classically and prepares the same state. For a classical weighted sum of values, the baseline directly evaluates softmax and aggregates the values. With fixed head width, this second baseline takes linear work in context length N.

## 2   When a running mean approximates attention

Assume unit-norm input rows, global Frobenius loading at scale √N and a common valid weight scale. Each allowed score then has magnitude at most 1/N. Show that the total variation distance between the attention weights and the uniform distribution on the visible prefix is at most tanh(1/(2N)). At N = 256 this bound is below 0.002.

A running mean of visible values therefore approximates the head output without evaluating every pairwise score. Bound the vector error by the spectral norm of the value projection divided by N. Residual cancellation and layer normalization can amplify this error, so the theorem alone gives no guarantee for the final prediction.

## 3   Does the approximation preserve predictions?

Compare frozen DistilGPT2 and GPT-2 Small on 20 WikiText-2 articles at N = 256. With spectral scaling, both models agreed with mean pooling on every tested top prediction. Yet their average negative log-likelihood (NLL) rose by 8.94 and 7.74 nats relative to the original models. The mean reproduces the scaled models closely, even as both diverge from their original behavior.

Figure 1 would plot the score multiplier from zero (uniform attention) to one (original attention). Show predictive distance to mean pooling alongside the NLL gap to the original model. No tested multiplier met both the 0.01 distance limit and the 0.10-nat loss limit.

---

# What does matched prediction quality cost?

## 4   Prediction quality across models

Compare each approximation with its own original model. Require mean total variation (TV) of the next-token distribution at most 0.05 and mean NLL increase at most 0.10 nat. At a score multiplier of 0.925, OPT-125M and SmolLM2-135M passed both criteria on 64 new articles. Pythia-160M missed the TV limit at 0.0523 despite a small improvement in mean NLL.

At the original score scale, simulate independent sampling at the final decoding position on a separate set of 64 articles. Across three models and contexts of 256, 512 and 1,024 tokens, 435 samples per row was the smallest of three tested budgets to pass all nine comparisons. The largest simultaneous bootstrap upper bounds were 0.0428 TV and 0.0563 nat. The experiment leaves the minimum sample count open.

## 5   Resource bounds for two outputs

Trace how the score range affects polynomial approximation and amplification. Subtracting a common vector from the keys preserves softmax and can tighten the score bound. Separate the resulting savings in estimated queries from the cost of implementing each lookup.

For the probability state, consider the unfused SelectSwap circuit with 512 clean work qubits and at least 26 bits of precision. One complete lookup signal uses at least 16N − 56 Toffoli gates. Direct preparation uses 2N − 3 rotations and controlled-X gates combined. Compare these under unit gate counting and report classical angle computation separately.

For the classical vector, compare the loader cost of 435 independent preparations with 261N − 66 classical scalar operations for a head of width 64. Across all three lengths, the loader alone matches or exceeds this budget if one Toffoli costs at least 0.000835 times the average scalar operation. This condition applies to the fixed schedule and measures work, not elapsed time.

## 6   Timing evidence and limits of the claim

Figure 2 would pair measured CPU times with modeled quantum times at fixed top-prediction agreement targets. The team reported a peak agreement of 98% against a 99% target. Verify the target-specific runtime ratios against Zitian's logs before quoting them. Vary parallelism, time per sample and overhead separately. Agreement alone cannot establish the TV or NLL criteria.

The evidence supports a classical approximation under strong scaling and a conditional cost disadvantage for the audited implementation. Fused lookups and coherent downstream use could change the comparison. A claim about the entire network would also require controlling how errors propagate across layers.

# Tightening causal score scales

The [earlier protocol](../training_5090/methods.md) uses the attention
score of [Guo et al., Theorem S9](https://arxiv.org/pdf/2402.16714v3#page=24)
in a causal classical decoder. We vary the choice of upper bounds for
the input and projection norms. All other architectural choices, tasks,
initializations, optimizer settings, data streams and budgets are matched
within each seed. This experiment isolates the score rule. No circuit,
residual normalization or feed-forward block encoding is simulated.

## Scores

For each head and prefix, let X be the visible layer-normalized inputs.
The unscaled last score row is q Kᵀ. The attention distribution is the
softmax of this row times a scalar s. The four constrained laws use

```text
s = 1/(a b)
a = squared input norm of X
b = maximum squared norm of WQ, WK, WV for that head
```

The first letter chooses a and the second b. F denotes Frobenius,
S a conservative estimate of the spectral norm. FF is the same as the
existing Guo control. For valid upper scales the row has Euclidean
norm at most one since ‖X WQ‖₂ ‖X WK‖₂ ≤ a b. This uses a separate
input scale for **each causal prefix**. Every head includes the value
projection in the shared weight maximum even though it does not enter
the dot product. The model uses bias-free projections without RoPE.

The unconstrained controls multiply standard scores by a fixed fraction
f, so s = f/√d for head width d. Each model is trained from scratch
under its own fraction. The labels t031 and t125 mean 0.031 and 0.125.
A learned decoder can compensate by rescaling its projections. At a
fixed f, these controls need not have equal score distributions. They
are separate from the spectral interventions. The trained mean control
uses uniform attention and the standard control uses f = 1.

## Numerical method

[The solvers](norms.py) compute the scales in FP32, without future
tokens. The weight estimate uses a Schatten p-norm with p = 65,536.
Starting from WWᵀ we normalize by each Frobenius norm and square
14 times, accumulating the log scales with factors 1, 1/2, …, 1/16384.
For rank r the ratio of squared estimates to the squared spectral norm
lies between 1 and r^(2/p) in exact arithmetic, at most 1.000127 here.

For the input let G = XXᵀ on a given prefix. Compute m = tr(G⁴)
incrementally by expanding tr((Xprevᵀ Xprev + x xᵀ)⁴), where x is the
new row as a column. This gives the squared Schatten-8 estimate m^(1/4).
Tighten it with a unit vector v obtained from 14 masked power iterations
from ones. With r = vᵀGv, ρ = ‖Gv − rv‖₂ and B = (m − r⁴)^(1/4), use

```text
a = min(m^(1/4), (r + B + sqrt((r − B)² + 4ρ²))/2).
```

Pinching G into the span of v and its complement cannot increase the
Schatten-4 norm. Thus B bounds the operator norm of the complementary
block. The second expression is the largest eigenvalue of the two by
two comparison matrix with diagonal r,B and off-diagonal ρ. A zero
iterate falls back to the fourth moment. These arguments assume a unit
or zero iterate and exact arithmetic. The implementation uses numerical
floors and finite precision. It is an upper estimate, without directed
rounding or a certified margin. During backpropagation v is fixed while
both bounds and the weight scale remain differentiable almost everywhere.
This avoids differentiating the power iterations. It is an approximation
to optimizing with exact spectral norms.

[Independent checks](checks.py) use one complete held-out example per
task, seed and new normalized law, every layer, all 256 prefixes and
every projection head. FP64 symmetric eigensolves on Gram matrices give
reference squared spectral norms. We record signed relative errors
(estimate/reference minus one) on the original path. We also replace
the solvers with fresh reference solutions at every layer, allowing the
trajectory to change. The resulting swap TV measures the inference
sensitivity of the trained weights. It cannot determine what training
under exact SVD would have produced. FP32 projections during evaluation
and BF16 autocast during training have separate rounding errors.

Because some prefix estimates were loose on the language models, a
[second audit](exact.py) takes the first complete 256-token window
from each of the 60 test articles for all SF and SS seeds. All layers,
attention rows and logits run in FP64 on CPU. Each setting compares
three full trajectories at frozen weights. The reference uses direct
eigensolves with softmax, the estimate uses the training solvers with
softmax, and Taylor uses fresh direct eigensolves on its own path.
TV and greedy flips refer to the direct softmax path. This subset gives
equal weight to articles and emphasizes their openings, so its losses
and swap errors are separate from the full test table.

## Protocol and controls

* Three seeds (1701–1703), final checkpoints only. Each synthetic run
  uses 10,485,760 input tokens. Each 39,867,392-parameter LM uses
  100,663,296 supervised training targets. The code checks initialization
  digests and LM block-order digests. Standard, FF and mean checkpoints
  come from the [original study](../training_5090/README.md), re-evaluated
  on identical examples. Training uses FP32 softmax for the new laws,
  while the original standard control uses the standard autocast kernel.
* [Paired retrieval](../training_5090/tasks.md) makes key–value binding
  explicit. Aligned retrieval starts the query and key matrices equal,
  then lets them train independently. Counting tests global aggregation.
  There are 2,048 held-out examples per task, length and seed. Evaluation
  lengths 512 and 1,024 exceed the 256-token training maximum. Longer
  retrieval examples also contain more distractors.
* The synthetic training sweep includes fractions 0.008, 0.031, 0.125,
  0.250, 0.500, 0.750 and 0.925. The LM fractions 0.031, 0.125 and 0.750
  were chosen from the synthetic training losses, before LM training,
  to span the transitions in the two retrieval settings. This selection
  is exploratory. All three new normalization laws carry over to the LM.
* The [WikiText-103 split](../training_5090/data.md) has 322,009 test
  targets across 60 articles. Loss is token-weighted in nats. Perplexity
  exponentiates the mean loss. Paired 95% intervals resample 60 whole
  articles with replacement 10,000 times using RNG seed 1704. We average
  paired loss differences over training seeds before resampling. This
  conditions on the observed seeds. The same article draws are reused
  across contrasts. No adjustment for multiple contrasts is made.

## Frozen swaps

Each swap substitutes every attention layer, allowing downstream
activations to change. Mean uses a running average of V. Linear uses
weights proportional to 1 + z on normalized scores, with a singleton
row returning its sole value. For fixed fractions and standard attention
we instead use 1 + z/C, with C = max(1, s ‖q‖₂ max_i ‖k_i‖₂ / 0.999)
computed on the current prefix. This keeps weights positive but changes
the approximation. Large errors in that control cannot establish failure
of all Taylor schemes. The trained mean baseline is its own identity
control in all three evaluation slots.

We report total variation (TV), half the L1 distance between complete
predictive distributions, and greedy disagreements. Evaluation uses
dense kernels, so predictive fidelity tests do not time an efficient
classical simulator. In particular, computing a tight input spectral
scale can itself be expensive. The [Qwen streaming code](../qwen_5090/scale/streaming.py)
addresses the projected-vector law.

## Row and resource diagnostics

At length 256 we probe the last position of the first 16 full held-out
sequences, all layers and heads on each fitted softmax path. There are
576 pooled synthetic rows and 3,840 LM rows per law across seeds.
The column `tightening` is s divided by the FF multiplier evaluated
on the same inputs and weights. These summaries weight each probed
row equally. Guard activation and negative unguarded linear weights
are separate indicators. The trained uniform baseline needs no score
preparation.

[The cost calculation](diagnostics.py) uses the repository's
[scale-aware model](../scale_aware/src/scale_cost.py) at ε = 0.001.
The matrix LCU route takes β = 1 under the chosen normalized encodings.
For fixed fractions it assumes an SS encoding of the same weights and
input and charges β = s a_SS b_SS. It uses measured partition sums.
The direct diagonal QSVT route centers keys on the first seven eighths,
uses B = s ‖q‖₂ max_i ‖k_i − center‖₂ and a Jensen lower bound from
groups of 16. It reuses the [Qwen loader assumptions](../qwen_5090/scale/resources.md)
with 32 or 64 features and 512 clean wires. Logarithms are base ten.
The routes price different primitives for one square-root softmax row.
They are conditional upper budgets. They neither bound every possible
algorithm from below nor account for data access, constructing tighter
block encodings, learning the weights or the rest of the transformer.

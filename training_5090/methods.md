# Training and evaluation protocol

## What is being tested

The comparison uses the **score rule** of [Guo et al., Problem 1 and
Theorem S9](https://arxiv.org/pdf/2402.16714v3#page=24). For one head and
a visible prefix ending at t, let S be the matrix of inputs to the
bias-free projections after pre-attention layer normalization. Let
Q, K and V be the projections of S. We set

```text
α_s²(t) = Σ_{i≤t} ‖S_i‖₂²
α_w²    = max(‖W_Q‖F², ‖W_K‖F², ‖W_V‖F²)
z_ti    = q_tᵀ k_i / (α_s²(t) α_w²)      for i ≤ t.
```

The Frobenius norms are valid upper bounds on operator norms. They
constitute one choice of encoding scales and can be loose. A single
common weight scale covers the three matrices of each head. We compute
all input scales from causal prefix sums and backpropagate through both
scales. Q and K have no additional rotary or RMS normalization. Scales
have a positive floor for zero inputs. Every such score row has
Euclidean norm at most one in exact arithmetic. Sharing one denominator
over the entire sequence would let earlier queries see future norms.

The per-prefix, multi-head extension and pre-LN decoder are study
choices. This isolates attention from the other design choices in
Guo et al. We do not impose their full normalization on residual and
feed-forward blocks, simulate circuits or infer end-to-end quantum cost.

| Code | Attention over the visible keys |
|---|---|
| standard | Softmax of the raw dot product divided by the square root of head width |
| guo | Softmax of z above |
| mean | Uniform, evaluated using the cumulative sum of V |
| taylor | Weights proportional to 1 + z, singleton row fixed to one |
| projected | Softmax with divisor ‖Q₁:ₜ‖F ‖K₁:ₜ‖F as in the [earlier Qwen experiment](../qwen_5090/scale/methods.md) |

For Taylor, the constant term and linear correction are kept separate
until the final FP32 accumulation. The training kernel forms dense causal
scores for differentiation. The [streaming implementation](../qwen_5090/scale/streaming.py)
from the Qwen study evaluates this form via running summaries. The
present timings describe training and accuracy evaluation only.

## Matched models

All variants use the same decoder code, fixed sinusoidal position
features, trainable embeddings, pre-LN residual blocks, a bias-free
GELU feed-forward network with expansion factor four, final layer norm
and an untied output matrix. There is no dropout. The mean model also
allocates the unused Q and K parameters, so parameter counts describe
allocated weights. Its effective capacity differs. Each seed fixes the
initial parameter tensors and examples across attention variants within
each task. We use **1701, 1702 and 1703**. The report verifies the
initial weight digests and, for language modeling, the order digests.

| | Controlled tasks | Language modeling |
|---|---:|---:|
| Layers × width × heads | 3 × 128 × 4 | 10 × 512 × 8 |
| Parameters | 659,200 for recall, 658,176 for counting | 39,867,392 |
| Training attention | Standard, Guo, mean, projected | Standard, Guo, mean, Taylor |
| Batch size | 64 sequences | 64 sequences |
| Training sequence lengths | 64, 128, 256 | 256 |
| Updates per length | 768, 640, 128 | 6,144 |
| Inputs per run | 10,485,760 | 100,663,296 |
| Supervised targets per run | 98,304 | 100,663,296 |
| Peak learning rate | 0.001 | 0.0006 |
| Linear warmup | 60 updates | 200 updates |

AdamW uses β₁ = 0.9, β₂ = 0.95 and ε = 10⁻⁸. The matrix parameters have
weight decay 0.1. We clip the global gradient norm at one and use cosine
decay to 10% of the peak. The engine initializes parameters in FP32 and
uses BF16 autocast for training, FP32 normalization scales, FP32
normalized softmax attention and FP32 loss. Reduced precision in the
projections and residual pathway may affect whether small attention
differences can be learned. Full-precision inference checks do not
remove this training limitation.

Training uses CUDA graphs per shape, with three eager updates before
capture. Input tensors and the scalar learning rate are updated on
every replay. The final optimizer step count is checked. We record the
mean loss and pre-clipping gradient norm within each logging window.
Initialization and data are paired, although CUDA execution need not
be bitwise deterministic. No early stopping or best-seed selection
is applied. All final checkpoints are evaluated.

## Examples and controls

The [controlled tasks](tasks.md) use separate random streams for train
and test. Training uses seed 10000 + model seed. Test uses 86000 + N,
offset by 2048 for counting. The three recall conditions share the
same queries and labels. Each test cell has 2,048 examples. Lengths
512 and 1,024 involve both longer contexts and more distractors for
recall. These are extrapolation tests.

A separate development run with seed 5000 informed the retrieval
controls. With individual key and value tokens, the standard decoder
remained near chance. Giving it a local representation of the pair and
initializing Q and K independently with standard deviation 1/√128
enabled learning on that pilot. We used that initialization for all
synthetic comparisons. We also tried equal starting Q and K maps on
the pilot and added the aligned control after the paired outcomes
varied by seed. These are exploratory data-informed choices. The
language models retain the original 0.02 initialization for Q and K.

The [language corpus](data.md) has an 8,192-entry byte-level BPE
vocabulary fitted on training text only. We split the training stream
into adjacent blocks of 256 targets, each with a one-token input shift.
Seed 43 selects 393,216 blocks without replacement. Model seed shuffles
that fixed subset. Target positions never repeat within a run.
The validation stream is reserved and unused. All 322,009 test targets
across 60 articles are scored once per model and inference rule.
Each article begins with an EOS input. We give the model the preceding
observed token at each 256-token boundary and reset the attention
context. Right padding of partial blocks is excluded from every metric.
Token loss includes the article-ending EOS target.

## Estimation

Evaluation uses FP32 without TF32. We freeze all weights and swap only
the attention rule, throughout every layer and position. Each run has
five inference conditions. We compute natural-log loss, correct-class
accuracy, prediction TV (half the full-vocabulary L1 distance) and
top-class agreement. Comparisons with the training rule and with Guo
always use those same frozen weights. Training two models separately
and swapping attention within one checkpoint answer different questions.

The independent FP64 implementation builds explicit dense attention,
including the Taylor weights. We compare all modes at length 256 on
the first 32 synthetic examples or first eight full language-model
blocks. The direct FP64 distances to Guo help interpret very small TV
differences in the FP32 results.

We average the three seed-level means and include their range. Language
loss uses token weighting and perplexity is exp(mean loss). The paired
intervals in `paired.csv` resample 60 whole test articles with replacement
10,000 times, reusing the indices across checkpoints (seed 1704).
Each resample divides total loss or TV by its number of tokens. These
are marginal percentile intervals conditional on the three training
seeds. They do not represent uncertainty over a wider training
population. Individual seed contrasts are provided alongside them.

## Numerical archive

Each `results/raw/{task}_{trained}_{seed}.npz` contains a JSON
`run` record with training history and hashes. `values_N` has axes
inference rule, example or block, and metric listed in `fields`.
Entries are **sums** within a block. `sizes_N` gives its denominator,
and `doc_N` identifies the article or synthetic example. The arrays
contain no text or target IDs.

`diags_N` stores final-query means over the first full evaluation
batch by inference rule, layer, head and diagnostic. The sample is
16 full blocks for language models and min(256, 65536/N) examples
for synthetic models. It includes the input and projection norms,
maximum feed-forward matrix Frobenius norm, row norm, maximum
probability, entropy and local TV to uniform. The mean pooling
denominator field is a sentinel zero. `precision` gives the direct
FP64 checks by inference rule and named metric. The archived
`train_seconds` excludes model construction and checkpoint writes.
`eval_seconds` includes loading the checkpoint and the FP64 checks.

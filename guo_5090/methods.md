# Matched training and depth in the Guo block

## Question and analysis plan

Can global Frobenius scaling prevent selection even when the first layer
already knows how to match keys? Does recurrent use of an approximate
attention rule preserve the final hidden direction as depth grows?
This plan fixes the grid, stopping rule and outputs before the main GPU runs.
It is a project protocol, without external registration.

* **Training.** Fully cross task (aligned associative recall or counting), width
  (64, 128, 256), depth (1, 2, 4, 8, 16, 32), seed (1701, 1702, 1703) and
  training rule (Guo or standard). Each of the 216 runs trains a separate
  network. Each pair shares initialization, data order and optimization budget.
  Compare final native-rule held-out accuracy and negative log likelihood (NLL
  in nats), paired by seed. Retain all runs including failures to learn.
* **Frozen substitutions.** At each checkpoint replace attention alone by
  each of four rules. Compare final predictive total variation (TV), greedy
  disagreement and accuracy against the exact Guo rollout on the **same
  weights**. Also report native standard vs frozen Guo on standard weights.
  Cross-model accuracy differences answer a separate optimization question.
* **Numerical test.** On a fixed FP64 subset, compare exact Guo vs mean
  and vs normalized first-order Taylor at initialization and after training.
  Primary errors are mean final-query trace distance, signed-vector L2 and
  output TV at the last block. Retain worst cases, all-token means, both
  residual margins, infidelity and the errors from changing a single block
  on its exact Guo input. Inspect whether small local errors grow on rollout.
  Keep training-precision results and numerical discrepancies separate.
* **Replication.** Average within each seed then give three-seed means and
  ranges. Reuse the same held-out episodes across seeds, widths, depths
  and rules within task. Episodes measure variation within a trained model.
  Only the three training seeds replicate training. These comparisons are
  descriptive, including failed controls, with no selection by test score.

## Equations and scope

We use the classical target of [Guo et al., v3, Appendix B Eq. B.1–B.2
and Appendix C Eq. C.29](https://arxiv.org/pdf/2402.16714v3#page=18)
and [the repository's reference implementation](../classical_evaluation/src/evaluation.py).
For an input matrix S with N centered unit rows and width d, a single head
has Q = S Wq, K = S Wk and V = S Wv. All three matrices are d by d.
There is no bias, positional augmentation, output projection or learned
normalization scale. For each query i, use only keys j ≤ i including itself.

| Inference rule | Weights before normalizing over allowed keys |
|---|---|
| Guo | exp(zᵢⱼ), where zᵢⱼ = qᵢ·kⱼ / (N max{‖Wq‖²_F, ‖Wk‖²_F, ‖Wv‖²_F}) |
| Mean | 1 |
| Taylor | 1 + zᵢⱼ |
| Standard | exp(qᵢ·kⱼ / √d) |

For the Guo reference, αₛ² = ‖S‖²_F = N is the **whole matrix** scale,
including at early rows. The prefix affects support and the normalizing
sum. N is known at input and depends on no unseen token values. Using the
prefix length in the score denominator would specify a different model.
The common squared αw is a valid per-block Frobenius upper bound including V,
recomputed with gradients from the current weights. This is one choice
of encoding normalization. Guo et al. also allow other encodings.

Writing F(x) = (x − mean(x)) / ‖x − mean(x)‖₂, the two rowwise updates are
H = F(S + PV), then Y = F(H + GELU(H M₁) M₂). We use row-vector matrix
conventions, exact GELU, intermediate width 2d and ideal post-LN with
γ = 1/√d, β = 0, ε = 0. The FFN contribution enters the second residual
with its original magnitude. We reject nonfinite outputs and gradients.
The centered residual norms γ₁ and γ₂ saved here are conditioning diagnostics,
distinct from the fixed LN gain.

All rows feed the next classical block. Multiple blocks, task-specific input
codes and a final readout are our experimental extensions. These calculations
measure the stability and task performance of the specified classical map.
They do not implement quantum access, circuits, error correction, state
preparation or measurement. Neither close forward outputs nor low task scores
establish an end-to-end complexity bound.

## Synthetic tasks and initialization

We reuse [the same data generator](../training_5090/synthetic.py) and final
test stream as the earlier decoder study. Data are sampled with fresh RNG
streams for training, pilot and test. Retrieval uses N/4 distinct keys
from 256, uniformly shuffled balanced values from 16 classes and one
uniformly selected query. Each record is OPEN, key, value, CLOSE with the
last CLOSE replaced by the query. The target is the associated value.
Counting uses N/2 markers interleaved with separators and a final query.
The target class c is uniform on 0 through 7 and fixes the marked fraction
to (2c + 1)/16. Chance accuracies are 1/16 and 1/8 respectively.

For recall let k and v be learned centered unit vectors of width d/4.
Use four disjoint coordinate groups. OPEN and CLOSE are (0,0,0,v) with
their own symbol embeddings. A key occupies (0,0,k,0), its associated value
(k,0,0,v)/√2, and the final query (0,k,0,0). All are causal. This supplies
binding at the value position and isolates **selection**. Initially the
first Q and K extract the second and first groups respectively into the
same coordinates with gain 1.5√d. Thus the matching pair scores
2.25√(d/2) under standard attention and a self-match scores zero. Both
training rules have this same favorable initialization. The projections
can train independently thereafter. This controls for a failed search
for a selector, and does not test learning a binding algorithm from scratch.
Counting uses centered unit embeddings of width d. Embeddings start as
independent standard normal entries before row normalization.

Other Q and K maps start with independent standard normal entries. The
first V map uses standard deviation 1/√d, later ones 1/√(d L), with L
the number of layers. M₁ and M₂ use standard deviations 1/√d and
1/√(2d L). A learned bias-free readout starts with standard deviation
0.01 and multiplies the last row by a fixed logit scale 16. All parameters
including embeddings are trainable. Depth changes both the network and
its initialization. The untrained comparison uses the corresponding
starting weights, retaining the matched recall initialization.

## Training and measurement

Each run trains for 1,536 updates with batches of 32 (49,152 episodes,
5,242,880 input positions). There are 768 steps at N = 64, 640 at 128 and
128 at 256. Optimization uses FP32 without TF32, fused AdamW with β =
(0.9, 0.95), ε = 10⁻⁸, decay 0.1 and global gradient clipping at 1.
The LR increases linearly for 60 steps to 0.001 then follows a cosine to
0.0001. The training RNG seed is 10000 + seed. No test scores enter
training or checkpoint selection. Each run includes a final step-count
check, parameter digests and a finite-value check.

Frozen evaluation uses all 2,048 test episodes per task at N = 256 with
FP32 forward passes. The first 32 episodes also use FP64, evaluating each
trajectory independently with explicit dense masked weights, or cumulative
sums for the mean. This subset resolves corrections below training precision.
Use this subset for small-error claims. The test seeds are 86256 for recall
and 88304 for counting. The pilot uses a separate seed 8301 with test seeds
increased by 10000. It times each width, task and rule over 48 updates per
stage, including eight warm-up updates, and both diagnostics. Depths 10 and
11 bracket the grid's mean 10.5. A separate depth-32 case checks GPU memory.
The extrapolation omits checkpoint and archive writes.

For two real unit rows x,y, signed-vector L2 is ‖x−y‖₂. Trace distance
D = ‖x−y‖₂ ‖x+y‖₂ / 2 is invariant to sign. Save infidelity D² to avoid
cancellation near fidelity 1. Fidelity is 1 − D². For distributions,
TV = ‖p−q‖₁/2. A fixed-input swap applies one mean or Taylor block to the
current **Guo** state. A rollout swap feeds all previous approximate outputs
forward. We save both LN margins and per-episode per-layer statistics so
errors and conditioning can be compared on the same episodes.

All rows have norm one, hence |z| ≤ δ = 1/N by the Frobenius bound.
The FP64 audit checks that Guo TV from uniform is at most tanh(δ/2)
(the likelihood ratio span bound). For Taylor, the pointwise exponential
remainder is at most exp(δ) δ²/2. Normalization costs at most the summed
remainder divided by the sum of linear weights in TV, giving a bound of
exp(δ) δ² / [2(1−δ)]. These are local checks on the same input. They do
not bound errors after composing residuals, nonlinearities and post-LNs.

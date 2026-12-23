# Quantum attention | Results and assumptions

Research review  /  22 December 2026     •     Companion to the paper outline

Strong scaling makes a running mean a close approximation to the scaled attention head. In the frozen GPT-2 tests, that approximation preserved the scaled model’s behavior while both models lost predictive quality relative to their original versions. A separate readout experiment shows how much modeled latency rises when more greedy decisions must agree.

## 1   Which comparisons belong together?

| Study | Input and output | Reference and criterion | Scope |
|---|---|---|---|
| §§2–3 · Approximation | Visible prefix → head vector or next-token distribution | Uniform weights for the theorem. Mean pooling for predictive TV. Original model for NLL. | A head-level guarantee needs additional stability assumptions to extend through a network. |
| §4 · Quality | Frozen models → next-token distribution | Each model’s original prediction. TV ≤ 0.05 and increase in negative log-likelihood (ΔNLL) ≤ 0.10 nat. | Compare changes within each tokenizer. K counts independent draws per attention row. |
| §5 · Resources | Known classical query, keys and values → one state or one weighted vector | Direct state preparation or exact cached classical aggregation, respectively. | Logical work per query and head. The conversion to seconds depends on hardware. |
| §6 · Readout | Synthetic decoder, no cache → first greedy token | Agreement with the same decoder without sampling. Measured CPU time provides the deadline. | m counts copies per stage of a combined hidden row. Two stages reconstruct magnitudes and signs. |

## 2   Classical approximation and the temperature sweep

| Evidence | Design and baseline | Result | Limit on interpretation |
|---|---|---|---|
| Analytical bound | Unit input rows, global Frobenius scale √N and common valid weight scale. Compare allowed weights to uniform. | TV ≤ tanh(1/(2N)). Head vector error ≤ spectral norm of the value projection divided by N. | A running prefix mean avoids pairwise scoring. The proof assumes the global denominator. |
| Cancellation example | Synthetic residual cancellation followed by normalization, N = 256. | Head output error 0.0000305. Final state trace distance 0.999998. | A concrete counterexample rules out unconditional propagation of the head bound. |
| Multilayer pilot | Six paired random models, three layers, width 32, causal N = 256. | Scaled versus mean predictive TV 0.000000706. Original versus scaled TV 0.01069. | Synthetic diagnostic only. |
| Frozen pilot | 20 documents at each of five lengths from 64 to 1,024. One target per document. | At N = 256, Frobenius scaling raised NLL by 8.9386 nats. Predictive TV to mean was 0.00000260. | Sampled targets give limited evidence about corpus-level performance. |

Sources · `mean_pooling_followup/docs/06_mean_pooling_followup.md` · `mean_pooling_followup/results/pilot_tables.md` · `classical_evaluation/results/evaluation_tables.md` · `pretrained_evaluation/results/pilot20/tables.md`

Phase 9 used 20 WikiText-2 articles at N = 256. The first two columns of results use spectral scaling for inputs and weights. The sweep separately multiplies the original scores by t. At t = 0 the model uses mean pooling. At t = 1 it uses the original scores.

| Model | TV to mean | ΔNLL vs original (nat) | First t at ΔNLL ≤ 0.10 | TV to mean there | Last t at TV ≤ 0.01 |
|---|---|---|---|---|---|
| DistilGPT2 | 0.00015103 | 8.93853 | 0.75 | 0.8713 | 0.00225 |
| GPT-2 Small | 0.00013870 | 7.74216 | 0.85 | 0.8782 | 0.00200 |

Both spectral variants matched every tested greedy prediction from mean pooling. No grid point met both illustrative thresholds. The same articles informed selection, so these operating points remain exploratory.

Sources · `normalization_sensitivity/results/comparison_refined256/tables.md`

## 3   Prediction quality across frozen checkpoints

Phase 11A selected settings on 20 articles and evaluated 18 others. DistilGPT2 missed the TV limit at t = 0.925. GPT-2 Small passed at t = 0.90 under ideal attention. For GPT-2 Small with polynomial replay and sampling, 435 draws gave TV 0.0511 and 15,625 gave 0.0371.

Phase 11B calibrated on 32 WikiText articles and tested 32 news articles. All three models passed the mean criteria at t = 0.925. Only OPT passed both marginal upper limits. Phase 11C retained the calibration and tested 64 new news articles at N = 256. The table includes the top-k alternatives.

| 11C model | Policy | Mean TV | TV upper | Mean ΔNLL | ΔNLL upper | Means / upper limits |
|---|---|---|---|---|---|---|
| Pythia-160M | top64 | 0.04491 | 0.05345 | 0.02040 | 0.07379 | Pass / Fail |
| Pythia-160M | t0.925 | 0.05230 | 0.06504 | -0.00299 | 0.04505 | Fail / Fail |
| OPT-125M | top128 | 0.03558 | 0.04042 | 0.03437 | 0.06741 | Pass / Pass |
| OPT-125M | t0.925 | 0.03947 | 0.04473 | -0.01864 | 0.01252 | Pass / Pass |
| SmolLM2-135M | top128 | 0.02085 | 0.02454 | -0.01943 | -0.00167 | Pass / Pass |
| SmolLM2-135M | t0.925 | 0.04071 | 0.04559 | -0.00156 | 0.03079 | Pass / Pass |

ΔNLL is in nats. Upper limits here are marginal. For Pythia, top-64 passes on means but its TV upper limit exceeds 0.05. At t = 0.925, 151 of 9,216 Pythia rows exceeded the 0.001 precision tolerance in the FP32 comparison with FP64.

Sources · `matched_comparison/docs/QC_HANDOFF_PHASE11AB_2026-12-19.md` · `Phase11C/results/quality_summary.csv` · `Phase11C/QC_HANDOFF_PHASE11C.md`

## 4   Independent sampling at the original score scale

Phase 11D used 64 fresh news articles, two targets per article and nested contexts. Only the final position received simulated sampling noise. Approximate simultaneous bootstrap bands cover 54 means with resampling by article. Each pair must clear both upper limits.

| Model | N | 64 · TV | 64 · ΔNLL | 435 · TV | 435 · ΔNLL | 15,625 · TV | 15,625 · ΔNLL |
|---|---|---|---|---|---|---|---|
| Pythia-160M | 256 | 0.08079 | 0.05958 | 0.03524 | 0.04141 | 0.00568 | 0.00332 |
| Pythia-160M | 512 | 0.07727 | 0.09568 | 0.03372 | 0.03385 | 0.00560 | 0.00276 |
| Pythia-160M | 1,024 | 0.08591 | 0.10009 | 0.03665 | 0.01442 | 0.00550 | 0.00562 |
| OPT-125M | 256 | 0.10100 | 0.10972 | 0.04033 | 0.05625 | 0.00695 | 0.00537 |
| OPT-125M | 512 | 0.10444 | 0.17131 | 0.04015 | 0.05131 | 0.00714 | 0.00429 |
| OPT-125M | 1,024 | 0.11888 | 0.10995 | 0.04279 | 0.02418 | 0.00729 | 0.00827 |
| SmolLM2-135M | 256 | 0.09331 | 0.09157 | 0.03719 | 0.03664 | 0.00605 | 0.00303 |
| SmolLM2-135M | 512 | 0.09507 | 0.08690 | 0.04060 | 0.04272 | 0.00647 | 0.00329 |
| SmolLM2-135M | 1,024 | 0.10452 | 0.14542 | 0.04001 | 0.01464 | 0.00643 | 0.00045 |

All numeric outcomes above are upper bounds. At 64 draws no pair passed. At 435 and 15,625 all nine passed. The smallest passing budget on this grid was 435. Intermediate budgets remain untested. The result excludes GPT-2 Small, which had a different replay protocol in Phase 11A.

Sources · `Phase11D/results/joint.csv` · `Phase11D/QC_HANDOFF_PHASE11D.md`

## 5   How access and output change the cost

| Construction | Assumptions | Observed or estimated result | What the number measures |
|---|---|---|---|
| 10A–C · Polynomial preparation | N = 256, row tolerance 0.001, spectral matrix access. DistilGPT2 at 0.75 and GPT-2 Small at 0.85. | Median log₁₀ matrix calls of 14.06 and 15.56 with measured partition sums. Using analytical lower bounds on those sums gives 18.92 and 21.53. | Sufficient query budgets for a smooth polynomial extension with fixed-point amplification. |
| 10D · Centered keys | Known query, stored classical keys, 20 held-out articles. Same model order and multipliers. | Median query reductions of 26.5× and 54.2× against uncentered access. At t = 1, loader estimates reach 7.45 and 26.6 billion Toffoli gates. | Centering preserves softmax. Query reductions leave lookup, synthesis and routing costs to evaluate. |
| 11C · Balanced factorization | Pythia layer/head L11/H8. Compare paired bounds for identical scores. | Median bound reduction of 48.61×. Selected loader median log₁₀ CCX of 104.91 at t = 0.925 and 110.56 at t = 1. | A tighter score bound changes a sufficient cost estimate. The SmolLM2 95th percentile rose from 18.56 to 19.12 in log₁₀ units. |

Sources · `docs/QC_HANDOFF_PHASE10_2026-12-19.md` · `docs/QC_HANDOFF_PHASE10D_2026-12-19.md` · `Phase11C/QC_HANDOFF_PHASE11C.md`

Phase 11D fixes an unfused SelectSwap circuit with 512 clean work qubits, at least 26 bits, head width 64 and row tolerance 0.001. CCX denotes a Toffoli gate. One complete signal alone uses at least 16N − 56 CCX. The direct state baseline uses N − 1 rotations and N − 2 controlled-X gates. Its host operations appear separately.

| N | Loader floor C per state | Direct gates | Direct host ops | Vector ops A | 435C in CCX | 435C / A | A / (435C) |
|---|---|---|---|---|---|---|---|
| 256 | 284,580 | 509 | 37,879 | 66,750 | 123,792,300 | 1,854.57 | 0.00053921 |
| 512 | 443,428 | 1,021 | 76,279 | 133,566 | 192,891,180 | 1,444.16 | 0.00069244 |
| 1,024 | 736,100 | 2,045 | 153,591 | 267,198 | 320,203,500 | 1,198.38 | 0.00083446 |

For classical vector output, A = 261N − 66. If one CCX costs at least 0.000835 times the average counted scalar operation, the loader alone consumes the classical budget at all three lengths for 435 preparations. This sufficient condition excludes memory traffic, parallel depth and interlayer work. The ratio of counts cannot establish a latency ratio.

Sources · `Phase11D/docs/PROOF.md` · `Phase11D/results/floors.csv`

## 6   First-token latency at fixed agreement

Zitian’s synthetic decoder uses 12 layers, width 768, 12 heads and 128 input tokens. The CPU median was 183.299 ms on a Xeon Platinum 8573C with four OpenBLAS threads, nine timed runs after two warm-ups on one prompt. The agreement study used 100 separate pairs across four weight sets. Each pair supplied one reference decision and one simulated decision at each budget.

The projection assumes 1,000 parallel engines, one microsecond per complete sample in each stage, and zero extra overhead. For 1,409 rows, total samples equal 2 × 1,409 × m. Stage barriers give modeled milliseconds of 0.002 × (11 × ceil(128m/1000) + ceil(m/1000)).

| m per row per stage | Total copies | Observed agreement | Conditional 95% interval | Modeled ms | × CPU median |
|---|---|---|---|---|---|
| 23,918 | 67,400,924 | 54% | 44–63% | 67.412 | 0.3678× |
| 65,039 | 183,279,902 | 76% | 67–84% | 183.282 | 0.9999× |
| 265,752 | 748,889,136 | 87% | 80–93% | 748.906 | 4.0857× |
| 2,391,765 | 6,739,993,770 | 98% | 95–100% | 6,739.996 | 36.7705× |

| Agreement target | Smallest tested m meeting target | Observed agreement | Projected time / CPU |
|---|---|---|---|
| 80% | 265,752 | 87% | 4.09× |
| 85% | 265,752 | 87% | 4.09× |
| 90% | 2,391,765 | 98% | 36.77× |
| 95% | 2,391,765 | 98% | 36.77× |
| 99% | None tested reached target | Peak 98% | Unresolved |

These targets use observed agreement. At the largest tested budget, the reported interval spans 95–100%. The 99% point target was missed, but this sample cannot exclude 99% population agreement. The time projections use the manuscript schedule and do not measure a quantum device.

Sources · `Overleaf_QC/zitian_readout.tex`

## 7   Cross-audit priorities before submission

| Reviewer proposed | Question to resolve | Evidence to retain |
|---|---|---|
| Sane · timing | Does the fixed-target experiment reuse the four published-in-draft budgets or a finer grid? | Check the original run log and prompt IDs against the reconstructed 4.09× and 36.77× results. Keep measured CPU and assumed quantum throughput distinct. |
| Zitian · resource model | Can one state be reused, or can tables be fused across rows? | Check the minimum amplification schedule and the treatment of classical preprocessing. Reprice if either assumption changes. |
| Joint · paper scope | Which claims survive across the two protocols? | Use separate figures for predictive fidelity and greedy agreement. The 435 attention draws cannot replace the two-stage hidden-row copy count. Keep model extensions pending until data arrive. |

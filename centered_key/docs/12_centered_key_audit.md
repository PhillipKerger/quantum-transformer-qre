# Phase 10D | Coherent centered-key diagonal encoding

**Sane Wu · 19 December 2026 · Resource audit of a single attention row**

## Decision

For a known classical query and an ordinary classical KV cache at length 256, our implementation favors computing the attention probabilities on the host and preparing the desired quantum state directly if a quantum consumer needs it. When a downstream computation specifically needs repeated coherent access to the score diagonal, a frozen center, grouped partition-sum bound and a bounded-width SelectSwap lookup provide a working alternative. The gap between these tasks matters for the resource ledger.

The audit supplies an explicit unitary for the score diagonal. We compiled examples with the actual head width and simulated small circuits. Costing the following QSVT and fixed-point amplification stages uses analytic budgets from Phase 10A–10C. We have not synthesized those stages. No hardware timing or quantum advantage is inferred.

[Figure with the main results](../results/oracle_audit.pdf) · [Reproduction and files](../README.md)

## Results on previously unused articles

Twenty WikiText-2 articles used for Phases 8–10C provide the paired replay. Twenty more eligible articles were drawn without replacement from the remaining corpus using seed 20261220. The two sets have no article in common. We used the previously selected t without tuning it on the new articles and also ran native \(t=1\). All checkpoints are frozen. The main comparisons use N=256, one held-out final target per article, head width 64, and row-state error budget 0.001.

| Model and t | Raw median queries | Fresh mean median | Frozen mean median | Frozen p95 | Median loader CCX with 441 wires |
|---|---:|---:|---:|---:|---:|
| DistilGPT2 0.75 | 2.66 million | 166,464 | 159,066 | 527 million | 1.31 billion |
| DistilGPT2 1.00 | 31.47 million | 956,223 | 907,864 | 72.6 billion | 7.45 billion |
| GPT-2 Small 0.85 | 33.95 million | 911,531 | 892,669 | 627 billion | 7.33 billion |
| GPT-2 Small 1.00 | 164.05 million | 3.26 million | 3.24 million | 22.4 trillion | 26.61 billion |

The unit is a signal query including the controlled and inverse variants needed to prepare one square-root softmax row. The model-specific samples have 1,440 and 2,880 head/layer rows per operating point. These rows share 20 articles. All table entries are descriptive quantiles. The budgets use a group-wise lower bound on the partition sum. They avoid granting the quantum routine a free exact classical softmax computation. The CCX column counts only data access and the extra control for the loader. Costs for reflections, phase synthesis, state aggregation with V and subsequent layers are outside the table.

At the two selected temperatures, the median **paired** raw-to-frozen ratio was 26.5× and 54.2×. Such ratios use both costs from each individual row and differ from dividing two column medians. The frozen policy improved on the uncentered policy in 98.1% and 98.9% of rows. Relative to recomputing the exact prefix mean, its cost stayed within a factor of two on the high side for 96.6% and 97.7% of rows. The spread is substantial. In particular, expensive individual heads make estimating total cost by multiplying the median by the number of heads unreliable.

The classical scalar-temperature rollouts produced held-out mean NLL changes of +0.01685 nats (4.17420 to 4.19105) for DistilGPT2 and +0.05807 (3.29076 to 3.34883) for GPT-2 Small. These are ordinary frozen-model forward passes. They do not establish end-to-end utility of an approximate quantum circuit. The new samples come from the same corpus, and the checkpoints belong to the same model family.

## 1. Exact diagonal construction

Let \(K=(k_i)_{i=1}^N\) be the cached keys in one head, q the final query, \(d_h=64\), and \(c\) a vector common to the allowed keys. Define
\[
y_i=\frac{t}{\sqrt{d_h}}q^\top(k_i-c),\quad
M=\max_i\|k_i-c\|_2,\quad
B=\frac{t\|q\|_2 M}{\sqrt{d_h}} .
\]
The shift \(-tq^\top c/\sqrt{d_h}\) is independent of i. Softmax is unchanged for any such c. A zero query, zero radius or zero temperature gives uniform attention directly. Otherwise \(x_i=y_i/B\in[-1,1]\).

Use an index register, one flag and a six-qubit feature register. For each key let \(r_i=\|k_i-c\|_2\) and \(u_i=(k_i-c)/r_i\). A zero residual may use any unit direction, since its flag-zero amplitude vanishes. A multiplexed rotation with half-angle \(\arccos(r_i/M)\) followed by a signed binary amplitude tree produces
\[
 U_K |i\rangle |0\rangle |0^6\rangle =
 |i\rangle ((r_i/M)|0\rangle+\sqrt{1-r_i^2/M^2}|1\rangle)|u_i\rangle.
\]
Let \(U_q|0^6\rangle=|q/\|q\|_2\rangle\). The real signal unitary is \(U=(I\otimes I\otimes U_q^\dagger)U_K\). Projecting the flag and feature registers to zero, with all lookup scratch returned to zero, gives
\[
 (\langle 0|_{\rm work})\,U\,(|0\rangle_{\rm work})
 =\sum_i \frac{q^\top(k_i-c)}{\|q\|_2 M}|i\rangle\langle i|.
\]
The index is preserved. A coherent query is therefore valid in superposition over **keys**. The circuit specializes to a known query. It does not provide superposition access over unknown queries for free.

For a signed real vector of length \(2^h\), each internal node rotates by twice the angle of its two child norms. The bottom level uses atan2 of the signed pair directly. This permits negative components without a separate sign lookup. Each key needs 63 direction angles and one magnitude angle. The query uses 63 angles compiled as Gray-code uniformly controlled rotations. Each table at depth j is addressed by the key index and the already prepared j feature bits. Read, rotate, then reverse the read. External control gates only the rotations. Unconditional read/unread pairs cancel on the inactive branch. The query multiplexer's Gray-code CNOT cycle also cancels there. Reversing the gate list and negating rotation angles supplies the adjoint.

**Access assumption.** The construction uses classical, materialized per-head Q and K. Guo et al. start from input and weight block encodings. To obtain these classical arrays from an upstream quantum state one would have to charge projection, extraction and rewriting, or design a different coherent source. The two access models cannot be silently substituted.

## 2. Cache policy

For N=256 the frozen policy sets \(c=\bar k_{1:224}\), computed before appending any of the last 32 keys. A running sum retains the current mean for bounding the partition sum. Each append writes 63 direction words and one magnitude word. If the new radius exceeds the previous maximum, the old directions remain valid. Only prior magnitude angles must be refreshed. Store each scalar norm alongside the table to support this update. In a circuit with hard-wired QROM these edits can require gate-list patches or recompilation. We count logical data words touched, with no claim that hardware or compiler update time is proportional to that count.

| 32 appends from length 224 to 256 | DistilGPT2 at 0.75 | GPT-2 Small at 0.85 |
|---|---:|---:|
| Rebuild every row at every step, angle words | 492,544 | 492,544 |
| Fixed center, median writes | 2,048 | 2,048 |
| Fixed center, mean writes | 2,207.8 | 2,168.5 |
| Fixed center, p95 writes | 3,009 | 2,557 |
| No prior magnitude refresh needed | 72.0% | 85.7% |

The median reduction is 240.5× for incremental writes, or 30.94× including the 14,336 initial words in both approaches. Each fully populated key table uses 52 KiB at 26 bits per word, excluding norms, centroids and physical memory overhead. For the same precision, 63 query words are updated separately for each query. The fresh-mean baseline rebuilds the signed tree on every append. This is a comparison against that specified baseline, with no claim that all dynamic-centering algorithms must rebuild every entry.

For the original articles we additionally scored 276,480 head/layer/step combinations across 32 successive prefixes, the two temperatures in each checkpoint, and both checkpoints. We applied a 256-slot uniform input and masked the invalid positions, so the denominator in the success calculation uses 256 throughout. The projected invalid branches and the comparator for the mask need extra gates beyond the modeled signal calls. The mean-based schedule gave median aggregate query counts per 32-step head/layer trajectory of approximately \(10^{7.03}\) and \(10^{7.88}\) at the selected t. Positions are fixed within the window, with ordinary teacher-forced next-token prefixes. This tests append-only decoding. It does not test a sliding window with dropped tokens or new generations. The first replay batch was also evaluated separately at length 224, with zero observed differences in the initial centered radii.

## 3. Lookup construction and pricing

We implemented a clean, fully reversible SelectSwap variant inspired by [Low, Kliuchnikov and Schaeffer](https://arxiv.org/abs/1812.00954). For a table of L words of b bits, select a block of \(\lambda\) words using the high address bits. Use a coherent binary prefix traversal. The first address bit supplies the first flag for free in the Toffoli count. Each of the remaining internal nodes computes and uncomputes one AND. The low bits route the selected word to slot zero with \(\lambda-1\) word swaps. Each Fredkin decomposes into two CX and one CCX. After the rotation the entire lookup is reversed. Our specific cost and temporary workspace are
\[
 C_{\rm lookup}=4\max(0,L/\lambda-2)+2b(\lambda-1),\qquad
 W_{\rm lookup}=b\lambda+\max(0,\log_2(L/\lambda)-1).
\]
The level sizes are \(N,N,2N,4N,8N,16N,32N\). We minimize this cost separately at every level over powers of two within the chosen clean-workspace cap. The data register can be reused between levels. This accounting uses no measurement-based uncomputation. The hard-wired CNOT data writes are counted separately in the full-size compilations.

| Lookup choice, N=256 and b=26 | Controlled oracle wires | CCX per ordinary loader | CCX per controlled loader |
|---|---:|---:|---:|
| Binary traversal only | 55 | 65,480 | 65,844 |
| At most 256 lookup work wires | 234 | 10,524 | 10,888 |
| At most 512 lookup work wires | 441 | 8,188 | 8,552 |
| Minimum CCX within this design family | 856 | 7,996 | 8,360 |

The 441-wire choice uses widths \([4,4,8,8,16,16,16]\). It gives up 2.4% in ordinary loader CCX relative to the minimum, saving 415 wires. The counts include the index, feature, flag, lookup work, external control and an auxiliary AND. They describe an isolated controlled loader only. They do not include the rest of QSVT. Four full-size controlled examples at this width use 421,504–422,604 CX, 8,552 CCX, 490 single-qubit Ry and 28 X gates per call. This many Clifford gates and the connectivity required to route them should be retained in any future wall-time estimate.

The ordinary key loader uses seven b-bit controlled rotations, each decomposed into \(2b\) elementary Ry plus CX operations. Adding the query tree gives 427 elementary Ry. Controlling the loader externally costs \(14b=364\) additional CCX and 63 additional Ry. The explicit gate lists agree with these formulas. The separate ideal-QRAM sensitivity track assumes free lookup implementation and still records fourteen logical word lookups and inverse lookups per signal query. The word count in the QROM case describes the logical table interface, not the number of memory cells touched by the compiled circuit.

## 4. Precision and a schedule without exact Z

The main schedule uses \(b=26\) stored bits for each half-angle on a full \(2\pi\) circle. For a nearest-grid rotation, the implemented Ry differs from the desired one in operator norm by at most \(\pi 2^{-b}\). A multiplexed layer is block diagonal, so its norm error uses the worst angle at that layer. Telescoping over the 7 key and 6 query layers gives
\[
\|\tilde x-x\|_\infty\le 13\pi 2^{-b},\qquad
\eta=\|\tilde y-y\|_\infty\le B\,13\pi 2^{-b}.
\]
We require \(\eta\le\epsilon/4\). The maximum supported B at the main budget is about 410.8. Larger scales require more bits or a different schedule. A fixed table precision avoids re-encoding old directions on every query. The angular guarantee is conditional on correctly rounded tree angles, valid Q/K norms and reversible exact arithmetic in the ideal rotations. Float64 construction in this study provides numerical checks, without formal interval certificates on every angle.

The rounded loader defines a new exact real diagonal if reused consistently with its exact inverse. Along the straight-line logit interpolation, the derivative norm of the square-root softmax amplitudes is one half the standard deviation of the perturbation under the intermediate distribution. Hence the row-state change from angle rounding is at most \(\eta/2\). This avoids multiplying the table-angle error by the total amplification length. The argument does not cover arbitrary inconsistent gate faults or additional gate-synthesis error.

For a partition into contiguous groups \(G\), the precomputed group mean keys give the lower bound
\[
 Z=\sum_i e^{y_i}\ \ge\ 
 \sum_G |G|\exp\left[\frac{t}{\sqrt{d_h}}q^\top(\bar k_G-c)\right]=Z_{\rm lo}.
\]
At N=256, groups of 16 require 16 cached 64-dimensional mean vectors, 1,024 scalar products at the multiply level and 16 exponentials per query. The single-mean bound uses one dot product. A partial group uses only its observed keys. The group bound is at least as strong as the global mean bound by Jensen's inequality. We also record a retrospective measured-Z scenario for comparison. After rounding, \(\log\tilde Z\ge \log Z_{\rm lo}-\eta\). For \(S\) uniform input slots, define
\[
 \rho_{\rm lo}=\exp[(\log Z_{\rm lo}-\eta-\log S-B)/2].
\]
The Chebyshev approximation in [Phase 10B](../../scale_aware/docs/11_scale_aware.md) uses the target \(e^{B(x-1)/2}/2\) and an absolute tolerance of \(\epsilon\rho_{\rm lo}/8\) on the unhalved polynomial. Its coefficient sum ensures the bound for the arbitrary-parity transform in [Gilyén et al., Theorem 56](https://arxiv.org/pdf/1806.01838). The resulting conditional normalized-state contribution is at most \(\epsilon/4\). We choose the conservative success amplitude \(a_{\min}=(1-\epsilon/4)\rho_{\rm lo}/2\) and use the smallest odd
\[
 L\ge\operatorname{acosh}(4/\epsilon)/\operatorname{atanh}(a_{\min})
\]
as in [Yoder, Low and Chuang](https://arxiv.org/pdf/1409.3305). The failure amplitude is at most \(\epsilon/4\), contributing at most \(\sqrt2\epsilon/4\) in state norm up to a global phase. With the table rounding and polynomial errors, an additional implementation allowance of \(\epsilon/4\) keeps the combined idealized bound below \(\epsilon\). We count \(L(d+1)\) diagonal calls for polynomial degree d, including one externally controlled call per preparation. For tiny probabilities the log-domain small-angle evaluation from Phase 10C is used.

The loader cost column therefore uses \(L[(d+1)C_{\rm lookup,total}+364]\) CCX. The elementary Ry count is \(L[(d+1)427+63]\). As a sensitivity measure, the synthesis error bits field reserves \(\epsilon/8\) across loader rotations by the hybrid bound. The remaining implementation allowance must cover QSVT phase synthesis, amplification phases and any other approximation. No fault-tolerant T-count has been assigned. The loader is a diagonal signal input to the alternative single-row procedure of [Guo et al., Appendix E.6](https://arxiv.org/html/2402.16714v3). The original assumptions do not by themselves guarantee this access.

## 5. The matched-output classical baseline

For classical q and K, computing all 256 inner products of length 64 takes 16,384 multiplications and 16,128 additions, plus scaling and normalization. Form \(a_i=e^{(z_i-\max z)/2}\) and normalize a by its Euclidean norm. This is exactly the desired vector of square-root softmax amplitudes. A classical consumer can use the vector directly. For a quantum consumer, signed binary tree preparation compiled by Gray-code uniformly controlled Ry gates gives a unitary using **8 wires, 255 Ry and 254 CX**, with no amplification. It can be reversed. Host preprocessing includes an \(O(Nd_h)\) dense pass and \(O(N\log N)\) angle conversion, with new angles needed for each query. The comparison uses the same single known query and the same quantum state output. This baseline alone does not supply a coherent individual-score oracle for arbitrary queries.

Four direct state-preparation circuits were simulated at N=256. The largest observed state error was below \(8.4\times10^{-8}\). On the local arm64 host, single-thread NumPy measurements of resident float64 operands took approximately 5 microseconds per row for computing the amplitude vector, roughly 96–97 microseconds including direct state angle conversion, and about 387–391 microseconds to rebuild key angles with a given center. These timings cover small CPU kernels. They exclude model inference, data transfer, runtime recompilation, quantum execution and gate synthesis. The separately measured append kernel includes direction angles and a norm, with root updates priced separately as writes. The machine-readable timing file records nine repeated batch averages over 48 example rows per model. Timing is machine-dependent.

The direct method has a clear gate-count advantage for the tested classical-input row-state task. Both methods depend on the classical Q/K interface. A coherent upstream Transformer or a workload where a diagonal is itself the required product demands a separate comparison. No end-to-end hardware crossover follows from these results.

## 6. Test coverage and limitations

* Replayed 25,920 final rows across N=64, 256 and 512 on the pilot and new 256-token evaluation. At matched Phase 10 conditions the largest observed change in the recalculated centered scale was below \(9\times10^{-14}\). Native t=1 and the selected multipliers were both tested at 256.
* Generated an ordinary and an externally controlled 4-key, 4-feature, 5-bit QASM example. The 16- and 18-wire simulations checked every projected column, superposition inversion, inactive control and scratch cleanup. Projected circuit error relative to the quantized diagonal was below \(4\times10^{-16}\). The coarse toy table's error relative to the unrounded diagonal was 0.0687. These are different measurements.
* Full dimension loader samples were selected by document order, layer and head before comparing errors. The 96 query/key samples were each checked using fresh and frozen centers, producing 192 checks. Maximum logit rounding error was \(1.53\times10^{-6}\), maximum state error after the rounded-signal polynomial was \(6.44\times10^{-6}\), and maximum attention TV was \(5.59\times10^{-6}\). Four rows with B above 36 were cross-checked by evaluating the polynomial at 80 decimal digits. The large-scale cost tables include harder rows than the numerical sample. Their costs rely on analytic bounds.
* Eight full-size controlled loader gate lists were compiled and counted across two workspace choices. The full-size loaders were not state-vector simulated. The executable small circuits, deterministic construction, numerical loader replay and query model together test different parts of the argument.
* The smaller mean-based schedule and the primary group-based schedule differ in classical preprocessing and success guarantees. The 32-step trajectory totals use the mean-based schedule. The 256-token headline figures use the group schedule. All counts are conditional construction budgets, with no algorithm-independent lower bound asserted.

### Files for verification

The [loader gate counts](../results/compiled_counts.csv), [cache writes](../results/cache_updates.csv), [paired schedule comparisons](../results/strategy_pairs.csv), [row query summaries](../results/schedules.csv), [loading budgets](../results/loader_budget.csv) and [precision checks](../results/loader_checks.csv) provide the numeric ledger. The [small QASM](../results/toy_oracle.qasm) and [controlled QASM](../results/controlled_toy_oracle.qasm) use the data in [toy_verification.json](../results/toy_verification.json). The register convention and offline reproduction commands are in the [README](../README.md).

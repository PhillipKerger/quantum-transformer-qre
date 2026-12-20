# Phase 10A–10C | Scale-aware quantum softmax resource estimates

**Sane Wu · 19 December 2026 · Exploratory calculations and reproducible numerical checks**

## Finding

At an attention temperature that retains most sampled next-token utility, the cost of a particular quantum softmax construction depends strongly on two choices. The first is the interval on which the exponential must be accurate. The second is the operation supplied as an input oracle. Even with the same spectral matrix oracle, a smaller promise interval and a bounded continuation of the exponential change the estimated query counts by many orders of magnitude. A large cost obtained from the full-interval Taylor construction provides no lower bound on quantum attention.

The quantity estimated here is **the number of queries to prepare the square-root softmax state of one final query in one head of one layer**. This is an intermediate state of Guo et al. The estimates exclude converting amplitudes to probabilities for value aggregation, subsequent projections, LayerNorm, the feed-forward network, successive layers and classical readout. There is no measured quantum runtime, complete logical circuit, or physical qubit estimate in this phase.

### Results at the two selected operating points

The frozen DistilGPT2 and GPT-2 Small evaluations use the same 20 WikiText-2 articles and target positions as Phase 9. For N=256, the first measured inverse temperature multipliers with a sample mean increase in target NLL of at most 0.1 nats were 0.75 and 0.85. These points were selected on the evaluation sample.

| Model | t | Native NLL | NLL at t | ΔNLL bootstrap interval | TV to native | Top-1 agreement with native | Rows |
|---|---:|---:|---:|---|---:|---:|---:|
| DistilGPT2 | 0.75 | 4.16355 | 4.23809 | [−0.124, 0.285] | 0.161 | 85% | 1,440 |
| GPT-2 Small | 0.85 | 3.48550 | 3.58169 | [−0.007, 0.240] | 0.064 | 90% | 2,880 |

The descriptive intervals from Phase 9 cross the tolerance. A confirmatory utility-equivalence claim would require independent evaluation. The TV in this table compares final vocabulary distributions. The approximation error budget below applies to a single attention amplitude vector. A small row error does not establish a small next-token NLL change.

All following entries use a **row state error budget of 0.001**, observed partition sums and fixed-point amplification. The workload unit for the first table is one invocation of the matrix score block encoding or its inverse, including controlled calls. Entries give the median of the base-10 logarithm of calls over head, layer and article. A value of 14 indicates about ten trillion calls. The displayed precision aids reproducibility. Real implementation uncertainty is much larger.

| Spectral score matrix | DistilGPT2 median log₁₀ calls | GPT-2 Small median log₁₀ calls | Additional information |
|---|---:|---:|---|
| Full-domain Taylor LCU | 5,788.82 | 9,389.53 | Full normalized domain |
| Full-domain Chebyshev QSVT | 5,790.11 | 9,391.03 | Full normalized domain |
| Local Taylor LCU | 89.32 | 112.68 | Entry bound from Q and K norms |
| Smooth QSVT extension | 14.06 | 15.56 | Same Q and K norm bound |

The local Taylor schedule lowers the median sufficient degree from 36,212.5 to 29 in DistilGPT2 and from 58,748 to 35 in GPT-2 Small. Its median log₁₀ success probability remains −173.73 and −219.86, respectively. The smooth extension trades larger degrees (median log₁₀ degree 8.48 and 9.16) for much less amplitude amplification. These figures are **sufficient budgets for specified constructions**, conditional on precision, certified scale bounds, and the assumed signal oracle. They do not rank the optimal possible algorithms.

| Alternative oracle | Unit counted | DistilGPT2 median / p95 log₁₀ calls | GPT-2 Small median / p95 log₁₀ calls |
|---|---|---:|---:|
| Centered row encoded with its L2 norm, LCU | Row block | 6.81 / 25.37 | 7.78 / 41.01 |
| Q/K state overlap with centered keys, QSVT | Direct diagonal block | 5.00 / 8.24 | 5.59 / 11.63 |
| Known row extrema, QSVT | Direct diagonal block | 3.20 / 3.53 | 3.32 / 3.59 |

The last row assumes a stronger oracle supplying centered, rescaled scores and their extrema. It indicates around 1,590 and 2,070 diagonal queries per row. Classically computing all scores to construct that oracle would already perform the central classical scoring work. No ratio between rows of the two tables constitutes a runtime speedup.

See [degree, cost and prediction curves](../results/scale_and_cost.pdf) and [access assumptions and tail costs](../results/access_comparison.pdf).

## 10A | Audit of the mathematical contract

We pin [Guo et al., v3](https://arxiv.org/html/2402.16714v3) to match the existing project. Theorem S6 and S8 implement an entrywise polynomial via Hadamard powers and a linear combination of unitaries (LCU). S9 uses the square-root softmax state to form the attention row. Appendix E.6, Theorem S16, instead extracts a chosen row, encodes its entries on a diagonal via S7 and applies a polynomial eigenvalue transformation. Applying ordinary singular-value transformation directly to a dense score matrix generally transforms its singular values, which does not implement an elementwise softmax.

Two constants merit care. In S8 the target amplitudes involve the half-exponent. We use the actual Taylor coefficients of that half-exponent including the powers of two. In S16 the displayed scale 1/e applied to exp(x/2) has maximum 1/√e, above the half-unit bound in S4. Our arbitrary-parity schedule explicitly respects the half-unit bound in [Gilyén et al., Theorem 56](https://arxiv.org/pdf/1806.01838). That decision changes constant factors even in the original unit-scale case.

### The scores and the encoded object

Write the target final-query logits as \(z_k=t\,q_j^\top k_k/\sqrt{d_h}\), with \(d_h=64\). For any chosen offset c let \(y_k=z_k-c\) and \(Z=\sum_k e^{y_k}\). The desired state has amplitudes \(v_k=e^{y_k/2}/\sqrt{Z}\). All log-partition sums use the same offset as their corresponding scale.

* In the matrix route, the signal is \(X=Y/B\) with \(\|X\|_2\le1\). Under common spectral loading, \(B=t\|[X_{\rm in},1]\|_2^2\max_{w\in\{q,k,v\}}\|\widetilde W_w\|_2^2/\sqrt{d_h}\), where each weight matrix includes its affine bias. Replacing the maximum squared weight by the product of separate Q and K norms defines the QK variant. A Frobenius variant uses Frobenius norms throughout. All are per head and per layer. The effective scales are recalculated along each temperature's own hidden-state trajectory.
* For a promised single row only, the rank-one matrix \(|j\rangle y^\top\) has spectral norm \(\|y\|_2\). The minimum over c is attained at the row mean. This ideal row block has its own preparation cost.
* A direct diagonal signal only needs \(B\ge\max_k|y_k|\). With the midrange offset \(c=(\max z+\min z)/2\), one can choose \(B=(\max z-\min z)/2\). With \(\bar k\) denoting the mean key, an alternative sufficient bound is \(B=t\|q_j\|_2\max_k\|k_k-\bar k\|_2/\sqrt{d_h}\). A state overlap oracle could prepare the normalized query and controlled key states padded with orthogonal garbage for subunit lengths. The projected product then encodes their scalar products. Computing the means, enforcing the norm promises and enabling coherent lookups all require resources.
* The N=256 medians of B under the common spectral matrix contract are 26,637.35 and 43,217.21. The corresponding centered row L2 medians are 25.96 and 31.06. The half-range medians are 4.98 and 6.06. These differences quantify the importance of the input representation.

The original Phase 9 FF and SS interventions are controls with target \(z=QK^\top/\alpha_0\) and B=1. Other scenarios restore a scalar fraction of the native logits. For \(t=0\), the allowed row is uniform and can be prepared directly for a power-of-two support. This analytic point costs zero score queries and is omitted from logarithmic plots.

### Why partition sums matter

Before any row offset, 77.64% of DistilGPT2 rows and 75.76% of GPT-2 Small rows at the selected operating points have \(Z/N\) outside \([e^{-1},e]\). The ratio's medians are about 0.280 and 0.218. The unit-scale bound on the logits no longer applies. A constant shift multiplies both the target amplitude norm and the corresponding unscaled exponential normalization by the same factor if it only rescales a fixed polynomial. Reducing cost requires changing a promise, approximation, or implementation.

For a direct diagonal oracle with the exact range available, the ideal reference probability reduces to
\[
p_{\rm diag}=\frac{Z}{4N e^B}=\frac{1}{4N\,p_{\max}},
\qquad p_{\max}=\max_k\operatorname{softmax}(z)_k .
\]
This identity is invariant to row shifts. It explains why this optimistic contract avoids the global exponential penalty. It presumes access to information which the original matrix contract does not provide for free.

## 10B | Approximation degree and error budget

For the full normalized interval let \(s=B/2\) and \(g(x)=e^{s(x-1)}\). Its RMS over the actual row is \(\rho=\exp[(\log Z-\log N-B)/2]\). The implementation uses the logarithm throughout, even if the success probability underflows a floating point number. A sufficient uniform tolerance for the unhalved g is \(\tau=\epsilon\rho/8\). A componentwise error of at most \(\tau\) gives a vector error of at most \(\epsilon/8\) relative to the unnormalized target norm. Normalizing a perturbed nonzero vector changes the unit vector by at most twice this relative error. The polynomial allocation therefore contributes at most \(\epsilon/4\). An identical additive budget may be reserved for signal and synthesis imperfections before amplification. The latter allocation is an assumption until actual implementation errors are bounded.

**Taylor LCU.** With \(k=d+1\), the uniform tail of the scaled Taylor series is the upper tail of a Poisson variable of mean s. For \(k\ge s\) we use
\[
k\log(k/s)-k+s\ge-\log\tau.
\]
The row-only constant has block normalization \(\sqrt N\), per S8. Padding the omitted positive coefficient mass with a zero block gives \(C_{\rm LCU}=\sqrt N+e^{B/2}-1\) in the original exponential units. The ideal reference amplitude is \(\sqrt Z/C_{\rm LCU}\). Statistical summaries use sufficient degrees and the reference amplitude, with a safety margin for fixed-point schedules.

**Bounded Chebyshev QSVT.** The coefficients are \(e^{-s}I_0(s)\) and \(2e^{-s}I_k(s)\) for positive k, with I the modified Bessel function. All are nonnegative and sum to one, so every truncation divided by two obeys the arbitrary-parity bound. The tail equals a two-sided Skellam tail, as follows from the generating function of the difference of two independent Poisson variables of mean s/2. The Chernoff criterion is
\[
k\,\operatorname{asinh}(k/s)-(\sqrt{k^2+s^2}-s)\ge\log(2/\tau).
\]
This yields a sufficient degree for the amplitude transformation with \(C_{\rm QSVT}=2\sqrt N e^{B/2}\) and reference amplitude \(\rho/2\). Holding the scalar error fixed can greatly understate the required row accuracy. For a synthetic balanced row of length 256 and \(B=256\), the sufficient Chebyshev degree is 50 at absolute tolerance 0.001/8 and 194 with the row budget. The corresponding Taylor row degree is 349.

**Finite-grid minimax check.** Linear programs fit Chebyshev coefficients on a cosine grid for five scales and two absolute tolerances. The residual is bounded numerically between grid points by subtracting a longer Chebyshev series with analytic tail at most \(10^{-15}\) and applying Bernstein's trigonometric derivative inequality to the difference. For a residual of degree D on a uniform grid of M intervals in angle, the continuous supremum is bounded by the grid maximum divided by \(1-\pi D/(2M)\), plus truncation and numerical margins. We shrink the fitted polynomial by \(1/(1+u)\) for an estimated error envelope u, then divide by two. The unhalved error may rise to \(2u\). At B=256 and pre-shrink scalar tolerance \(10^{-6}\), the sufficient Taylor and Chebyshev degrees are 191 and 61. The grid LP produced degree 55 before rescaling. This is a numerical benchmark, with no certified optimality claim. The cost tables use the analytic truncation bounds.

### A smaller promised interval for Taylor LCU

Let \(R\le B\) bound \(\max |z_k|\). We take the smaller of B and \(1.00001\,t\|q_j\|_2\max_k\|k_k\|_2/\sqrt{d_h}\) for a numerical margin. For this audit there is no shift. The polynomial uses the original signal \(x=z/B\), but only needs accuracy for \(|x|\le R/B\). Choose d by the Taylor criterion with \(s=R/2\) and \(\rho_R=\exp[(\log Z-\log N-R)/2]\). The actual LCU coefficients still contain B. The resulting subnormalization is
\[
C_{\rm local}=\sqrt N+\sum_{k=1}^{d}\frac{(B/2)^k}{k!}.
\]
Computing this finite sum by log-addition is crucial. Replacing B by R in the coefficients would silently assume access to a different signal. The cost of deriving or certifying the entry bound is a separate term. High-precision checks at 8 measured rows with 80–170 decimal digits verified the polynomial and postselection formulas.

### Bounded extension using the same spectral matrix input

A small approximation interval alone does not remove the global QSVT boundedness condition. We derived the following sufficient construction for a certified upper bound \(z_k\le R\) using the same matrix signal. It also works with a one-sided bound. Let \(v=(Bx-R)/2\) and set
\[
h(v)=
\begin{cases}
 e^v & v\le0,\\
 2-e^{-v} & v>0 .
\end{cases}
\]
The function is continuously differentiable, bounded between 0 and 2 and has a 1-Lipschitz first derivative. For \(H(\theta)=h((B\cos\theta-R)/2)\), the derivative is Lipschitz with constant at most \(M=(B/2)^2+B/2\). Convolve H with the even, normalized Jackson kernel proportional to \(\left|\sum_{k=0}^{m-1}e^{iku}\right|^4\) on \([-\pi,\pi]\). Its nonnegativity preserves the range. The even trigonometric polynomial gives an ordinary polynomial in x of degree at most \(2m-2\).

For the normalized kernel, Parseval applied to the triangular coefficients gives
\(\mathbb E[4\sin^2(u/2)]=6/(2m^2+1)\le 3/m^2\).
Since \(|u|\le\pi|\sin(u/2)|\), symmetry cancels the first-order term and gives
\[
\|J_m*H-H\|_\infty\le M\mathbb E[u^2]/2\le 3\pi^2 M/(8m^2).
\]
Choose \(m\ge \sqrt{3\pi^2 M/(8\tau_R)}\) rounded up, with \(\tau_R=\epsilon\rho_R/8\). Dividing the polynomial by four guarantees the S4 bound everywhere. The reference amplitude becomes \(\rho_R/4\). This replaces the full-domain exponential dependence on B in the normalization with dependence on R, at the expense of a conservative high degree and the need for an entry bound. The nine small-scale convolution checks validated the bound numerically. For the large degrees only the analytic budget was evaluated. No QSVT phase sequence has been synthesized. This analysis makes no claim of historical novelty or optimality.

## 10C | Amplification, oracle accounting and verification

For a reference amplitude a, the success probability is \(a^2\). The known-amplitude comparison uses the smallest odd \(L\ge \pi/(2\arcsin a)\). With exact amplitude information, attenuating to \(\sin(\pi/(2L))\) permits exact amplification. The known-amplitude column is an optimistic ideal reference. For the [Yoder–Low–Chuang fixed-point schedule](https://arxiv.org/pdf/1409.3305), set the tolerated failure amplitude to \(\delta=\epsilon/4\), and choose the smallest odd
\[
L\ge\frac{\operatorname{acosh}(1/\delta)}{\operatorname{atanh}(a_{\min})},\qquad a_{\min}=(1-\epsilon/4)a .
\]
This follows from the failure-width formula \(w=\tanh^2(\operatorname{acosh}(1/\delta)/L)\). The imperfect vector bound justifies the amplitude margin if the declared budgets hold. L counts preparation and inverse preparation uses, including the initial preparation. The corresponding number of pairs is \((L-1)/2\). Very large lengths are reported as logarithms, with the small-amplitude limit used below \(e^{-34}\). Fixed-point success probability alone does not certify relative phases if this routine is used coherently over multiple different queries. Our contract fixes a single query.

**What is known before execution?** The first cost table uses measured \(\log Z\) to show instance sensitivity. Without that information, Jensen gives \(\log Z\ge\log N-B/\sqrt N\) for a matrix row with L2 norm at most B. A symmetric entry promise also gives \(\log Z\ge\log N-R\). Use the stronger bound when both apply. Centering by the mean gives \(\log Z\ge\log N\). With exact extrema and midrange centering, \(Z\ge e^B+(N-1)e^{-B}\). The schedules using these lower bounds condition only on the given scales and promises, though computing the scales may itself cost resources.

| Median log₁₀ matrix queries under the Q/K bound | DistilGPT2 observed Z | DistilGPT2 lower bound | GPT-2 observed Z | GPT-2 lower bound |
|---|---:|---:|---:|---:|
| Local Taylor LCU | 89.32 | 106.32 | 112.68 | 135.09 |
| Smooth-extension QSVT | 14.06 | 18.92 | 15.56 | 21.53 |

**Queries and workspace.** The binary LCU SELECT convention charges \(K=2^{\lfloor\log_2 d\rfloor+1}-1\) controlled score calls per preparation, with additional zero-padding for normalization as necessary. The arbitrary-parity eigenvalue transform charges d signal applications and one controlled signal application. Converting a score row to a diagonal via S7 counts two score-block uses per diagonal application. A direct diagonal oracle already supplies the signal. The fixed-point query budget is L times this per-prepare cost.

For orientation only, the workspace scenario assigns \(a_0=4(\max(\log_2 N,10)+2)\) score ancillas. The disjoint-register LCU convention charges \(K a_0+(K-1)\log_2 N+2(\lfloor\log_2 d\rfloor+2)+2\). The S7 diagonal and arbitrary-parity transformation use a block workspace proxy of \(2a_0+\log_2 N+4\). At N=256 the local Taylor workspace medians are 1,742 and 3,536 qubits versus 108 for the diagonalized QSVT proxy. These counts exclude data structures, system and amplification registers, routing, phase synthesis, and the implementation of any improved oracle. They must not be used as a full logical-qubit total.

**Data access.** Each matrix score query decomposes into two augmented-input calls and one call to each Q and K weight oracle. The access sensitivity table uses the original project's A0, A1 and B conventions for Frobenius loading only. A0 charges no loading, A1 charges tree rotations, B adds select-swap QROM. The affine head dimensions are 256 by 769 and 769 by 64, padded to powers of two. The sensitivity calculation uses at most 37 angle slots per underlying oracle and a hybrid error budget \(4Q\cdot37\cdot2\pi\,2^{-b}\le\epsilon/8\) for Q score calls. The precision bound is sufficient under this angle model. It is neither a minimal bit count nor a gate-level compilation. The charging convention adds one rotation slot for common-scale attenuation and omits tree construction, external controls, amplitude amplification phases and oracle implementation details. Spectral loading is still an assumed oracle. Transplanting Frobenius tree costs unchanged to spectral loading would overstate the concreteness of the estimate.

## Validation and limits

* 63,360 head/layer/query records were captured on the same 20 paired documents. Native, FF, SS and selected scalar t conditions used N=64, 256 and 512. Native N=1024 is a separate positional-edge diagnostic. N=2048 appears only in synthetic stress tests. The 28 conditions overlapping Phase 9 reproduced all 560 document NLLs exactly. All final-row attention TV recomputations matched to within \(10^{-6}\). The 20 articles remain the sampling units.
* 1,032 empirical summary groups, 600 synthetic stress scenarios and 36 conditional loading scenarios were evaluated. The main four state tolerances are \(10^{-2},10^{-3},10^{-4},10^{-6}\). All statistics are descriptive. Quantiles over heads are not confidence intervals. A per-document log-sum of separate row costs is included only as a tail diagnostic.
* At the selected N=256 operating points, direct range-diagonal Chebyshev replay on all 4,320 measured rows gave maximum amplitude-vector L2 errors of \(1.40\times10^{-5}\) and \(1.56\times10^{-5}\) for budget \(10^{-3}\). Maximum attention TV was \(1.38\times10^{-5}\) across models. At \(10^{-6}\) the maximum L2 error was \(1.23\times10^{-8}\) or less. These are classical numerical checks on the indicated oracle contract. They do not cover full-model error propagation.
* All scales are numerical estimates based on frozen float32 activations, with float64 reductions. Theoretical promises refer to ideal real-valued matrices. An independently certified norm oracle, fixed-precision construction and stable phase compiler remain open. The two checkpoints are related and both use pre-LN with affine projections. The paper's idealized architecture and its training behavior remain distinct research questions.

**Decision for the next audit.** Prioritize the cost of obtaining a row entry bound and a coherent centered-key diagonal signal. Compare that implementation with the smooth-extension matrix route under explicit preparation and readout charges. Use a held-out sample and assess the native operating point as well as the two selected temperatures. No revision to the physical-resource estimates is justified by this intermediate row calculation alone.

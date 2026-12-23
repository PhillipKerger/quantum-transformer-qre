# Phase 12A · Single-query softmax attention with bounded scores

## Model and result

There are N ≥ 1 positions, a public interval [L,U] of width R ≥ 0, scores zᵢ in that interval and vectors vᵢ of Euclidean norm at most one in fixed dimension. One classical lookup returns (zᵢ,vᵢ). One quantum lookup XORs the same finite encoding into a register, coherently in i. Inverses count equally. Arithmetic, comparisons and internal random bits are free. There is no free data-dependent advice. The task is to return a classical vector within Euclidean distance 1/8 of μ = Σᵢ exp(zᵢ)vᵢ / Σᵢ exp(zᵢ), with probability ≥ 2/3 on every input. We count worst-case queries including failed runs.

**Proposition.** Put M = min(N, exp R). The bounded-error randomized and quantum query complexities are Θ(M) and Θ(√M), respectively. Endpoints are representable. The asymptotic statement also holds when the encoded interval contains a representable subinterval of width R − O(1), with width floored at zero.

### Upper bounds with a fixed budget

Write Z = Σ exp(zᵢ). With a valid upper bound B, start uniformly and accept i with probability exp(zᵢ−B). The acceptance rate is a = Z/(N exp B). A success has distribution pᵢ = exp(zᵢ)/Z. For s = 1,024 independent successes, the mean squared vector error is (E‖v‖² − ‖μ‖²)/s ≤ 1/s. The chance of error above 1/16 is at most 1/4 by Markov's inequality. This leaves room for rounding.

Classical algorithm. When exp R ≤ N use B = U, so a ≥ 1/M. Stop after 32sM trials rounded up. The expected number for s successes is ≤ sM and the cap fails with probability ≤ 1/32. When exp R > N scan the full input once and evaluate the weighted sum directly.

Quantum algorithm. For exp R ≤ N use U. Otherwise use maximum finding [1] with failure ≤ 1/64 on the scores to obtain B. This costs O(√N) bounded queries at fixed confidence. Clip acceptance probabilities to one on all branches. Conditional on a correct maximum, a ≥ 1/N. In both cases a ≥ 1/M.

A prepares a uniform index, queries its record and rotates a success flag. The normalized good component has amplitudes √pᵢ with the associated records. An attempt flips a fair coin. One branch measures A directly. The other chooses j uniformly in {0,…,D−1} with D = ceil(2√M) and applies j amplitude-amplification iterations [2,3]. Each attempt uses ≤ 2D−1 queries, including inverses. If a ≥ 1/2 the direct branch alone contributes ≥ 1/4. Otherwise let sin² θ = a. Summing sin²((2j+1)θ) gives average success

    1/2 − sin(4Dθ)/(4D sin(2θ)) ≥ 1/2 − 1/(8√2),

since sin(2θ) ≥ √(2/M). Hence every attempt succeeds with probability ≥ 1/5. Amplification preserves the direction of the good component. Fresh attempts produce independent conditional samples. Cap at 160s attempts, with failure ≤ 1/32 by Markov. The ideal failure probability is ≤ 1/4 + 1/32 + 1/64 = 19/64. Total cost is O(√M).

Precision. The theorem targets the encoded inputs. Use exact comparisons for maximum finding and allow arbitrary data-independent unitaries in the query model. For a finite implementation approximate the entire ideal computation, including success flags, to output distribution TV ≤ 1/64. For H elementary approximation sites an operator-norm error ≤ 1/(64H) per site suffices by telescoping, using coherent randomness and deferred measurements. A lookup-controlled rotation can be synthesized on the finite register alphabet without further data queries. Round the reported mean to Euclidean error ≤ 1/16. Total failure ≤ 20/64 < 1/3. Gate costs need separate pricing. For real inputs with score error η and vector error ν, the induced change in the weighted mean is at most exp(2η)−1+ν by bounding probability ratios. Reserve part of the rounding margin when converting such inputs.

### Lower bounds for the decision problem

Set m = ceil(N exp(−R)). Compare the all-zero bit string with a uniformly random subset S of exactly m marked indices. Take zᵢ = L + Rxᵢ and vᵢ = xᵢe₁. The first coordinate is zero or m exp(R)/(N−m+m exp(R)) ≥ 1/2. Thresholding at 1/4 distinguishes the cases. This uses only score and value records at each index, including at R = 0.

For any randomized classical procedure, couple its random coins on both inputs. Until a marked index is queried it follows the zero-input transcript. The probability of touching S is at most Tm/N after T queries by a union bound on that transcript. The required difference in decision probabilities is ≥ 1/3, giving T ≥ N/(3m).

For a quantum procedure purify randomness and pad to T queries with inactive controls. Let wₜ(S) be the zero-input query probability on S immediately before query t. The two record oracles agree off S and differ by operator norm at most two on S. A telescoping hybrid bounds the final state vector distance by 2Σₜ√wₜ(S). Averaging over S and applying Jensen gives ≤ 2T√(m/N). A measurement probability gap of 1/3 requires vector distance ≥ 1/3 for every S. Therefore T ≥ √(N/m)/6. This argument handles the zero-versus-exactly-m promise directly. Since M/2 ≤ N/m ≤ M, both bounds match the upper bounds in order.

### Scope and counterexamples

A fixed query q = √d e₁ and keys kᵢ = zᵢe₁ realize these scores under standard scaling. Even a fixed linear projection can extract the score and value from different coordinates of an unconstrained hidden vector. A pretrained network may never produce those rows. A uniform bound ‖q‖‖kᵢ‖/√d ≤ C forces R ≤ 2C and excludes the growing-range family for constant C. For one sampled output bit, Bernoulli(μ₁) on the hard family preserves the decision gap after two independent exact samples. For TV error 1/16 per output the one-run probability gap is still ≥ 3/8. This special map gives no guarantee for an arbitrary vocabulary projection.

At fixed R both complexities are constant in N. For R ≥ ln N the ideal oracle allows a quadratic separation. A large range alone says little about one instance. One high score and N−1 low scores with R = ln N give Np_max ≈ N/2, while one low score and N−1 high scores give Np_max ≈ 1. With constant values both means are trivial. A summary that stores μ for a fixed query removes the online search entirely at the price of preprocessing.

## 12B · From calls to work

For either implementation j, average work is Bⱼ/T + Uⱼ + Qⱼcⱼ + Oⱼ for construction B, reuse T, update U, calls Q, per-call cost c and output O. For growing contexts sum actual per-step costs and all rebuilds. The precise break-even price is

    c_q* = (B_c/T + U_c + Q_c c_c + O_c − B_q/T − U_q − O_q)/Q_q.

A nonpositive numerator excludes strict savings for nonnegative prices. If coherent calls cost Ω(√M) classical calls, the quantum worst-case work is Ω(M) in the isolated access model. This statement does not order finite constants. A conservative finite sufficient threshold is c_q/c_c ≥ min(N,ceil(32sM)) / ceil(√(N/m)/6) for the worst case with zero extras. It follows from the proved lower bound and an executable classical cap. It can be extremely loose. The separate 11D fixed-schedule comparison has much sharper implementation-specific constants.

## 12C · Alternative paths

Guo et al. [4, Appendix C.7] discuss classical recovery from the single-layer state and tomography for intermediate rows. The 435 independent draws in 11D belong to a different estimator. A coherent downstream consumer could remove these draws. It must provide the next layer's accessible keys and values, nonlinear normalization, success amplification and final observable. No construction here proves that the single-row output supplies all those inputs. In particular, [4] explicitly describes reading out all intermediate rows and reloading them into qRAM between layers. A final token sample also differs from a greedy argmax, which is sensitive to small margins.

Song et al. [5] give a preprocessed row-query data structure with statistical dimension sλ. Suppressing logarithms, their preprocessing scales as √N(sλ³+sλ²d+d)/ε + sλd/ε² and subsequent row time as sλ²+sλd. Compare a block only after matching its error norm and charging preprocessing. No update bound is assumed for a newly appended key. The synthetic experiment here uses exactly repeated keys, an independently tractable special case. With r distinct known key classes, store counts and vector sums. Weight each sum by its class exponential and divide by the weighted counts. This is exact in real arithmetic. Construction reads N rows, appending to a known class updates one count and sum, and a query scores r classes. An unseen class increases r. Both classical and coherent procedures may exploit this structure. For one-hot classes with query equal to key and score gap ln N, the Gram matrix has rank r. For equal groups its nonzero eigenvalues are (N/r)(N−1+r) once and (N/r)(N−1) with multiplicity r−1. For the combined 2N by 2N kernel on Q and K in [5], each nonzero eigenvalue doubles. We report Σ 2λᵢ/(2λᵢ+λ) over the N by N spectrum. Choosing λ=1 is illustrative. Theorem 3.1 of [5] bounds a full-matrix Frobenius error involving the inverse normalizer, value norm, ε and an additive λ√N term, subject to conditioning and a full-column-rank assumption. We do not assume those hypotheses or the desired row tolerance follow from rank. We compute a deterministic Nyström approximation with one landmark per class and then drop the queried class. This tests the representation, independently of the randomized quantum construction. At fixed keys adding another row in an existing class updates the aggregated values. A new direction can require new landmarks and a new factorization.

## References and attribution

[1] Dürr and Høyer, A Quantum Algorithm for Finding the Minimum. https://arxiv.org/abs/quant-ph/9607014

[2] Boyer et al., Tight Bounds on Quantum Searching. https://arxiv.org/abs/quant-ph/9605034

[3] Brassard et al., Quantum Amplitude Amplification and Estimation. https://arxiv.org/abs/quant-ph/0005055

[4] Guo et al., Quantum Transformer, version 3. https://arxiv.org/html/2402.16714v3

[5] Song et al., Sublinear Time Quantum Algorithm for Attention Approximation, version 2. https://arxiv.org/abs/2602.00874v2

[6] Ozols et al., Quantum Rejection Sampling. https://arxiv.org/abs/1103.2774

The proposition is a project derivation from standard sampling and search methods. Priority and independent peer review remain open.

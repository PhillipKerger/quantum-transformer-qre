# When scaled attention admits a classical mean surrogate

Sane Wu — independent follow-up for Phillip Kerger and Zitian Ni

Status: analytic first pass with a reproducible synthetic pilot. No novelty claim has been checked against the wider literature. This is not a pretrained-LLM quality evaluation.

## Executive result

The attention contract in arXiv:2402.16714v3 admits a useful classical approximation, subject to explicit norm assumptions. With unit-norm input rows, global Frobenius input normalization, and valid common weight-encoding factors, every unmasked or causally masked attention row obeys

\[
\operatorname{TV}(p_j,u_{I_j})\le\tanh\!\frac{1}{2N},\qquad
\|p_j^T V_{I_j}-\overline V_{I_j}\|_2
\le 2\|W_v\|_2\tanh\!\frac{1}{2N}
\le\frac{\|W_v\|_2}{N}.
\]

The inverse-N order is attained by a balanced rank-one construction. It improves the existing norm-only inverse-square-root-N statement by using the actual factorization of the score matrix and the Frobenius loading choice.

**This does not imply unconditional closeness of the final normalized output state.** A legal single-block construction below has attention error tending to zero but final-state trace distance tending to one. Residual cancellation followed by idealized LayerNorm is the obstruction. Under explicit lower bounds on the two centered residual norms, we give a sufficient full-block approximation certificate.

The immediate publishable question is therefore conditional: which relevant models have enough normalization margin for the classical surrogate to preserve the output/task? We do not conclude that all quantum transformers can be efficiently simulated, that a quantum repair must cost exponentially much, or that a new classical architecture is competitive.

## 1. Provenance and scope

Primary source: Guo et al., *Quantum Transformer: Accelerating model inference via quantum linear algebra*, [arXiv:2402.16714v3](https://arxiv.org/html/2402.16714v3).

Only the following paper facts are used here: Appendix B, Problem 1 sets the attention denominator to alpha_0 = alpha_s^2 alpha_w^2 and permits a causal hard mask; Appendix A.3 describes the encodings; Appendix B, Problem 2 uses scalar gamma=1/sqrt(d), beta=0 for normalized LayerNorm output; Appendix A.2 and C.6 identify the residual/FFN block. Our proofs and counterexamples are independent derivations from that contract. Frobenius loading is an additional explicit choice, not a consequence of the general block-encoding definition.

Existing repository inspected read-only:

`/Users/sanewu/Desktop/Quantum Computing/quantum-transformer-qre`

Reference HEAD: `3f242993745c4d7f8be2bd4a5be0e0c76f58043b`.

The old IO contract and team brief supplied the existing uniformity proposition. We have not audited their physical estimates, precision conclusions, or exponential-cost claims. No file in that repository or Overleaf was edited in this follow-up. The Desktop destination rejected writes, so this standalone additive package is staged in the permitted QC workspace.

## 2. Fixed-input attention problem

Let S have N rows in R^d, Q=S W_q, K=S W_k, V=S W_v. For a query j and nonempty allowed support I_j of size m, define

\[
z_k=\frac{(s_j W_q)(s_k W_k)^T}{\alpha_0},\quad
p_k=\frac{e^{z_k}}{\sum_{i\in I_j}e^{z_i}},\quad
u_k=1/m,\quad
y_j=\sum_{k\in I_j}p_kv_k,\quad
\bar v_j=\frac1m\sum_{k\in I_j}v_k.
\]

For full attention I_j contains all tokens. For causal attention it contains the allowed prefix, including the current token. Restrict to the finite support before forming norms: an excluded negative-infinity mask entry is not part of z. Additional finite positional biases are not covered unless their contribution to the logit range is included.

The approximation replaces only the attention map on a fixed input S. In a network, downstream inputs also change; those perturbations need separate stability control. We distinguish raw attention vectors, normalized transformer output states, and task decisions throughout.

## 3. Distribution bounds

### Lemma 1: a norm-only bound

Let w=z-mean(z) 1 and r=||w||_2. Then

\[
\|p-u\|_2\le\frac{e^r-1}{m},\qquad
\operatorname{TV}(p,u)\le\frac{e^r-1}{2\sqrt m}.
\tag{1}
\]

The bounds may be capped by sqrt(1-1/m) and 1-1/m respectively. Both distances are zero for m=1.

**Proof.** Softmax is invariant to scalar shifts, so use w with sum w_k=0. By Jensen, Z=sum exp(w_k)>=m. Let P=I-11^T/m. Then p-u=P exp(w)/Z. Since P is an orthogonal projection,

\[
\|P\exp(w)\|_2=\|P(\exp(w)-1)\|_2
\le\|\exp(w)-1\|_2\le e^r-1.
\]

The last inequality follows from |w_k|<=r and |exp(t)-1|<=((exp(r)-1)/r)|t| on [-r,r], with the r=0 case treated by continuity. Finally ||p-u||_1<=sqrt(m)||p-u||_2. QED.

This removes the potentially problematic denominator in the earlier proposition and improves its constant. With only ||z||_2<=1, its TV order is O(m^-1/2). That order cannot be improved from the row-norm assumption alone: for even m, take half the logits +1/sqrt(m) and half -1/sqrt(m). Direct calculation gives TV=0.5 tanh(1/sqrt(m)).

### Lemma 2: a range bound

If R=max z_k-min z_k, then

\[
\operatorname{TV}(p,u)\le\tanh(R/4).
\tag{2}
\]

**Proof.** Write a=min exp(z_k), b=max exp(z_k), and mu=m^-1 sum exp(z_k). Total variation is E|W-mu|/(2mu), where W is uniform over the m exponentiated logits. The chord bound for the convex absolute-value function on [a,b] gives

\[
E|W-\mu|\le\frac{2(b-\mu)(\mu-a)}{b-a}.
\]

Maximizing (b-mu)(mu-a)/(mu(b-a)) over mu in [a,b] yields (sqrt(b)-sqrt(a))/(sqrt(b)+sqrt(a))=tanh(R/4). The a=b case is zero by continuity. QED.

This is sharp over endpoint mixtures and support sizes, though equality need not be attainable for every fixed m with uniform atom weights.

## 4. Stronger bound from the transformer factorization

By Cauchy-Schwarz,

\[
|z_k|\le\eta_j:=\frac{\|s_j\|_2\max_{i\in I_j}\|s_i\|_2\,
\|W_q\|_2\|W_k\|_2}{\alpha_0}.
\]

Thus R<=2 eta_j and

\[
\operatorname{TV}(p,u)\le\tanh(\eta_j/2).
\tag{3}
\]

Assume alpha_s=||S||_F and alpha_w bounds both ||W_q||_2 and ||W_k||_2. With alpha_0=alpha_s^2 alpha_w^2 and unit-norm rows of S, eta_j<=1/N. Hence

\[
\boxed{\operatorname{TV}(p,u)\le\tanh(1/(2N))=O(N^{-1}).}
\tag{4}
\]

The result holds for every causal prefix **with the same global alpha_0**. Rebuilding a prefix-specific encoding changes the denominator; with alpha_s^2=m the corresponding bound is O(1/m). In particular, a short prefix must not be assigned the global-N bound after silently changing its normalization.

Unit rows are not essential. If every row has norm at most B, then eta_j<=B^2/||S||_F^2. The effective condition is that no small set of tokens dominates the Frobenius mass. If an implementation uses substantially tighter spectral encodings instead of Frobenius loading, this inverse-N conclusion must be recalculated. The general norm-only lemma still applies where its premise holds.

### Tight-order example

Take N even, S consisting of balanced +e_1 and -e_1 rows, W_q=W_k=W_v=e_1 e_1^T, and query a +e_1 row. All input rows have unit norm and the weight factors may be one. The paper-scaled logits are +/-1/N, and

\[
\operatorname{TV}(p,u)=\frac12\tanh(1/N),\qquad
\bar v=0,\qquad y=\tanh(1/N)e_1.
\tag{5}
\]

Therefore O(1/N), not an arbitrarily faster rate, is the uniform order available under these assumptions.

## 5. Turning weight error into attention-output error

For any center c and radius R_V=max_k||v_k-c||_2,

\[
\|y-\bar v\|_2
=\Big\|\sum_k(p_k-u_k)(v_k-c)\Big\|_2
\le 2R_V\operatorname{TV}(p,u).
\tag{6}
\]

An alternative bound is D_V TV, where D_V is the diameter of the value vectors. To see this, split p-u into positive and negative parts, each of mass TV. Their normalized value-weighted sums lie in the convex hull of the values; the distance between them is at most D_V.

Let V_c be the matrix of centered value rows. A second, sometimes tighter, certificate is

\[
\|y-\bar v\|_2\le\|V_c\|_2\|p-u\|_2
\le\|V_c\|_2\frac{e^r-1}{m}.
\tag{7}
\]

For unit input rows, max||v_k||_2<=||W_v||_2. Equations (4) and (6) with c=0 give

\[
\boxed{\|y-\bar v\|_2\le2\|W_v\|_2\tanh(1/(2N))\le\|W_v\|_2/N.}
\tag{8}
\]

These are additive, unnormalized vector bounds. Relative error needs a nonzero reference norm, and final quantum-state error needs conditioning after normalization.

## 6. A sufficient full-block certificate

Write P_d=I-11^T/d and F(h)=P_d h/||P_d h||_2, the paper's scalar-normalized, idealized LayerNorm. If ||h-h_tilde||_2<=delta and gamma=||P_d h||_2>delta, then

\[
\|F(h)-F(\tilde h)\|_2\le2\delta/\gamma.
\tag{9}
\]

**Proof.** Projection cannot increase the perturbation norm. For nonzero a,b, add and subtract b/||a|| and use the reverse triangle inequality to get ||a/||a||-b/||b||||<=2||a-b||/||a||. The delta<gamma condition guarantees the surrogate's denominator is nonzero. QED.

For a post-LN block, h1=F(s_j+y), h2=F(h1+GELU(h1 M1)M2). Let gamma1 and gamma2 be the centered residual norms on the reference computation. Exact GELU has derivative Phi(x)+x phi(x); the conservative global bound

\[
L_{\rm GELU}\le1+1/\sqrt{2\pi e}
\]

follows from |Phi(x)|<=1 and |x phi(x)|<=1/sqrt(2pi e). Define K=1+||M1||_2 ||M2||_2 L_GELU. If delta<gamma1 and K(2delta/gamma1)<gamma2, replacing the attention output by a vector within delta gives

\[
\boxed{\|h2-\tilde h2\|_2\le
\min\{2,\;4K\delta/(\gamma1\gamma2)\}.}
\tag{10}
\]

This is a sufficient fixed-input certificate. It is not an optimal Lipschitz constant, a guarantee of task accuracy, or a multilayer theorem. A featurewise LayerNorm gain, output projection, different activation, or finite epsilon changes the constants. To obtain an L-layer bound, control both input perturbations and each layer's normalization margins; multiplying L by one attention error is unjustified. If valid per-block K_l and replacement errors b_l are established on the relevant domain, the usual recurrence E_(l+1)<=K_l E_l+b_l yields a product-weighted sum of b_l.

## 7. Counterexample: tiny attention error, almost orthogonal output states

This construction satisfies unit row norms and valid Frobenius encoding bounds. It intentionally allows small normalization margins, showing why they are necessary.

Take d=3, N even, t=1/4, a=sqrt(1-t^2), b=N^-3 and c=1/2. Let v0=(1,1,1)/sqrt(3), v1=(1,-1,0)/sqrt(2), v2=(1,1,-2)/sqrt(6). Use balanced rows

\[
s_k=a v0+\sigma_k t v1,\qquad \sigma_k\in\{-1,+1\}.
\]

Set W_q=W_k=v1 v1^T and

\[
W_v=v0(-t v1/a+b v2/a)^T+c v1v1^T.
\]

The query is a positive row, alpha_s^2=N, alpha_w=1, and alpha_0=N. The Frobenius norms of W_q,W_k are one; that of W_v is sqrt(t^2/a^2+b^2/a^2+c^2)<1. Put both FFN matrices equal to zero.

The logit values are +/-t^2/N, giving TV=0.5 tanh(t^2/N). The mean value output is -t v1+b v2. Exact attention adds q_N v1, where

\[
q_N=c t\tanh(t^2/N)=\Theta(1/N).
\]

After adding the query residual, the centered vectors are b v2 and q_N v1+b v2. Thus the final block states are

\[
\tilde\psi=v2,\qquad
\psi=\frac{q_N v1+b v2}{\sqrt{q_N^2+b^2}}.
\]

The second LayerNorm leaves these centered unit states unchanged because FFN=0. Their pure-state trace distance is

\[
D(\psi,\tilde\psi)=\frac{q_N}{\sqrt{q_N^2+b^2}}\longrightarrow1,
\]

while their raw attention difference q_N tends to zero. At N=256 the pilot gives attention TV about 1.22e-4, attention-output error about 3.05e-5, and final-state trace distance about 0.999998.

This is a mathematical counterexample, not evidence that trained LLMs exhibit this pathology. It excludes an unconditional inference from near-uniform attention to small final-state error. It does not refute an explicitly well-conditioned regime or a model with a fixed LayerNorm epsilon whose effect has been accounted for.

## 8. Classical algorithm and fair complexity comparison

The mean surrogate can be computed in embedding space:

\[
\bar v_j=\Big(\frac1m\sum_{k\in I_j}s_k\Big)W_v.
\]

There is no need to construct Q, K, all value projections, or the score matrix.

| Task, ordinary dense arithmetic | Mean surrogate cost | Qualification |
|---|---|---|
| One query, one head | O(md+d*d_v) | Includes reading the allowed input rows |
| Single full transformer row | O(md+d^2+d*d_ff) | Includes residual/LN and the two FFN maps |
| Every causal prefix, all rows | O(Nd+N*d*d_v+N*d*d_ff) | Prefix sums cost O(Nd); remaining work is per-token dense projections and FFN |
| Online causal mean update | O(d) to update the sum; O(d*d_v+d*d_ff) for the row | Keeps a classical d-dimensional sum; input normalization may depend on context |

An efficiently reassociated **exact** single-query attention already costs O(md+d^2) for one head. Therefore the deterministic mean substitution alone does not prove a better single-query asymptotic order than that correct baseline. Its benefit is removing query-key dependence and quadratic attention work when producing all rows, plus smaller constants and a simple online state. Dense FFN work may dominate.

For multiple heads using a common averaging support, the same mean embedding can feed every value projection. Each head's output and subsequent projection need their own norm/error factors. We do not assume all heads or practical masks are interchangeable.

If uniform random access to input rows is permitted, sample M rows with replacement and use their sample mean. With ||s_k||<=B,

\[
\mathbb E\|\hat v-\bar v\|_2^2\le B^2\|W_v\|_2^2/M.
\]

Markov gives failure probability at most B^2||W_v||_2^2/(M epsilon^2). This is a simple independent classical sampling estimate, not implemented in the pilot. It requires classical random-access assumptions to be stated alongside quantum oracle assumptions. Tight task precision can erase a dimension/sequence-length advantage. Matching a classical output vector and preparing a quantum output state are also different output contracts; generic amplitude state preparation must be charged if that state is the target.

## 9. Temperature repair: a precise statement we can make now

Multiply the paper logits by beta>=0. Under the unit-row/Frobenius assumptions,

\[
\operatorname{TV}(\operatorname{softmax}(\beta z),u)
\le\tanh(\beta/(2N)).
\tag{11}
\]

Consequently, achieving TV at least a fixed tau>0 requires beta>=2N artanh(tau), or a change to the norm/encoding premises. This is a **necessary logit-scaling condition**, not a lower bound on quantum gates or amplification rounds. For the balanced example, TV=0.5 tanh(beta/N), so a linear beta indeed permits a constant nonuniformity.

In particular, a coefficient norm obtained by approximating exp(beta x/2) on the whole interval [-1,1] need not be the cost of every possible implementation on actual entries confined to [-1/N,1/N]. A small effective entry range does not automatically supply an efficient rescaled block encoding either. Both directions require an explicit construction. The previous repository's exponential repair estimate should remain labeled as a cost of its chosen LCU construction, pending a dedicated audit of the approximation interval, success normalization, and alternative primitives. This follow-up establishes no universal exponential obstruction.

## 10. Numerical pilot and evidence boundaries

Run `python -m unittest discover -s src -p 'test_*.py' -v`, then `python src/run_experiments.py` from this package. Dependencies: Python, NumPy, Matplotlib. Tests use the standard-library unittest runner. Seed: 20261219.

Experiments:

1. Dense random unit-row S, Frobenius-normalized random weights, d=32, N=16,64,256,1024,2048; twelve repeats; full and causal supports; first, quarter, and final queries. Total: 360 attention rows.
2. Balanced rank-one construction to check the inverse-N rate and contrast it with conventional d=2 scaling.
3. Forty-eight conditioned synthetic post-LN blocks, exact GELU, no biases, d=16, N=16,64,256,1024; compare complete final vectors and their analytic certificates.
4. The four explicit cancellation constructions above.
5. A beta sweep at N=256. This measures classical distributions only and estimates no quantum cost.

Generated numbers are in `results/pilot_tables.md`, per-case CSVs, and `results/summary.json`. The three-panel figure is `results/mean_pooling_pilot.png` (and vector PDF). Floating-point checks support implementations and expose counterexamples; they do not prove the theorems, whose proofs are above.

No checkpoint was downloaded and no task labels were evaluated. There is no pretrained-model perplexity, accuracy, real GPU timing, hardware extrapolation, or claim of competitive architecture performance in these experiments.

## 11. Suggested next discussion with Phillip and Zitian

1. Agree whether the intended regime uses global Frobenius loading and balanced token norms, or a tighter encoding. The stronger bound depends on that choice.
2. Present both the conditional classical surrogate and the normalization counterexample. Decide which conditioning assumptions are scientifically relevant and measurable.
3. On a specified small real checkpoint and fixed input corpus, measure headwise TV, raw attention error, the two centered residual norms, final-vector error, and task output. Compare standard attention, paper-scaled attention, and prefix mean with all other architecture details held fixed.
4. Audit temperature repair as a separate algorithm-design question. Do not infer optimal quantum cost from a Taylor/LCU coefficient bound.
5. If a compatible trained architecture preserves task quality, investigate whether retraining with the simple mean surrogate is competitive against existing classical pooling architectures. That is a separate empirical project.

## References

- Guo et al., arXiv:2402.16714v3, Appendix A.2/A.3, B, C.6 and C.7. https://arxiv.org/html/2402.16714v3
- Existing independent QRE: `docs/01_io_contract.md` section 1.3 and `docs/04_team_sync_brief.md`, reference HEAD above. These are project materials, not independent verification of all earlier claims.

All lemmas, the stronger factorization specialization, certificates, and counterexamples in this note are presented with proofs for internal review. A literature search for prior art and a second human mathematical review are required before describing them as novel.

# Phase 7B: A bounded-logit rejection sampler for the paper's attention distribution

2026-12-19 — independent derivation for review; novelty not established.

## Motivation

Guo et al. v3, Appendix D.2 (PDF p.37), discusses the partition function as a potential obstacle to randomized classical emulation. Appendix B Problem 1 and Theorem S9, however, use the specific normalization alpha0=alpha_s^2 alpha_w^2, where alpha_s and alpha_w are valid block-encoding scales. The following standard rejection-sampling construction specializes to that regime. It is strictly about the classical attention distribution and its value average, not an oracle-free proof about arbitrary quantum output-state preparation. Source: https://arxiv.org/pdf/2402.16714v3 (Appendix B, C.3, D.2).

## Proposition: known bounded logits suffice

Let the allowed support I have m elements; assume access to a uniformly random index in I (a causal prefix permits this immediately). Let z_i be the logit, with a certified bound |z_i| <= b for each allowed index. Access to z_i should be possible without evaluating the full row. The target p_i=exp(z_i)/Z where Z=sum exp(z_i). Repeat:

1. Draw I~Uniform(allowed support).
2. Evaluate only z_I. Draw U~Uniform[0,1]. Accept I if U <= exp(z_I-b); otherwise retry.

Since P(I=i,accept)=exp(z_i-b)/m and P(accept)=Z/(m exp(b)), conditioning on acceptance yields exactly p_i. No Z is needed. In ideal real arithmetic each accepted index is an IID softmax draw. The number of proposals is geometric with mean

    E[K] = m exp(b)/Z <= exp(2b).

This uses Z >= m exp(-b). It also follows by Jensen that E[K] <= exp(b-mean(z)); e.g. if the restricted logit row norm <=1 and b=1, then E[K] <= exp(1+1/sqrt(m)). These are upper bounds, not optimality claims.

For Guo's scale, submultiplicativity gives ||QK^T/alpha0||_2 <=1, hence |z_i| <=1 and E[K] <=e^2 uniformly in sequence length, even without Frobenius loading or unit rows. Under alpha_s=||S||_F, unit rows, and valid common alpha_w, the entrywise bound improves to b=1/N (the earlier report's factorization theorem), so E[K] <= exp(2/N). Causal masking restricts support; the bound is unchanged if the same global normalization is used. The sampler requires known valid b: using the general b=1 does not depend on finding the row maximum or scanning the row. An arbitrary hard mask needs an efficient way to sample an allowed index; an arbitrary finite bias may invalidate the bound. Floating-point/finite-precision sampling is an approximation to the real-arithmetic argument.

## Unbiased attention estimation and access complexity

If v_i=s_i Wv with max_i ||v_i|| <= B_v, use M independent accepted indices and estimate y_hat=(sum v_I)/M. Then E[y_hat]=y=sum p_i v_i and

    E ||y_hat-y||_2^2 = (E_p ||v_I||_2^2 - ||y||_2^2)/M <= B_v^2/M.

Thus M >= B_v^2/(delta epsilon^2) suffices for P(||y_hat-y||_2 > epsilon) <= delta by Markov. This is a conservative bound; confidence amplification and variance reduction may improve constants. With unit input rows one may take B_v=||Wv||_2<=alpha_w. Alternatively, even without bounded individual rows, p_i<=e^(2b)/m yields E_p||v_I||^2 <= e^(2b)||V_I||_F^2/m: a second-moment condition can replace a uniform row cap. For causal prefixes, global Frobenius bounds alone may be loose for short prefixes.

Precompute q_j=s_j Wq and t=Wk q_j^T/alpha0 once. Each proposal uses the scalar z_i=s_i t in O(d) arithmetic and only one random row read. Average the accepted embeddings and multiply by Wv once, exploiting associativity. For square dense d-dimensional weights, assuming weights, input random access, alpha0 and the uniform support sampler are available, expected cost is

    O(d^2 + M e^(2b) d), plus O(d) working state with streaming accepted embeddings.

The reference implementation retains accepted indices (O(M) memory) and explicitly rereads them; the streaming version can accumulate immediately. The sample count can be independent of N for fixed d, B_v, epsilon, delta, and bounded b. Producing every row still costs at least the output size; computing norm data or building the initial data structure can cost O(Nd) if not already available. If alpha0 requires a new context scan or the input is provided only through a quantum oracle, do not claim this cost or access parity. Relative error, precision scaling with N/d, normalization margins and model/weight norms may substantially increase M. E.g. for B_v=1 and absolute RMS tolerance 0.01, 10,000 samples are sufficient, which can exceed the number of tokens in practical contexts; there is no automatic practical speedup. A deterministic exact reassociated row remains a necessary baseline. An exact classical *sample from attention* is not the same as an exact vector or a coherent state.

For a subsequent well-conditioned post-LN and FFN block, combine the attention MSE/high-probability bound with the sufficient fixed-input stability certificate in the imported report. If gamma1 or gamma2 approaches zero, the required attention error may vanish with N and the sample complexity may grow; one must not infer unconditional full-transformer emulation. If the target is a prepared quantum amplitude state, add state preparation and compare matched output contracts (a classical vector or downstream token distribution versus quantum state). No general lower bound or dequantization theorem for arbitrary multilayer quantum transformer follows.

## Temperature repair implication (conditional)

Changing z_i to beta*z_i changes the known entry envelope to beta*b. Under the explicit unit-row/Frobenius model b=1/N, beta=Theta(N) can produce non-vanishing attention variation with beta*b=O(1), so the classical sampler can still have bounded expected proposals, even if uniform averaging is no longer accurate. This is an observation about the classical sampled-attention task, not the complexity of implementing a quantum block encoding at that temperature and not a proof of equivalence of task accuracy. Any claim that the repair escapes classical sampling should identify which norm, access or precision assumption changes. For conventional temperature beta=alpha0/sqrt(d_k), b may be large; the rejection bound can be very poor and depends on Q/K magnitudes. The paper's unrestricted partition-function hardness discussion does not, by itself, exclude this bounded-logit method.

## Numerical check

`src/rejection_sampling.py` uses lazy row access and a supplied envelope; no pass over the full sequence. Six dedicated tests cover the distribution, geometric proposal prediction, zero-logit case, bound violations, masked access, sample size and singleton support. `src/run_sampling.py` uses 640 independent runs of a balanced rank-one unit-row example, at N=16,64,256,1024,2048 and draws=128,512; results are in `results/sampling.csv`. For N=1024, draws=512, observed proposals/accepted=1.001068 vs predicted 1.000977; empirical mean squared error=0.00173128 vs analytic 0.00195312. Empirical MSE fluctuates with only 64 replicates per configuration. This verifies the implementation and illustrates the formula, not an empirical claim about real LLMs.

## Questions for review

- Is the relevant classical comparator granted Q(RAM)-analogous random row access, with alpha0 available from the loading structure? Match the original paper's input model and account for the cost of building/maintaining it.
- Can the sampled estimator's error be propagated in the targeted regime with explicit normalization margins and downstream distribution tolerance? Quantify dependence on d, N, head count and precision, rather than treating them as constants without justification.
- Compare with existing randomized/linear-attention literature, especially bounded-logit and Monte Carlo attention. The rejection sampling identity is standard; the research contribution, if any, is application to the exact Guo contract and matching resource/accuracy comparison. Do not claim novelty before a literature and human review.

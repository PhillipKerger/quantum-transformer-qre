# Phase 5: Team sync brief (Sane → Phillip, Zitian)

**One-line result.** I took the paper's single-layer, single-token construction (arXiv:2402.16714v3, Thm S12) at face value and made every constant explicit:
- Even with **free QRAM** (Track A0) and **optimistic constants**, one output state for GPT-2-small dimensions ($N=2048$, $d=768$) costs about **$6\times10^{11}$ oracle calls** and **$5\times10^{14}$ T gates** on about **$10^5$ logical qubits**.
- Reading the vector out classically multiplies this by about **$2\times10^7$**.
- The classical computation it replaces is about **$9\times10^7$ FLOPs**.
- Under a 1e6 T/s versus 1e14 FLOP/s speed model, the wall-clock crossover is at **$N^*\approx2^{172}$** with readout and **$2^{122}$** for the state alone.
- With explicit data loading (Track B) **there is no crossover at any $N\le2^{400}$**.

See `results/benchmark_tables.md`.

---

## 1. Top 5 hidden bottlenecks ("gotchas")

### G1. The quantum attention is (almost) uniform averaging (Prop. 1, new)
- The paper silently changes the softmax temperature from $\sqrt d$ to $\alpha_0=\alpha_s^2\alpha_w^2$ (Problem 1, p.18).
- Since $\|QK^\top\|\le\alpha_0$, every logit row $x$ has $\|x\|_2\le1$. Therefore $\mathrm{TV}(\mathrm{softmax}(x),\mathrm{Unif})\le(e-1)/(\sqrt N-(e-1))$: 0.040 at $N=2048$.
- The assumption "$Z_j=\Omega(N)$" in Table S3 is a *consequence* of this flattening, not an empirical observation.
- Reproducing a pretrained model's attention needs $e^{\beta x/2}$ with $\beta=\alpha_0/\sqrt{d_h}$. The paper's LCU method then has $C_f\approx e^{\beta/2}$, so AA costs **$e^{\beta/2}/\sqrt N$**: $\sim10^{53}$ rounds in Scenario 2.
- *Ask Zitian:* did you model the paper's temperature or the true one?

### G2. The quoted classical baseline is the wrong one
- §II.D (p.6) compares against $O(Nd^2)$ ("$V=SW_v$").
- For one token, reassociating the products gives $O(HNd+d^2)$. **App. D.1 (p.34) itself says the classical cost is $O(Nd+d^2)$.**
- For GPT-2 scale that is $9.0\times10^7$ versus $7.3\times10^9$ FLOPs. The "near-quadratic speedup" shrinks to at most $\tilde O(H\sqrt N)$, *before* constants.

### G3. Readout: a constant $\ell_\infty$ precision means nothing for a unit vector in $\mathbb R^d$
- Thm S14 tomography uses $36\ln d/\delta^2$ runs.
- Output entries are $\sim1/\sqrt d$, so the paper's constant $\delta$ (its "int8" analogy) is satisfied by the zero vector.
- Relative precision $r$ needs $\delta=r/\sqrt d$, so $N_{tomo}=36d\ln d/r^2$, which is **1.8e7** at $r=0.1$.
- Multilayer measure-and-reload adds $\times N$ per non-final layer: $\tilde O(LN^{3/2}d^2/r^2)$, not $\tilde O(LN^{3/2}d)$.
- Sampling the next token straight from a quantum softmax over the vocabulary avoids tomography, but inherits G1.

### G4. The $\epsilon^8$ error law
- Thm S12 requires $\epsilon_{s,w,m}=O(\epsilon^8d^{-4}\alpha_s^{-6}\cdots)$ (Eq. C.33), so every oracle needs **$\epsilon_{block}\approx10^{-37}$ to $10^{-46}$**, i.e. **125–152-bit** words and rotations.
- This pushes up the polynomial degrees ($\ell_{exp}=29$–34, $\ell_{erf}=247$–299), the AA failure budgets, and $T_{rot}\approx500$ T per rotation.
- In coherent $L$-layer stacking it nests: $\log(1/\epsilon^{(1)}_{block})\sim8^L\log(1/\epsilon)$, which is ~$10^{12}$ bits for $L=12$. Together with the $Q^L$ query blow-up ($10^{141}$ calls), coherent stacking is ruled out.

### G5. Big-O hides factors of $10^3$ to $10^7$, and the composition schedule is unspecified
- Explicit constants in the circuit tree: ×4 ($QK^\top$ copies), ×3 (LN1), ×6 (LN2 + the cU/cU† pair), Taylor-to-$K$ rounding, and $\pi/4$ per AA. Ledger / Thm-S12-expression = **330 (optimistic)**, 4.8e6 (fixed-point AA), 1.7e7 (literal Thm S11) at $\epsilon=10^{-3}$.
- The paper's final count only follows if the LN1 state is amplified *before* the FFN (our schedule A). Applying Thm S11 literally to the un-amplified state (schedule B) pays $\alpha_{LN1}$ twice and needs a GELU polynomial of degree **50,745**.
- Ancilla doubling at each Thm S7/S10/S11 composition gives **~1e5 logical qubits**. That is "logarithmic in $N$", but with a prefactor of $\sim48\,\ell\,a_0$.

**Also flag:**
- (G6) Real LLM weights have $\|W\|_F\approx108$ (GPT-2, Table S2), not $O(1)$. $\alpha_w=O(1)$ requires retraining, which costs 1.4 pp on genomics and is unknown for language.
- (G7) Track B: one data-structure block encoding of $S$ costs about $1.9\times10^5$ Toffoli (select-swap, $b=125$–152), more than the entire classical single-token computation for these sizes.

## 2. Discrepancy checklist for Zitian (compare side by side)

| # | Modeling choice | Sane's choice | Sane's value (Scen. 2, ε=1e-2) | Zitian |
|---|---|---|---|---|
| 1 | Paper version / numbering | v3, PDF SHA-256 `090c4d15…`, II.B = "II.2", II.D = "II.4" | – | |
| 2 | Attention temperature | paper $\alpha_0=\alpha_s^2\alpha_w^2$ (default) + faithful variant | TV ≤ 0.040; faithful $R_{att}\sim10^{53}$ | |
| 3 | $\alpha_s$ | $\|S\|_F=\sqrt N$ (unit tokens) | 45.3 | |
| 4 | $\alpha_w,\alpha_m$ | 1 (normalized), sweep 1…$\sqrt d$; raw GPT-2 ≈ 108 | 1 | |
| 5 | $\alpha_g$ | $\alpha_s\alpha_w$ (Thm S9), **not** $\alpha_s\alpha_w\sqrt N$ (p.25 text) | 45.3 | |
| 6 | $\alpha_{LN}$ exact form | $(\sqrt d+1)(\alpha_g+\alpha_s)/\varsigma$ | 2,599 | |
| 7 | $\varsigma,\varsigma'$, $Z_j/N$ | 1, 1, 1 | – | |
| 8 | $\epsilon_{block}$ constant $c$ | 1 | $10^{-37.5}$ | |
| 9 | Meaning of $\epsilon$ | absolute $\ell_\infty$ on the output state | 1e-2 | |
| 10 | Exponential degree rule | minimal Taylor degree, tail ≤ $\epsilon_{block}/N$ | 29 | |
| 11 | $C_f$ | $\sqrt N+e^{1/2}-1$ (paper typo $\sum1/j!$) | 45.9 | |
| 12 | Hadamard-power implementation | binary powers, $K=2^{\lfloor\log\ell\rfloor+1}-1$ copies, parallel | 31 | |
| 13 | GELU / erf degree | Sachdeva–Vishnoi constructive vs Lemma S5 $c\,k\log(1/\epsilon)$ | 247 vs 62 ($c=1$) | |
| 14 | AA model | exact (opt.) vs fixed-point (cons.) | $R_{LN1}$ 2,041 vs 56,963 | |
| 15 | Schedule (amplify LN1 before FFN?) | A (amplify) default; B reported | – | |
| 16 | Calls of $U_{res}$ per LN | 3 (diag cU + cU† + mean) | – | |
| 17 | Thm S7 "O(1)" | 1 cU + 1 cU† | – | |
| 18 | Ancilla accounting | paper-literal, no reuse | 95,479 peak | |
| 19 | QRAM / oracle cost (A0/A1/B) | KP data structure; select-swap QROM, $b=\lceil\log_2 1/\epsilon_{block}\rceil$ | $U_S$: 6.4e3 / 1.9e5 Toffoli per call | |
| 20 | Controlled oracles | all oracle calls end up controlled | 100% cU/cU† | |
| 21 | Rotation synthesis | $3\log_2(1/\epsilon_{rot})+10$, budget $\epsilon_{block}$ | 501 T | |
| 22 | Toffoli → T | 4 (temporary AND) | – | |
| 23 | Tomography | KLP $36\ln d/\delta^2$, $\delta=r/\sqrt d$, $r=0.1$ | 1.84e7 | |
| 24 | Classical baseline | reassociated $O(HNd+d^2)$; naive $O(Nd^2)$ also shown | 9.0e7 / 7.3e9 FLOPs | |
| 25 | LayerNorm form | post-LN, scalar $\gamma=1/\sqrt d$, $\beta=0$ (paper) | – | |
| 26 | Multi-head, $W^O$, biases | dropped (paper); LCU option available | – | |
| 27 | Multilayer | measure-and-reload; masked + classical row cache for decoding; coherent as an upper bound | prefill 2.0e26 T = 2.0e20 s (L=12) | |
| 28 | Speed model | 1e6 logical T/s vs 1e14 FLOP/s | $N^*=2^{172}$ (readout), $2^{122}$ (state) | |

## 3. Bridge to physical qubits (exported logical metrics)

Machine-readable exports: `results/logical_exports.json`. Selected rows (Track A0 / B, one output state):

| Scen. | ε | constants | track | peak logical qubits | T-count | T-depth (upper bound) | rotations | T/rotation | ×n_tomo for readout |
|---|---|---|---|---|---|---|---|---|---|
| S1 | 1e-2 | optimistic | A0 | 70,383 | 3.0e13 | 2.1e13 | 4.7e10 | 435 | ×5.1e6 |
| S2 | 1e-2 | optimistic | A0 | 95,479 | 4.9e14 | 3.1e14 | 6.2e11 | 501 | ×1.8e7 |
| S2 | 1e-2 | optimistic | B | 111,625 | 3.5e17 | 1.7e16 | 6.2e11 | 501 | ×1.8e7 |
| S2 | 1e-3 | conservative | A0 | 111,900 | 1.6e19 | 1.4e19 | 2.2e16 | 626 | ×1.8e7 |

Suggested next step (*illustrative*, not part of the ledger). Use the standard surface-code heuristic $p_L\approx0.1(p/p_{th})^{(d_c+1)/2}$ with $p=10^{-3}$ and $p_{th}=10^{-2}$:
- A budget of $p_L\lesssim1/(Q\cdot D)\approx10^{-20}$, with $Q\approx10^5$ logical qubits and $D\approx10^{14}$ logical time steps, needs code distance $d_c\approx37$.
- That is about $2d_c^2\approx2.7\times10^3$ physical qubits per logical qubit, so **≈2.6×10⁸ physical qubits** before magic-state factories.
- At ~1 µs per code cycle × $d_c$, the $3\times10^{14}$ T-depth takes **~$10^{10}$ s (~350 years)** for one output state.

Zitian and I should agree on $p$, the cycle time, the factory model (e.g. Litinski 2019) and the routing overhead before running this properly.

**Done since:** a first-pass model is now implemented in `docs/05_physical_estimate.md` (`src/physical.py`). For S2 at ε=1e-2 under A0 and p=1e-3 it gives d=43, 7.1×10⁸ physical qubits and ~430 years per state. That refines the illustrative 2.6×10⁸ qubits and ~370 years above by adding routing tiles and factories.

## 4. Proposed agenda for the sync (30 min)
1. (5 min) Agree on the version and numbering pin; walk the discrepancy table rows 2, 5, 13–15, 23, 24.
2. (10 min) G1 and G2. Do we report against the paper's temperature, the faithful one, or both? Which classical baseline?
3. (10 min) Merge ledgers: diff our closed forms for $\#U_S$; reconcile the ancilla counts.
4. (5 min) Physical-layer plan: assumptions, owners, and whether to include the Track B / QRAM error model.

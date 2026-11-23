# Phase 3: Parameterized logical resource ledger

Pinned to arXiv:2402.16714v3. Every formula below is implemented in `src/estimator.py`. Its closed forms are checked against the circuit tree by `test_closed_form_oracle_counts_match_tree`.

The method follows Grassl–Langenberg–Roetteler–Steinwandt, *Applying Grover's algorithm to AES*:
- Count logical qubits, T / Toffoli / Clifford gates and depth for every subroutine.
- Make uncomputation explicit.
- Never let an oracle masquerade as a gate.

The difference from AES is that here most of the cost sits *inside* oracles that the paper never opens up. We therefore keep two separate ledgers:
1. **Oracle calls**, split into $U$, $U^\dagger$, controlled-$U$ (cU) and controlled-$U^\dagger$ (cU†).
2. **Glue gates**: Clifford+T outside the oracles.

On top of these we apply three **data-access tracks**:

| Track | Oracle cost | Meaning |
|---|---|---|
| **A0** | 0 | QRAM and data-structure block encodings are free. This is the paper's working assumption: "polylog" (§II.D p.6). |
| **A1** | $2(\log r+\log c)\,b$ Toffoli per call | QRAM lookups are free, but the Kerenidis–Prakash rotation arithmetic is charged. |
| **B** | A1 cost plus select-swap QROM lookup and unlookup per tree level | Explicit data loading, charged in full. |

## 0. Symbols

| Symbol | Meaning | Scenario 2 value ($N{=}2048$, $d{=}768$, $\epsilon{=}10^{-2}$, optimistic) |
|---|---|---|
| $n$ | $\lceil\log_2\max(N,d,d_{ff})\rceil$ | 12 |
| $\epsilon_{block}$ | $c\,\epsilon^8d^{-4}\alpha_m^{-14}\alpha_s^{-6}\alpha_w^{-6}\varsigma^2\varsigma'^8\sqrt{Z_j/N}$ (Thm S12, Eq. C.33) | $10^{-37.5}$ |
| $b$ | $\lceil\log_2 1/\epsilon_{block}\rceil$ data / rotation bits **[DERIVED]** | 125 |
| $\ell\equiv\ell_{exp}$ | minimal Taylor degree with $\sum_{j>\ell}(1/2)^j/j!\le\epsilon_{block}/N$ (Lemma S17; Frobenius step p.24) | 29 |
| $K$ | $2^{\lfloor\log_2\ell\rfloor+1}-1$: copies of $U_{QK^\top}$ per SELECT **[DERIVED from Thm S6 proof]** | 31 |
| $C_f$ | $\sqrt N+e^{1/2}-1$ | 45.9 |
| $R_{att}$ | AA rounds for $a=\sqrt{Z_j}/C_f$ | 0 (exact), 37 (fixed-point) |
| $\alpha_{LN1}$ | $(\sqrt d+1)(\alpha_s\alpha_w+\alpha_s)/\varsigma$ | 2,599 |
| $R_{LN1}$ | AA rounds for $1/\alpha_{LN1}$ (schedule A) | 2,041 / 56,963 |
| $k_{erf}$ | $\alpha_{in}\alpha_m/\sqrt2$ ($\alpha_{in}=1$ in schedule A, $\alpha_{LN1}$ in B) | 0.707 |
| $\ell_{erf}$ | degree of $\mathrm{erf}(k_{erf}x)$ to $\epsilon_{block}$: Sachdeva–Vishnoi constructive bound (Lemma S5 gives $O(k\log1/\epsilon)$) | 247 |
| $\alpha_{out}$ | $(\sqrt d+1)(2\alpha_{in}\alpha_m^2+\alpha_{in})/\varsigma'$ | 86.1 |
| $R_{out}$ | AA rounds for $1/\alpha_{out}$ | 67 / 228 |
| $T_{rot}$ | $3\log_2(1/\epsilon_{rot})+10$ with $\epsilon_{rot}=\epsilon_{block}/\#\mathrm{rot}$ **[EXTERNAL Ross–Selinger]** | 501 |

**Global closed forms** (every oracle call ends up controlled):

$$N_\psi=6(2R_{out}+1)(\ell_{erf}+1),\qquad N_G=3(2R_{LN1}+1)\,N_\psi\quad(R_{LN1}=0\text{ in schedule B})$$
$$\#U_S=N_G\,[4K(2R_{att}+1)+2],\quad \#U_{W_q}=\#U_{W_k}=2K(2R_{att}+1)N_G,\quad \#U_{W_v}=N_G$$
$$\#U_{M_1}=3(2R_{out}+1)(2\ell_{erf}+1),\qquad \#U_{M_2}=3(2R_{out}+1)$$

Each count is split evenly between cU and cU†.

Compare the paper's Thm S12 count, $d\alpha_s\alpha_w\alpha_m^3\ell\sqrt{N/Z_j}\log(1/\epsilon_m)/(\varsigma\varsigma')$. The factors map term by term:

| Paper factor | Our factor | Explicit constant |
|---|---|---|
| $\sqrt{N/Z_j}$ | $2R_{att}+1$ | – |
| $\ell$ | $K$ | 4 (two Hadamard copies × $U_S,U_S^\dagger$ per $QK^\top$) |
| $\sqrt d\alpha_s\alpha_w/\varsigma$ | $2R_{LN1}+1$ | 3 (three uses of $U_{res}$ in LN) |
| $\alpha_m\log(1/\epsilon_m)$ | $2(\ell_{erf}+1)$ | – |
| $\sqrt d\alpha_m^2/\varsigma'$ | $2R_{out}+1$ | 3 (LN2) |

Scenario 2, $\epsilon=10^{-3}$: ledger / Thm-S12 expression = $330$ (optimistic), $4.8\times10^{6}$ (conservative), $1.7\times10^{7}$ (literal S11).

---

## Row 1: Input and weight access (S0)

| Item | Entry |
|---|---|
| Source | Def. 4 p.18. QRAM + data structure: App. A.3 p.17, Lemma S11 p.38 ($\alpha=\|A\|_F$, $a=n+2$). No-QRAM alternatives: Lemmas S8–S10, App. D.3 pp.35–36. |
| Status | **[ASSUMED ORACLE / UNRESOLVED COST]** The paper states only "$O(\mathrm{polylog}N)$ time" (p.6). |
| Calls per use | 1 (the caller decides whether it is U, U†, cU or cU†) |
| Total calls (Scen. 2, opt.) | $U_S$: $3.10\times10^{11}$, split cU 1.55e11 + cU† 1.55e11. $U_{W_q}=U_{W_k}=1.53\times10^{11}$; $U_{W_v}=2.46\times10^9$; $U_{M_1}=2.0\times10^5$; $U_{M_2}=405$. |
| Qubits | $a=n+2=14$ per oracle. A1/B: plus a $b$-qubit phase-gradient register (catalytic). B: plus $\lambda b+\log L$ select-swap workspace, ≤ 19.6k. |
| Gates per call **[DERIVED]** | KP block encoding $U=U_L^\dagger U_R$. $U_R$ walks the row tree ($\log c$ levels) and $U_L$ the norm tree ($\log r$ levels). Each level does a lookup, a controlled $R_y$ by phase-gradient addition ($b$ Toffoli), and an unlookup. **A1**: $2(\log r+\log c)\,b$ Toffoli plus $4(\log r+\log c)$ free QRAM queries; for $U_S$ that is 6,380 Toffoli and 84 queries. **B**: add $\sum_{levels}[\lceil L/\lambda\rceil+b(\lambda-1)+\lceil L/\lambda'\rceil+\lambda']$ with $L=r2^k$ (Berry et al. 2019); for $U_S$ this is 1.9e5 Toffoli (select-swap) or 8.4e6 (unary). |
| Accuracy | $\epsilon_s,\epsilon_w,\epsilon_m\le\epsilon_{block}$, which needs $b\approx125$–$152$ stored bits per word **[UNSPECIFIED IN PAPER]** |
| Norm dependence | $\alpha_s=\|S\|_F$ ($=\sqrt N$ for unit tokens); $\alpha_w=\|W\|_F$ (raw GPT-2 ≈ 108, normalized ≈ 1) |
| Assumptions / unknowns | Bucket-brigade QRAM error model (Hann et al. 2021) is not included. The classical $O(Nd)$ tree build is not counted. **Parallel QRAM ports**: Hadamard-product copies could query in parallel; without that, oracle depth equals oracle count. |

## Row 2: Attention Q, K, V projections (S1, S6)

| Item | Entry |
|---|---|
| Source | Lemma S2 p.18 (product); Thm S9 proof p.24 |
| Construction | Never materialized as separate states. $Q=SW_q$ is the product $(\alpha_s\alpha_w,\ a_s+a_w,\ \alpha_s\epsilon_w+\alpha_w\epsilon_s)$. $V^\top$ enters as $U_{W_v}^\dagger U_S^\dagger$ (real matrices: $U^\dagger$ encodes $M^\top$, p.24). |
| Oracle calls per use | $QK^\top$: $U_S$ ×1, $U_S^\dagger$ ×1, $U_{W_q}$ ×1, $U_{W_k}^\dagger$ ×1. $V$: $U_S^\dagger$ ×1, $U_{W_v}^\dagger$ ×1. |
| Qubits | ancillas add: $a_s+a_w$ (Q, K or V); $a_0=2a_s+2a_w$ ($QK^\top$) |
| Glue gates | none |
| Accuracy | $\epsilon_v=\alpha_s\epsilon_w+\alpha_w\epsilon_s$ |
| Assumptions / unknowns | Multi-head: the paper uses one head on concatenated $d\times d$ matrices (Fig. S5 note p.34), which is **not** equivalent to per-head softmax. Our `multihead="lcu"` option: LCU over $H$ heads followed by $W^O$, with $\alpha_g\to H\alpha_s\alpha_w\alpha_O$ and $H$× the calls. |

## Row 3: Attention scores $QK^\top/\alpha_0$ (S1–S2)

| Item | Entry |
|---|---|
| Source | Lemma S2; Thm S9 proof p.24; Problem 1 p.18 ($\alpha_0=\alpha_s^2\alpha_w^2$) |
| Block encoding | $(\alpha_0,\ a_0,\ 2\alpha_s\alpha_w^2\epsilon_s+2\alpha_s^2\alpha_w\epsilon_w)$ (p.24) |
| Hadamard powers | $(A/\alpha_0)^{\circ2^i}$ for $i\le m=\lfloor\log_2\ell\rfloor$. Each doubling: two parallel copies plus $P,P^\dagger$ ($2n$ CNOT). Encoding $(1,\ ja_0+(j-1)n,\ j\epsilon/\alpha)$ (Thm S5 p.20, iteration p.21). |
| Oracle calls | $2^i$ copies of $U_{QK^\top}$, so $2^{i+1}$ $U_S$ calls. Per SELECT: $K=2^{m+1}-1$ copies (31). |
| Qubits | up to $\ell a_0+(\ell-1)n$ (inside $b_f$) |
| Glue gates | $2n(2^i-1)$ CNOT for $(A/\alpha)^{\circ2^i}$; Clifford only. The paper says "$P$ can be easily constructed using $n$ CNOT gates" (p.7). |
| Depth | Copies act on disjoint registers, so oracle depth is 2 per $QK^\top$ regardless of $2^i$ (needs $2^i$ QRAM ports). |
| Accuracy | entry-wise error $\le\epsilon_0/\alpha_0$ (Lemma S3 p.20) |
| Semantic flag | **Prop. 1 [DERIVED]**: $\|x\|_2\le1$ for every row, so the softmax is within TV $(e-1)/(\sqrt N-(e-1))$ of uniform. |

## Row 4: Softmax by element-wise exponential (S3–S5)

| Item | Entry |
|---|---|
| Source | Thm S6 p.21; Thm S8 pp.23–24; Lemma S17 p.42; Eq. (C.11) p.23; Thm S9 proof p.24. Alternative route: Thm S16 p.43 (nonlinear amplitude transformation: same queries, fewer ancillas). |
| Polynomial | $f(x)=\sum_{j=0}^{\ell}(x/2)^j/j!$; $\ell$ = minimal degree with tail $\le\epsilon_{block}/N$ (needs entry error $\delta$ with $N\delta\le\epsilon$, p.24). Scen. 2: $\ell=29$ ($\epsilon=10^{-2}$), 34 ($10^{-3}$). The paper writes $\ell=O(n\log(1/\epsilon))$. |
| LCU | PREP $P_L=P_R$ on $m_{lcu}=\lceil\log_2(\ell+1)\rceil$ qubits; SELECT $W=\sum_j|j\rangle\langle j|\otimes U_{A^{\circ j}}$ built from $A^{\circ2^i}$ controlled on bit $i$. Constant term via $\frac{\sqrt N}2(U_jH^{\otimes n}-U_j(I-2|0\rangle\langle0|)H^{\otimes n})$ (C.11). Subnormalization $C_f=\sqrt N+e^{1/2}-1$. **[Typo]** p.23 writes $\sum1/j!$. |
| Oracle calls per $U_f$ | $K$ controlled $U_{QK^\top}$, i.e. $2K$ $U_S$ (cU + cU†), $K$ $U_{W_q}$, $K$ $U_{W_k}^\dagger$ |
| AA (softmax state) | state $A=U_f^\dagger(I\otimes U_j)$ with amplitude $a=\sqrt{Z_j}/C_f\in[\sqrt{N/e}/C_f,\ 1]$. **Exact**: $R=\lfloor\pi/4\arcsin a\rfloor$ ($=0$ for $Z_j\approx N$). **Fixed-point**: $2R+1\ge\ln(2/\delta)/a_{min}$ ($R=37$). Calls: $R+1$ of $A$ (i.e. $U_f^\dagger$), $R$ of $A^\dagger$. |
| Hadamard square | two parallel copies of the softmax state plus $2n$ CNOT; gives $p_k=\mathrm{softmax}_{jk}$ (encoding factor 1) |
| Oracle calls per $p$ | $2(2R_{att}+1)K$ $U_{QK^\top}$, so $4K(2R_{att}+1)$ $U_S$ (124 in Scen. 2) |
| Qubits | $b_f=\ell a_0+(\ell-1)n+2\lceil\log_2(\ell+1)\rceil$ = 1,970. Softmax state: $2n+3b_f+2$ = 5,936. $p$: $2a_{soft}+n$ = 11,884. |
| Glue gates per $U_f$ | PREP×2: $2(2^{m_{lcu}}-1)$ rotations and $2(2^{m_{lcu}}-2)$ CNOT; (C.11): $2(n-1)$ Toffoli + $4n$ H + $2n$ CNOT; Hadamard powers: $2n(K-\lfloor\log\ell\rfloor-1)$ CNOT. Per AA round: $(b_f-1)+(b_f+n-1)$ Toffoli (temporary AND), plus 2 rotations if fixed-point. Under control: CNOT→Toffoli, rotation→2 rotations + 2 CNOT. |
| Accuracy | state error $O((\epsilon_0\sqrt{N/Z_j})^{1/2})$ via Lemma S4. **The square root of the input error is the origin of the $\epsilon^8$ law.** |
| Faithful-temperature variant **[DERIVED]** | To reproduce $\mathrm{softmax}(QK^\top/\sqrt{d_h})$ needs $f(x)=e^{\beta x/2}$ with $\beta=\alpha_0/\sqrt{d_h}$ (256 in Scen. 2). Then $\ell=\Theta(\beta)$ (429), $C_f=\sqrt N+e^{\beta/2}-1$ and $R_{att}\approx\frac\pi4e^{\beta/2}/\sqrt N$: $6.8\times10^{53}$ in Scen. 2 and $2.7\times10^{12}$ already at $N=512,d=256$. |

## Row 5: Value aggregation and output projection (S6)

| Item | Entry |
|---|---|
| Source | Thm S9 p.24. $W^O$: App. A.2 p.16 (classical only). |
| Construction | $(U_{W_v}^\dagger U_S^\dagger)\cdot U_p$ gives an $(\alpha_g=\alpha_s\alpha_w,\ a_g=a_p+a_s+a_w)$-encoding with row $j=G^{soft}_j$. **[INTERNAL INCONSISTENCY]** The text after Cor. S1 (p.25) says $\alpha_g=\alpha_s\alpha_w\sqrt N$. We follow Thm S9 because Thm S12 uses it. |
| Oracle calls per $U_G$ | $U_S^\dagger$ ×1, $U_{W_v}^\dagger$ ×1, plus row 4 |
| Qubits | $a_g$ = 11,912 |
| Glue gates | none beyond row 4 |
| Accuracy | $O(\alpha_s\alpha_w(N/Z_j)^{1/4}\sqrt{\epsilon_s+\epsilon_w})$ (Thm S9) |
| Assumptions / unknowns | $W^O$ is absent from the quantum algorithm **[UNSPECIFIED IN PAPER]**. With `multihead="lcu"`: $+1$ $U_{W_O}^\dagger$, $H$ controlled heads, $\alpha_g\to H\alpha_s\alpha_w\alpha_O$. |

## Row 6: Residual connections and LayerNorm (S7, S7′, S9)

| Item | Entry |
|---|---|
| Source | Thm S10 pp.25–26; Thm S7 p.22 (proof in App. E.2 p.39); Lemma S1; Eqs. (C.17)–(C.20); LN2: Thm S12 proof pp.28–29; general $\gamma,\beta$: App. E.7 pp.43–44 |
| Construction | (1) $U_{res}=\mathrm{LCU}(U_G,U_S)$ with $P|0\rangle\propto\sqrt{\alpha_g}|0\rangle+\sqrt{\alpha_s}|1\rangle$; factor $\alpha_g+\alpha_s$. (2) Thm S7 turns $U_{res}^\dagger(I\otimes U_j)|0\rangle$ into $\mathrm{diag}(G_j+S_j)$ using 1 cU + 1 cU†. (3) Mean: $U_{res}\cdot H^{\otimes\log d}$ plus a row swap gives $\sqrt d\,\bar s_jI$ (1 call). (4) LCU with $P_1,P_2\propto|0\rangle\pm d^{-1/2}|1\rangle$. (5) Apply $H^{\otimes\log d}$ to $|0\rangle$. |
| Subnormalization | $\alpha_{LN1}=(\sqrt d+1)(\alpha_g+\alpha_s)/\varsigma$, verified numerically **[DERIVED]**. The paper writes $O(\sqrt d(\alpha_g+\alpha_s)/\varsigma)$. LN2: $\alpha_{out}=(\sqrt d+1)(\alpha_B+\alpha_{in})/\varsigma'$. |
| Oracle calls | $U_{res}$: 3 per LN, all controlled (2 cU + 1 cU†). Each $U_{res}$ is 1 $U_G$ + 1 $U_S$. Schedule A adds $(2R_{LN1}+1)$ LN1 states per $\psi$. |
| Qubits | LN1: $2a_g+n+4$ = 23,840. LN2: $2(a_B+1)+n+4$ = 95,466. AA (S7′): +1 for fixed-point. |
| Glue gates | per LN: 4 rotations (two 1-qubit PREPs), $4n$ CNOT (amplitude copy and row swap), $2\log d$ H. Per S7′ AA round: $(a_{LN1}-1)+(a_{LN1}+n-1)$ Toffoli. |
| Accuracy | $O((\epsilon_g+\epsilon_s)/\varsigma)$ (Thm S10). The $1/\varsigma$ blows up when the residual stream is nearly constant. |
| Assumptions / unknowns | $\gamma=1/\sqrt d$ scalar, $\beta=0$ (Problem 2). Real LN has per-channel $\gamma,\beta\in\mathbb R^d$, which needs a diagonal block encoding of $\gamma$ (+1 LCU, factor $\max|\gamma_k|$) **[UNSPECIFIED IN PAPER]**. Post-LN only. $\varsigma,\varsigma'=\Omega(1)$ is assumed. The schedule-A amplification is not stated in the paper (see `02_algorithm_map.md` §4). |

## Row 7: Feed-forward network $M_2\,\mathrm{GELU}(M_1\psi)$ (S8)

| Item | Entry |
|---|---|
| Source | Thm S11 pp.27–28; Cor. S2 p.27; Lemma S5 p.27 (refs [38]); Thm S4 p.18 (QSVT); Thm S7 |
| Construction | $U_{M_1}U_\psi$ gives $M_1\psi/(\alpha_{in}\alpha_m)$. Thm S7 gives the diagonal encoding (1 cU + 1 cU†). QSVT of $\tfrac14(1+\mathrm{erf}(k_{erf}x))$, $|f|\le\frac12$ as Thm S4 requires. Multiply the state $M_1\psi$ by it (importance-weighted [48], which reproduces $x\cdot\Phi(x)$=GELU without a dimension factor), then by $U_{M_2}$. |
| Degree | $\ell_{erf}$: Lemma S5 gives $O(k\log1/\epsilon)$. Our constructive value: $\ell_{erf}=2\lceil\sqrt{2\max(k^2,\ln1/\delta')\ln(4/\delta')}\rceil+1$ with $\delta'=\epsilon\sqrt\pi/2k$ **[EXTERNAL Sachdeva–Vishnoi Thm 4.1]**, verified by Chebyshev interpolation in tests. Scen. 2: 247 (schedule A, $k=0.71$); **50,745** (schedule B, $k=1{,}838$). |
| Oracle calls per $B$ | $U_\psi$: $2\ell_{erf}+1$ (QSVT: $\lceil\ell/2\rceil$ cU of the diagonal block + $\lfloor\ell/2\rfloor$ cU†, each diagonal block being 1 cU + 1 cU† of $U_{M_1}U_\psi$, plus 1 uncontrolled). $U_{M_1}$: $2\ell_{erf}+1$. $U_{M_2}$: 1. |
| Subnormalization | $\alpha_B=2\alpha_{in}\alpha_m^2$ (Thm S11 / S12 proof) |
| Qubits | $a_{diag}=2(a_\psi+a_m)+n+2$ = 47,722; $a_B=2a_\psi+n+2a_m+4$ = 47,724; plus 1 QSVT signal qubit |
| Glue gates | QSVT: $\ell_{erf}+1$ projector-controlled phases, each $(a_{diag}-1)$ Toffoli + 2 rotations (real-part trick). This is the single largest glue term in schedule B. |
| Accuracy | $O\big((\frac{\sqrt{N_2}}{C}\alpha_m^2\ell'\sqrt{\alpha_m\epsilon+\epsilon_m})^{1/2}\big)$ (Thm S11). Another square root. |
| Assumptions / unknowns | Biases $b_1,b_2$ dropped **[UNSPECIFIED IN PAPER]**; adding them costs +1 LCU each, factor $\|b\|$. SwiGLU (Llama) would need an element-wise *product* of two vectors (Thm S5 on diagonals, roughly doubling the cost), not covered. **Literal schedule B** puts $\alpha_{LN1}\sim\sqrt{Nd}$ into $k_{erf}$, so the degree is $\propto\sqrt{Nd}$. |

## Row 8: Final amplification and classical output extraction (S10–S12)

| Item | Entry |
|---|---|
| Source | Thm S12 p.28 (factor 1 after AA); Thm S14 p.30 (Kerenidis–Landman–Prakash [37]); App. C.7 p.30 |
| AA | amplitude $1/\alpha_{out}$. Exact $R_{out}=67$; fixed-point 228 ($\delta=\epsilon$). Calls: $R_{out}+1$ LN2 forward, $R_{out}$ LN2 inverse. |
| Glue per AA round | $(a_{out}-1)+(a_{out}+n-1)$ Toffoli ≈ 1.9e5 |
| Tomography | $\ell_\infty$: $N_{tomo}=36\ln d/\delta^2$ uses of the state circuit **[EXTERNAL constant]**; the paper says $O(\log d/\epsilon^2)$ controlled-U. **Relative precision $r$**: $\delta=r/\sqrt d$, so $N_{tomo}=36\,d\ln d/r^2$ = 1.84e7 ($d=768$, $r=0.1$). Half the runs are controlled (sign estimation), +1 control qubit. |
| Next token | classical $2dV+5V$ FLOPs ($V=50{,}257$: $7.7\times10^7$) |
| Qubits | $n+a_{out}+1_{AA}+1_{ctrl}$ = 95,479 (Scen. 2, $\epsilon=10^{-2}$); 111,895 at $10^{-3}$ |
| Accuracy | final $L_\infty$ $\epsilon$ (state) and $\delta$ (readout). Success $\ge1-1/\mathrm{poly}(d)$. |
| Assumptions / unknowns | The paper takes $\delta$ constant. Since entries are $\sim1/\sqrt d$, a constant $\delta$ is vacuous (the zero vector satisfies it). Multilayer reload error propagation is not analyzed (`01_io_contract.md` §3.3). |

---

## 9. Summary ledger, Scenario 2 ($N=2048$, $d=768$, $H=12$), one output state, Track A0

| Row | Calls into oracles (cU + cU†) | Peak live qubits | Glue Toffoli | Glue rotations |
|---|---|---|---|---|
| 1 Oracles | – | 14 each | 0 (A0) | 0 |
| 2–3 $QK^\top$ + Hadamard powers (per $U_f$) | 31 $U_{QK^\top}$ = 62 $U_S$ + 31 $U_{W_q}$ + 31 $U_{W_k}$ | ≤ 1,970 | 0 (CNOT only) | 0 |
| 4 softmax row $p$ (per call) | 248 | 11,884 | 1.3e3 | 124 |
| 5 $G$ (per call) | 250 | 11,912 | 1.3e3 | 124 |
| 6 LN1 state (per call) | 753 | 23,840 | 4.9e3 | 758 |
| 6′ LN1 amplified (per call) | 3.07e6 | 23,840 | 1.2e8 | 3.1e6 |
| 7 FFN $B$ (per call) | 1.52e9 | 47,724 | 1.1e11 | 1.5e9 |
| 6″ LN2 state (per call) | 4.58e9 | 95,466 | 3.2e11 | 4.6e9 |
| 8 output state (once) | **6.18e11** | **95,479** | **4.3e13** | **6.2e11** |

Converted to T gates, the output state costs **4.85e14 T** (A0), 3.5e17 (B), and 3.04e18 (A0, conservative AA). Readout ×1.84e7 gives **8.9e21 T** (A0). The full tables for every scenario, track and constant choice are in `results/benchmark_tables.md`.

## 10. Unknowns list (all exposed as estimator knobs)

| Knob | Paper | Default | Range explored |
|---|---|---|---|
| `c_block` | hidden constant in Eq. (C.33) | 1 | – |
| `aa_mode` | "$O(\alpha)$ amplification" | exact (opt.) / fixed-point (cons.) | both |
| `schedule` | not stated | A | A, B |
| `erf_degree` | $O(k\log1/\epsilon)$ | Sachdeva–Vishnoi | SV, paper with c=1 |
| `bits` | not stated | $\lceil\log_2 1/\epsilon_{block}\rceil$ | – |
| `zj_over_n` | $\Omega(N)$ | 1 | $[1/e,e]$ (Prop. 1) |
| `varsigma`, `varsigma2` | $\Omega(1)$ | 1 | – |
| `alpha_w`, `alpha_m` | $O(1)$ | 1 | 1 to $\sqrt d$; raw GPT-2 ≈ 108 |
| `multihead` | not treated | paper (single head) | lcu |
| `attention` | $\alpha_0=\alpha_s^2\alpha_w^2$ | paper | faithful ($\beta=\alpha_0/\sqrt{d_h}$) |
| `c_tomo`, `tomo_relative` | $O(\log d/\epsilon^2)$, constant $\epsilon$ | 36, relative | absolute |
| `qrom`, `t_per_toffoli`, `rot_a`, `rot_b` | – | select-swap, 4, 3, 10 | unary |

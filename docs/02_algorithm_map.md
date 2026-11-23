# Phase 2: End-to-end algorithm map (one target token $j$, one layer)

Pinned to arXiv:2402.16714v3 (see `01_io_contract.md` §0). Main sources:
- §II.B (pp.3–4), the brief's "II.2";
- §II.D (p.6), the brief's "II.4";
- Methods IV.A–C (p.7);
- App. C.1–C.6 (pp.19–29);
- App. D.3 (pp.35–36).

The quantities quoted come from `src/estimator.py`. Scenario 2 means $N=2048$, $d=768$, $\epsilon=10^{-2}$, exact-AA ("optimistic") constants, schedule A.

## 1. Stage-by-stage dataflow

| # | Stage | Input object | Output object | Primitive(s) | Source |
|---|---|---|---|---|---|
| S0 | Oracles | QRAM words of $S,W_{q,k,v},M_{1,2}$ | block encodings $U_S$ $(\alpha_s,a_s)$, $U_W$, $U_M$ | **[ASSUMED ORACLE]** Kerenidis–Prakash data structure | Def. 4 p.18; Lemma S11 p.38 |
| S1 | $QK^\top$ | $U_S,U_{W_q},U_{W_k}$ | $(\alpha_0=\alpha_s^2\alpha_w^2,\ a_0=2a_s+2a_w)$-encoding $U_{QK^\top}=U_S\,U_{W_q}\,U_{W_k}^\dagger\,U_S^\dagger$ | block-encoding product | Lemma S2 p.18; Thm S9 proof p.24 |
| S2 | Hadamard powers | $U_{QK^\top}$ | $(1,\ ja_0+(j-1)n)$-encodings of $(A/\alpha_0)^{\circ j}$ for $j=2^i$, $i\le\lfloor\log_2\ell\rfloor$ | tensor copies + permutation $P$ ($n$ CNOTs) | Thm S5 p.20 (Eq. C.4–C.5); iteration p.21 |
| S3 | Element-wise $e^{x/2}$ | Hadamard powers | $(C_f,\ b_f)$-encoding of $\exp\circ(A/2\alpha_0)$ restricted to row $j$ | **LCU** over monomials (SELECT $W$ + PREP $P_L,P_R$), constant term via the all-ones-row LCU (C.11) | Thm S6 p.21; Thm S8 p.23; Lemma S17 p.42 |
| S4 | Softmax state | $U_f^\dagger(I\otimes U_j)$ | $(1,\ 2n+3b_f+2)$-state-encoding of $\sum_k\sqrt{\mathrm{softmax}_{jk}}\,|k\rangle$ | **AA**: $\lfloor\pi/(4\arcsin(\sqrt{Z_j}/C_f))\rfloor$ rounds | Thm S8 p.23–24 |
| S5 | Softmax row | two copies of S4 | $(1,\ 2a_{soft}+n)$-encoding of the vector $p=\mathrm{softmax}(QK^\top/\alpha_0)_{j\cdot}$ | Hadamard product of a state with itself | Thm S9 proof p.24 |
| S6 | Value aggregation | S5, $U_S^\dagger$, $U_{W_v}^\dagger$ | $(\alpha_g=\alpha_s\alpha_w,\ a_g)$-encoding $U_G$ with row $j$ equal to $G^{soft}_j$ | product with $V^\top$ | Thm S9 p.24 |
| S7 | Residual + LN1 | $U_G$, $U_S$ | $(\alpha_{LN1}=(\sqrt d+1)(\alpha_g+\alpha_s)/\varsigma,\ 2a_g+n+4)$-state-encoding of $\mathrm{LN}(G_j+S_j)$ | **LCU** $(\sqrt{\alpha_g},\sqrt{\alpha_s})$; diagonal **amplitude encoding** (cU, cU†); mean via $H^{\otimes\log d}$; **LCU** $(1,-1/\sqrt d)$ | Thm S10 p.25–26; Thm S7 p.22 |
| S7′ | (schedule A) amplify | S7 | $(1,\cdot)$-state of LN1 | **AA**, $\approx\frac\pi4\alpha_{LN1}$ rounds (2,041 in Scen. 2) | **[UNSPECIFIED IN PAPER]**, but needed to reproduce the Thm S12 count (see §4) |
| S8 | FFN | $\psi$ = S7′ (or S7), $U_{M_1},U_{M_2}$ | $(\alpha_B=2\alpha_{in}\alpha_m^2)$-encoding with first column $M_2\,\mathrm{GELU}(M_1\psi)$ | $U_{M_1}U_\psi$; diagonal amplitude encoding (Thm S7); **QSVT** of $\tfrac14(1+\mathrm{erf}(\alpha_{in}\alpha_m x/\sqrt2))$; product with $U_{M_2}$ | Thm S11 p.27–28; Cor. S2; Lemma S5 |
| S9 | Residual + LN2 | S8, $\psi$ | $(\alpha_{out}=(\sqrt d+1)(\alpha_B+\alpha_{in})/\varsigma')$-state of $\mathrm{Transformer}(S,j)$ | as S7 | Thm S12 proof p.28–29 |
| S10 | Final AA | S9 | $(1,\ a_{out},\ \epsilon)$-state-encoding | **AA**, $\approx\frac\pi4\alpha_{out}$ rounds (67) | Thm S12 statement p.28 |
| S11 | Readout | S10 | classical $\psi'$ with $\|\psi'-\psi\|_\infty\le\delta$ | $\ell_\infty$ tomography: $36\ln d/\delta^2$ runs (half controlled) | Thm S14 p.30; App. C.7 |
| S12 | Next token | $\psi'$ | sampled token | classical $W_U\psi'$ ($2dV$ FLOPs), softmax, sample | App. C.7 p.30 |

## 2. What each primitive does, and where it appears

| Primitive | Role in this algorithm | Called at |
|---|---|---|
| **Amplitude (state-prep) encoding** (Def. 2) | Carries every *vector*: the softmax row, the LN outputs, the FFN input and output. Its $L_\infty$ error is what Lemma S4 normalizes. | S4, S7, S8, S9, S10 |
| **Block encoding** (Def. 1) | Carries every *matrix*: $S,W,M,QK^\top,V$, Hadamard powers, the diagonal matrices built from amplitudes, and the attention row embedded as a matrix. | S0–S3, S5, S6, S8 |
| **Diagonal amplitude block encoding** (Thm S7; Refs [47,48]) | Turns a state $\sum\psi_k|k\rangle$ into $\mathrm{diag}(\psi)/\alpha$, so that element-wise nonlinearities on a *vector* can be applied by QSVT. Uses 1 cU + 1 cU† (the $O(1)$ in Thm S7, made explicit **[DERIVED]**). | S7 (LN1), S8 (before GELU), S9 (LN2) |
| **QSVT** (Thm S4) | Applies the real polynomial approximating $\tfrac14(1+\mathrm{erf}(kx))$ with $k=\alpha_{in}\alpha_m/\sqrt2$. Degree $\ell_{erf}$ (Lemma S5: $O(k\log1/\epsilon)$; our constructive Sachdeva–Vishnoi bound: 247 for $k=0.71$ at $\epsilon_{block}=10^{-37.5}$). | S8 only |
| **LCU** (Lemma S1) | (i) Exponential polynomial $\sum_j c_j(A/\alpha)^{\circ j}$ (S3). (ii) Constant term $c_0\cdot\mathbf 1_{j\cdot}$ via (C.11). (iii) Residual sums $G+S$ (S7) and $B+\psi$ (S9). (iv) Mean subtraction $\mathrm{diag}(x)-\bar s I$ (S7, S9). (v) Optional multi-head sum (our extension). | S3, S7, S9 |
| **Element-wise function via Hadamard products** (Thm S2/S5/S6) | The paper's new tool. A monomial $x^j$ is applied entry-wise as $j-1$ Hadamard products, i.e. tensor copies followed by the CNOT permutation $P$. | S2–S3 |
| **Amplitude amplification** | Raises a subnormalized state to amplitude ≈1. The rounds are set by the subnormalization (see §3). | S4, S7′, S10, plus the implicit AA inside tomography |
| **Uncomputation** | See §5. | everywhere |

## 3. How subnormalization sets the repetition counts

With exact AA on amplitude $a$: $R=\lfloor\pi/(4\arcsin a)\rfloor$, using $R+1$ calls of $A$ and $R$ calls of $A^\dagger$.

With fixed-point AA (Yoder–Low–Chuang) when only $a\ge a_{min}$ is known: $2R+1\ge\ln(2/\delta)/a_{min}$.

| AA site | amplitude $a$ | Scenario 2, exact | Scenario 2, fixed-point ($\delta=\sqrt{\epsilon_{block}}$ inside, $\epsilon$ final) |
|---|---|---|---|
| S4 softmax | $\sqrt{Z_j}/C_f$, with $C_f=\sqrt N+e^{1/2}-1$; $Z_j\in[N/e,Ne]$ by Prop. 1 | 0.986, so $R_{att}=0$ | $a_{min}=0.60$, so $R_{att}=37$ |
| S7′ LN1 (schedule A) | $1/\alpha_{LN1}$, with $\alpha_{LN1}=(\sqrt d+1)(\alpha_s\alpha_w+\alpha_s)/\varsigma=2{,}599$ | $R_{LN1}=2{,}041$ | 56,963 |
| S10 output | $1/\alpha_{out}$, with $\alpha_{out}=(\sqrt d+1)(2\alpha_{in}\alpha_m^2+\alpha_{in})/\varsigma'=86.1$ | $R_{out}=67$ | 228 |
| S10 output, schedule B (literal Thm S11: no S7′) | $\alpha_{out}=(\sqrt d+1)\cdot3\alpha_{LN1}=2.2\times10^5$; GELU degree uses $k=\alpha_{LN1}/\sqrt2=1{,}838$, so $\ell_{erf}=50{,}745$ | – | 593,029 |

The paper's informal $\sqrt{N}$ comes from $\alpha_{LN1}\propto\sqrt d\,\alpha_s$ (stage S7′), **not** from attention. Attention costs $O(1)$ AA rounds precisely because of the flattening in Prop. 1.

## 4. Schedule ambiguity: where is $\alpha$ paid? [UNSPECIFIED IN PAPER]

Thm S11 (p.27) takes an *un-amplified* $(\alpha,a,\epsilon)$-state and spends $\ell'=\tilde O(\alpha\alpha_m\log1/\epsilon_m)$ calls of it. Its output factor $(\sqrt d+1)\alpha\alpha_m^2/\varsigma'$ also contains $\alpha$. A literal composition (schedule B) therefore pays $\alpha$ **twice**: $\propto\alpha^2=d\,\alpha_s^2\alpha_w^2/\varsigma^2\sim Nd$.

The final count in Thm S12, $O(d\alpha_s\alpha_w\alpha_m^3\ell\sqrt{N/Z_j}\log(1/\epsilon_m)/(\varsigma\varsigma'))$, pays it **once**. That is exactly what you get by amplifying the LN1 state first (schedule A): $\alpha$ AA rounds, then FFN degree $\propto\alpha_m$, then $\sqrt d\alpha_m^2/\varsigma'$ output rounds. Algebraically,
$$\underbrace{\tfrac{\sqrt d\alpha_s\alpha_w}{\varsigma}}_{S7'}\cdot\underbrace{\alpha_m\log\tfrac1{\epsilon_m}}_{S8}\cdot\underbrace{\tfrac{\sqrt d\alpha_m^2}{\varsigma'}}_{S10}\cdot\underbrace{\ell\sqrt{N/Z_j}}_{S3\text{–}S4}=\frac{d\alpha_s\alpha_w\alpha_m^3\ell\sqrt{N/Z_j}\log(1/\epsilon_m)}{\varsigma\varsigma'}.$$
We adopt schedule A as the default. Its error analysis needs one more AA error term, which the paper does not state. Schedule B is reported as "literal S11".

## 5. Register layout (paper-literal ancilla accounting)

$n_{sys}=\lceil\log_2\max(N,d,d_{ff})\rceil$: 12 in Scenario 2, 10 in Scenario 1. That is a single system register, which holds the token index for $QK^\top$ and the feature index for $S$, $W$, $M$.

| Register | Width (formula, source) | Scen. 1 | Scen. 2 | Lifetime / uncomputed by |
|---|---|---|---|---|
| system $|k\rangle$ | $n_{sys}$ | 10 | 12 | whole run; measured only in tomography |
| $U_S$ / $U_W$ / $U_M$ ancilla | $n_{sys}+2$ (Lemma S11) | 12 | 14 | inside each oracle call. A1/B: lookups are uncomputed inside the call (QROM unlookup). |
| $QK^\top$ ancilla $a_0$ | $2a_s+2a_w$ (p.24) | 48 | 56 | flags of the product; cleared only by the inverse call |
| element-wise block $b_f$ | $\ell a_0+(\ell-1)n+2\lceil\log_2(\ell+1)\rceil$ (Thm S6) | 1,450 | 1,970 | contains $\ell$ copies of $a_0$, the $(\ell-1)$ Hadamard-product $n$-registers, and the PREP register; cleared by $P_L^\dagger$ plus AA |
| softmax state | $2n+3b_f+2$ (Thm S9 proof) | 4,372 | 5,936 | AA reflection acts on these |
| softmax row ($p$) | $2a_{soft}+n$ (Thm S5) | 8,754 | 11,884 | two parallel copies |
| $G$ | $a_p+a_s+a_w$ (Lemma S2) | 8,778 | 11,912 | |
| LN1 state | $2a_g+n+4$ (Thm S10) | 17,570 | 23,840 | cU and cU† need separate ancilla copies (doubling) |
| FFN diag | $2(a_\psi+a_m)+n+2$ (Thm S7) | 35,176 | 47,722 | QSVT signal qubit + projector-controlled phases |
| FFN $B$ | $2a_\psi+n+2a_m+4$ (Thm S11) | 35,178 | 47,724 | |
| output | $2(a_B+1)+n+4$ (Thm S10 pattern) | 70,372 | 95,466 | final AA reflection |
| **peak logical** | $n+a_{out}+1_{AA}+1_{tomo\ ctrl}$ | **70,383** | **95,479** (≈112k at $\epsilon=10^{-3}$) | |
| Track A1/B extras | phase-gradient $b$ qubits; select-swap $\lambda b+\log L$ | +107…+20k | +125…+19.6k | catalytic; reused across calls |

The paper says the qubit count is "logarithmic in the problem size" (D.1 p.34). That is true in $N$ and $d$, but three factors pile up: the polynomial degree $\ell$ inside $b_f$, the doubling at each Thm S7 / S10 / S11 composition ($\times2^4$), and $\log(1/\epsilon_{block})\approx 8\log(1/\epsilon)$. Together they give **~10⁵ logical qubits**. **Optimization flag for the sync [DERIVED]:** after an AA stage the sub-circuit's ancillas are back in $|0\rangle$ up to $\delta$. A careful implementation could reuse them across the cU / cU† doubling and cut the peak by up to ~16×. We have not proven this, so the ledger keeps the paper-literal count.

## 6. Where uncomputation is mandatory

1. **Inside every oracle (Tracks A1/B).** The angle lookup is followed by an *unlookup* (measurement-based, Berry et al. 2019) after the controlled rotation. Leftover QROM output would entangle with the system and break the interference that AA and QSVT rely on.
2. **Hadamard product.** $P^\dagger$ after $(U_{A_1}\otimes U_{A_2})$ (Eq. C.5). Without it the target block is not $A_1\circ A_2$.
3. **LCU.** $P_L^\dagger$ after SELECT (Lemma S1). The coefficient register is post-selected on $|0\rangle$ and is uncomputed by construction.
4. **Before every AA.** The reflection $S_{good}=I-2|0^a\rangle\langle0^a|\otimes I$ needs the "good" branch flagged by *all* ancillas being zero. Each AA round applies $A^\dagger$, which uncomputes all garbage of $A$. This is why each round costs 2 calls of the whole sub-circuit, and why sub-circuits must not measure mid-circuit.
5. **Thm S7 diagonal encoding.** The cU / cU† pair: the cU† returns the state-preparation workspace.
6. **QSVT.** The alternating $U,U^\dagger$ sequence; projector-controlled phases compute and uncompute an AND of all $a_{diag}$ ancillas (temporary-AND, uncomputed by measurement).
7. **Tomography.** The whole S10 circuit is applied as a controlled unitary ($36\ln d/\delta^2$ times). It must be a clean unitary, which is why intermediate measure-and-postselect shortcuts are not allowed.

## 7. Diagrams

### 7.1 Pipeline (one token, one layer)

```mermaid
flowchart TD
  subgraph ORACLES["S0  [ASSUMED ORACLE] QRAM + data structure (Track A0 free · A1 rotations · B QROM)"]
    US["U_S (α_s=‖S‖_F)"]; UWq["U_Wq"]; UWk["U_Wk"]; UWv["U_Wv"]; UM1["U_M1"]; UM2["U_M2"]
  end
  US & UWq & UWk --> QKT["S1  U_QKᵀ = U_S·U_Wq·U_Wk†·U_S†   α₀=α_s²α_w²  (Lemma S2)"]
  QKT --> HP["S2  Hadamard powers (A/α₀)^∘2^i, i ≤ ⌊log₂ℓ⌋  — K = 2^{m+1}−1 copies, CNOT-permutation P  (Thm S5)"]
  HP --> LCU1["S3  LCU: Σ_j c_j (A/α₀)^∘j + √N·c₀·1_j   C_f = √N + e^{1/2} − 1  (Thm S6, C.11)"]
  LCU1 --> AA1["S4  AA (R_att rounds) → |√softmax_j⟩   (Thm S8)"]
  AA1 --> SQ["S5  Hadamard square (2 parallel copies) → p = softmax_j  (Thm S5)"]
  SQ --> G["S6  × V† = U_Wv†·U_S†  → G_j,  α_g = α_sα_w  (Thm S9)"]
  US --> R1
  G --> R1["S7  LCU(G,S) → diag-amp-enc (cU,cU†) − mean·I → LN1 state,  α_LN1=(√d+1)(α_g+α_s)/ς  (Thm S10,S7)"]
  R1 --> AA2["S7′ AA (R_LN1 ≈ π/4·α_LN1)   [schedule A; reproduces Thm S12 count]"]
  AA2 --> F1["S8a  U_M1·U_ψ → diag(M1ψ) (cU,cU†)  (Thm S7)"]
  UM1 --> F1
  F1 --> QSVT["S8b  QSVT ¼(1+erf(α_in α_m x/√2)), degree ℓ_erf  (Thm S4, Lemma S5)"]
  QSVT --> F2["S8c  × U_M2 → B, α_B=2α_inα_m²  (Thm S11)"]
  UM2 --> F2
  F2 --> R2["S9  LCU(B,ψ) → LN2 state, α_out=(√d+1)(α_B+α_in)/ς′  (Thm S12 proof)"]
  AA2 --> R2
  R2 --> AA3["S10  AA (R_out) → (1, a_out, ε)-state |Transformer(S,j)⟩  (Thm S12)"]
  AA3 --> TOMO["S11  ℓ∞ tomography: 36 ln d / δ² controlled runs  (Thm S14)"]
  TOMO --> CL["S12  classical W_U·ψ′, softmax, sample next token  (App. C.7)"]
  CL -. "layer ℓ+1 needs ALL N rows: repeat S0–S11 for j=1..N, reload Nd words" .-> ORACLES
```

### 7.2 Ancilla lifecycle (nesting = registers that must coexist)

```mermaid
flowchart LR
  subgraph OUT["a_out ≈ 95k (Scen. 2)  — live for the whole final AA"]
    subgraph LN2["LN2: 2·(a_B+1)+n+4"]
      subgraph B["FFN B: 2a_ψ+n+2a_m+4"]
        subgraph PSI["ψ = LN1: 2a_g+n+4  (×2 copies: cU and cU†)"]
          subgraph GG["G: a_p+a_s+a_w"]
            subgraph PP["p: 2·a_soft+n  (2 parallel copies)"]
              subgraph SOFT["softmax: 2n+3b_f+2"]
                BF["b_f = ℓ·a₀+(ℓ−1)n+2log ℓ   (ℓ copies of QKᵀ flags, LCU index)"]
              end
            end
          end
        end
      end
    end
  end
```

Lifecycle rule: a block's ancillas are created in $|0\rangle$, carry flag information while the block's output is "in use", and are returned to $|0\rangle$ only by the matching inverse call ($A^\dagger$ in AA, $U^\dagger$ in QSVT, $P_L^\dagger$ in LCU, unlookup in QROM). None of the paper's constructions lets two concurrently-flagged blocks share an ancilla, so registers nest as drawn.

# Phase 1: Input/Output contract, single-layer scope, and the next-token extension

*Author: Sane (independent track; compare with Zitian's ledger). Status: first-round, algorithm level.*

## 0. Version pin (applies to every citation in this repo)

| Field | Value |
|---|---|
| Title (v3) | *Quantum Transformer: Accelerating model inference via quantum linear algebra* |
| Earlier title (v1/v2) | *Quantum linear algebra is all you need for Transformer architectures* |
| Authors | Naixu Guo, Zhan Yu, Matthew Choi, Yizhan Han, Aman Agrawal, Kouhei Nakaji, Alán Aspuru-Guzik, Patrick Rebentrost |
| arXiv | **arXiv:2402.16714v3 [quant-ph]**. The arXiv stamp reads 29 Oct 2025; the PDF header says "Dated: October 30, 2025". |
| PDF used | 45 pages, SHA-256 `090c4d15034f3c80453e7c29854a6b871f55d5adad528ca4f29810eb54ebc9ec` |
| Numbering note | v3 numbers its main-text sections II.A–D and its Supplementary-Material appendices A.1–E.7. The sprint brief's "Section II.2" is v3's **§II.B** (Quantum transformer architecture) and its "II.4" is **§II.D** (Runtime and speedup). Appendix references (A.2, A.3, B, C.6, C.7, D.3) match v3 exactly. Page numbers below are PDF pages. |

Citation tags used throughout:
- **[PAPER x]**: a statement in the paper.
- **[DERIVED]**: our own derivation.
- **[UNSPECIFIED IN PAPER]**: something the paper leaves open, for which we give a conservative bound.
- **[ASSUMED ORACLE / UNRESOLVED COST]**: a black box we count by calls, never as elementary gates.
- **[EXTERNAL]**: a constant taken from another paper. Verify these before publication.

---

## 1. Classical baseline that the quantum circuit reproduces (App. A.2, pp. 14–17)

### 1.1 Tensor contract

| Object | Shape | Source | Remark |
|---|---|---|---|
| Sentence / sequence matrix $S$ | $N\times d$ | App. A.2 p.14; Def. 4 p.18 | Rows are token embeddings plus positional embeddings. Fig. S2 (p.31) adds positional embeddings before taking norms. |
| $d = d_{model} = d_k = d_v$ | scalar | p.14–15 "we will keep this condition" | The paper uses one $d$ everywhere. |
| $W_q, W_k, W_v$ | $d\times d$ | Eq. (A.1), Def. 4 | Single-head analysis. |
| Heads $H$ ($h$ in paper) | $W_i^{Q,K,V}\in\mathbb R^{d\times\lceil d/h\rceil}$, $W^O\in\mathbb R^{d\times d}$ | p.16 | **[UNSPECIFIED IN PAPER]** for the quantum algorithm: "We do not describe further details on multi-head attention in this work" (p.25). Fig. S5 (p.34) concatenates heads into square matrices. |
| $d_h$ | $d/H$ | p.16 | GPT-2 small: $768/12 = 64$. |
| $d_{ff}$ | $4d$ | after Eq. (A.5) p.16: "In most practical cases, $d_{ff}=4d$" | $M_1\in\mathbb R^{d\times d_{ff}}$, $M_2\in\mathbb R^{d_{ff}\times d}$. Def. 4 transposes these to the column convention: $M_1\in\mathbb R^{N_1\times N}$, $M_2\in\mathbb R^{N_2\times N_1}$. |
| Attention | $G^{soft}=\mathrm{softmax}(QK^\top/\alpha_0)\,V$ | Eq. (A.1) | Classical $\alpha_0=\sqrt d$ (p.15). The quantum version **redefines** it as $\alpha_0=\alpha_s^2\alpha_w^2$ (Problem 1, Eq. (B.1) p.18). See §1.3. |
| Causal mask | $M_{jk}=0$ for $k\le j$, $-\infty$ otherwise | Eq. (A.3) p.16 | Quantum version: Cor. S1 p.25. |
| Residual + LN | $\mathrm{LN}_{\gamma,\beta}(G_j,S_j)=\gamma\frac{G_j+S_j-\bar s_j\vec 1}{\varsigma}+\beta$ | Eq. (A.4) p.16 | The quantum problem fixes **scalar** $\gamma=1/\sqrt d$ and $\beta=0$ (Problem 2 p.19), so the output has unit $L_2$ norm. The general $\gamma,\beta$ case is in App. E.7. |
| LN placement | **Post-LN**: $\mathrm{Transformer}(S,j)=\mathrm{LN}(\mathrm{FFN}(\mathrm{LN}(\mathrm{Attention}(S,j))))$ | Eq. (A.6) p.16; Fig. S1 | **[DERIVED gap]** GPT-2 and Llama use **pre-LN**. Llama also uses RMSNorm and SwiGLU. The paper's block order does not match the models whose norms it measures. |
| FFN | $\sigma(\mathrm{LN}(\cdot)M_1+b_1)M_2+b_2$ with $\sigma=\mathrm{GELU}$ | Eq. (A.5) | The quantum Problem 3 (p.19) **drops the biases** $b_1,b_2$: it computes $M_2\,\sigma(M_1\psi)$. |
| Output | $d$-vector $\mathrm{Transformer}(S,j)$ | Eq. (1) p.2; Eq. (A.6) | Next token: a linear map to $d_{token}$, then softmax and sampling (p.16, App. C.7 p.30). |

### 1.2 Classical cost model and the baseline the speedup is quoted against

Table S1 (p.17) lists the cost of each stage:
- $Q,K,V$: $O(Nd^2)$.
- $QK^\top$: $O(N^2d)$.
- softmax·$V$: $O(N^2+N^2d)$.
- LN: $O(d)$.
- FFN: $O(Nd^2)$.

The single-layer, single-token baseline is stated as **$O(Nd^2)$**, "from the matrix multiplication $V=SW_v$" (p.16). The near-quadratic-speedup claim (§II.D p.6) rests on that baseline.

**[DERIVED] Correction to the baseline.** For one token $j$, nobody needs $V=SW_v$ for all rows. Reassociate the products instead:

$$q=S_jW_q\ (2d^2),\quad u_h=W_{k,h}q_h\ (2d^2\text{ total}),\quad s_h=S\,u_h\ (2Nd\text{ per head}),$$
$$p_h=\mathrm{softmax}(s_h)\ (3N),\quad r_h=p_h^\top S\ (2Nd),\quad g=\textstyle\sum_h r_hW_{v,h}W^O_h\ (4d^2),\quad \mathrm{FFN}\ (4dd_{ff}).$$

Total: $4HNd+8d^2+4dd_{ff}+O(NH+d_{ff})=O(HNd+d^2)$ FLOPs, implemented as `classical_flops(...,"single_token_reassoc")`. **App. D.1 (p.34) itself states "The classical run time is $O(Nd+d^2)$"**, which contradicts §II.D. For Scenario 2 ($N=2048$, $d=768$, $H=12$) the reassociated algorithm needs $9.0\times10^7$ FLOPs, against $7.3\times10^9$ for the naive one. That is a factor of 81. Against the correct baseline the claimed $\tilde O(\sqrt N d)$ query count gives at most an $\tilde O(\sqrt N\cdot H)$ advantage, not a quadratic one.

With a KV cache during autoregressive decoding, each new token costs $8d^2+4Nd+4dd_{ff}$ FLOPs per layer.

### 1.3 Hidden semantic change: the attention temperature (Problem 1, p.18)

The paper sets $\alpha_0=\alpha_s^2\alpha_w^2$ "for the quantum case" (p.18; justified on p.23). The block-encoding definition gives $\|QK^\top\|\le\alpha_0$, and Lemma S13 then implies that every row $x$ of $QK^\top/\alpha_0$ satisfies $\|x\|_2\le 1$.

**Proposition 1 [DERIVED].** For every query $j$,
$$\mathrm{TV}\big(\mathrm{softmax}(x),\ \mathrm{Unif}_N\big)\ \le\ \frac{(e-1)\sqrt N}{N-(e-1)\sqrt N}=\frac{e-1}{\sqrt N-(e-1)}.$$

*Proof.* On $[-1,1]$, $|e^{x}-1|\le(e-1)|x|$. So $|Z_j-N|\le(e-1)\|x\|_1\le(e-1)\sqrt N$. Then
$$\sum_k|e^{x_k}/Z_j-1/N|\le \frac{N\sum_k|e^{x_k}-1|+N|Z_j-N|}{NZ_j}\le \frac{2(e-1)\sqrt N}{Z_j}.\ \square$$

Numerically the bound is 0.18 at $N=128$, 0.040 at $N=2048$ and 0.0048 at $N=131072$ (`test_proposition1_attention_is_nearly_uniform` checks it). Under the paper's normalization, therefore, **the quantum self-attention is mean-pooling plus $O(1/\sqrt N)$ corrections**. The advantage-regime assumption $Z_j=\Omega(N)$ (Table S3) is not an empirical finding. It follows automatically from this flattening: $Z_j\in[N/e,\,Ne]$ always.

Reproducing a *pretrained* model requires the true logits $\beta x$ with $\beta=\alpha_0/\sqrt{d_h}$, which is $256$ for Scenario 2. With the paper's own element-wise method (Thm S6 and S8) the LCU normalization becomes $C_f=\sqrt N+e^{\beta/2}-1$, so the amplification cost carries a factor $e^{\beta/2}/\sqrt N$ (see `CostModel(attention="faithful")` and the ledger, row 4).

---

## 2. Input and encoding contract (App. A.3 and B, Def. 1–4)

### 2.1 What is assumed given at $t=0$

Def. 4 (p.18) assumes:
- $N=2^n$ and $d=2^{\log d}$ (zero padding).
- $U_S$, an $(\alpha_s,a_s,\epsilon_s)$-encoding of $S$.
- $U_{W_q},U_{W_k},U_{W_v}$, each an $(\alpha_w,a_w,\epsilon_w)$-encoding.
- $U_{M_1},U_{M_2}$, each an $(\alpha_m,a_m,\epsilon_m)$-encoding.

By convention (App. A.3 p.17), "given a block encoding" includes access to **controlled-$U$, $U^\dagger$ and controlled-$U^\dagger$**.

Our ledger counts every call as one of {U, U†, cU, cU†}. In the construction, **every oracle call ends up controlled**, because each one sits inside an LCU SELECT (Thm S6 $W$, Thm S10 $U_{res}$) or inside Thm S7's controlled pair. See the `U_S` columns of `results/benchmark_tables.md` (b): the U and U† columns read 0, and the cU and cU† columns hold all the calls.

### 2.2 Two encodings, never to be confused

| Encoding | Definition | Error metric | What it stores | Conversions |
|---|---|---|---|---|
| **Block encoding** $(\alpha,a,\epsilon)$ | Def. 1, Eq. (A.7) p.17: $\|A-\alpha(\langle0^a|\otimes I)U(|0^a\rangle\otimes I)\|\le\epsilon$ | spectral norm | a matrix, subnormalized by $\alpha\ge\|A\|$ | product (Lemma S2), LCU (Lemma S1), QSVT (Thm S4), Hadamard product (Thm S5) |
| **State-preparation ("amplitude") encoding** $(\alpha,a,\epsilon)$ | Def. 2, Eq. (A.8) p.17: $\||\psi\rangle-\alpha(\langle0^a|\otimes I)U|0\rangle\|_\infty\le\epsilon$ | **$L_\infty$**. The paper changed this from Ref. [48]'s $L_2$ | a normalized vector; the good branch has amplitude $1/\alpha$ | state to diagonal block encoding: Thm S7 (p.22; $O(1)$ calls to cU and cU†). Matrix column to state: Remark S1 (p.22). AA with $O(\alpha)$ rounds: p.17. |

### 2.3 Every subnormalization factor in the pipeline

| Factor | Value | Source |
|---|---|---|
| $\alpha_s$ (QRAM + data structure) | $\|S\|_F$ | App. A.3 p.17; Lemma S11 p.38 (or $\mu_q(S)$) |
| $\alpha_s$, regime | $O(\sqrt N)$ from unit-norm tokens; Fig. 2 / S2–S4 | Table S3 p.35 |
| $\alpha_s$ without QRAM | $\sqrt{N s_r}\,\max|S_{ij}|=O(\sqrt N)$ for $k$-sparse embeddings | Lemma S10 p.38, App. D.3 p.36 |
| $\alpha_w$ (QRAM) | $\|W\|_F$. Regime: $O(\sqrt d)$ raw, $O(1)$ if Frobenius-normalized and retrained | p.5, Table S3 |
| $\alpha_w$ without QRAM (dense) | $d\cdot\max|W_{ij}|=O(d)$ | Lemma S9 p.38; App. D.3 p.36 |
| $\alpha_m$ | $O(1)$ (normalized) | p.4, Table S3 |
| $\alpha_0$ ($QK^\top$) | $\alpha_s^2\alpha_w^2$ | Lemma S2; Thm S9 proof p.24 |
| $\alpha_v$ ($V$) | $\alpha_s\alpha_w$ | Thm S9 proof p.24 |
| $C_f$ (element-wise exp) | $\sqrt N+\sum_{j\ge1}|c_j|$, with $c_j=1/(2^jj!)$ for $e^{x/2}$ | Thm S8 proof p.23. **[Typo]** The paper writes $\sum 1/j!$. |
| softmax state, before AA | $O(\sqrt{N/Z_j})$; exactly $C_f/\sqrt{Z_j}$ **[DERIVED]** | Thm S8 proof p.24 |
| $\alpha_g$ (attention row) | $\alpha_s\alpha_w$ in Thm S9 (p.24); but $\alpha_s\alpha_w\sqrt N$ in the text after Cor. S1 (p.25) | **[INTERNAL INCONSISTENCY]** We use $\alpha_s\alpha_w$, which matches the final count in Thm S12. |
| $\alpha_{LN1}$ | $O(\sqrt d(\alpha_g+\alpha_s)/\varsigma)$; exactly $(\sqrt d+1)(\alpha_g+\alpha_s)/\varsigma$ **[DERIVED]**, verified in `test_layernorm_subnormalisation_formula` | Thm S10 p.25 |
| $\alpha_B$ (FFN output) | $2\alpha\,\alpha_m^2$ | Thm S11 p.27; Thm S12 proof p.28 |
| $\alpha_{out}$ | $O((\sqrt d+1)\alpha\alpha_m^2/\varsigma')$; exactly $(\sqrt d+1)(2\alpha\alpha_m^2+\alpha)/\varsigma'$ **[DERIVED]** | Thm S12 proof p.29 |

Empirical $\|W\|_F$ implied by Table S2 (p.33). We use $\|W\|_F\approx\sqrt{d(\mu^2+\sigma^2)}$ from the mean and variance of the column $L_2$ norms:

| Model | $d$ | $\|W_{q,k,v}\|_F$ |
|---|---|---|
| GPT-2 | 768 | **108** |
| GPT-2-medium | 1024 | 115 |
| GPT-2-large | 1280 | 65 |
| GPT-2-xl | 1600 | 67 |
| TinyLlama | 2048 | 37 |
| Llama2-7b | 4096 | 88 |
| Mistral-7b | 4096 | 11 |

So $\alpha_w=O(1)$ is **not** a property of existing LLMs. It requires training a Frobenius-normalized model. Table II (p.6) shows such a model loses 1.4 pp of accuracy (single layer, genomics task). Nobody has shown that it can match a pretrained LLM at language modelling.

### 2.4 Costs the paper assumes free (Track A) but which we charge in Track B

| # | Item | Paper statement | Our treatment |
|---|---|---|---|
| F1 | QRAM + quantum data structure for $S$ ($Nd$ words), $W_{q,k,v}$ ($3d^2$), $M_{1,2}$ ($2dd_{ff}$) | "With the QRAM assumption, the input block encodings can be implemented in $O(\mathrm{polylog}\,N)$ time" (§II.D p.6) | **[ASSUMED ORACLE / UNRESOLVED COST]** Track A0: free. A1: lookups free, rotations charged. B: select-swap QROM charged. |
| F2 | Classical build of the data-structure trees, $O(Nd)$ | implicit | Classical preprocessing, reported separately |
| F3 | Precision $b$ of stored words | not stated | **[UNSPECIFIED IN PAPER]** $b=\lceil\log_2(1/\epsilon_{block})\rceil$ = 125–152 bits for Scenario 2 |
| F4 | Controlled and adjoint oracles | App. A.3 p.17 | Counted separately |
| F5 | LCU coefficient preparations $P_L,P_R$ | "depth $O(\ell)$" (Thm S6 p.21) | Counted: $2^m-1$ rotations each |
| F6 | QSVT phase angles | classical $\mathrm{poly}(\ell,\log1/\delta)$ (Thm S4) | Classical preprocessing |
| F7 | AA with *known* amplitude | "$O(\alpha)$ times of amplitude amplification [74]" (p.17) | Amplitudes depend on the data ($Z_j,\varsigma,\varsigma'$). Our conservative track uses fixed-point AA. |
| F8 | Index preparation $U_j:|0\rangle\to|j\rangle$ | p.22–23 | $n$ X gates |
| F9 | Biases $b_1,b_2$; LN $\gamma,\beta$; $W^O$; multi-head; positional encodings; token-embedding lookup | dropped or simplified | Flagged. $W^O$ and multi-head are available as an LCU option (`multihead="lcu"`). |
| F10 | Tomography repetitions and classical unembedding | App. C.7 | Charged in the readout columns |

---

## 3. Output contract and the classical-extraction gap (App. B, C.6, C.7)

### 3.1 What the core theorem returns

**Thm S12 (p.28)** returns a $(1,\,O(\ell(n+a_s+a_w)+a_M),\,\epsilon)$-**state-encoding** of $|\mathrm{Transformer}(S,j)\rangle$. In words: a unitary that prepares the *normalized* output state with $L_\infty$ error $\epsilon$. The factor 1 means the final amplitude amplification is already included, so success probability is $\approx 1$. Before that final AA the good branch has amplitude $1/\alpha_{out}$. Because the paper takes $\gamma=1/\sqrt d$, the classical LN output is itself a unit vector, so this one step loses no norm information. (Problem 3's FFN output, $C$ in Eq. (B.3), does lose norm information.)

Thm S12 requires $\epsilon_s,\epsilon_w,\epsilon_m=O\!\big(\epsilon^8d^{-4}\alpha_m^{-14}\alpha_s^{-6}\alpha_w^{-6}\varsigma^2\varsigma'^8\sqrt{Z_j/N}\big)$ (Eq. (C.33)). This **eighth-power error law** forces:
- $\log_{10}\epsilon_{block}=-24$ to $-40$ for Scenario 1;
- $\log_{10}\epsilon_{block}=-37.5$ to $-45.5$ for Scenario 2.

So every stored word and every rotation needs **≈125–152 bits** of precision.

### 3.2 Getting a classical answer out (App. C.7, Thm S14 p.30)

Thm S14 (L∞ tomography, Kerenidis–Landman–Prakash [37]) returns a unit $\psi'$ with $\|\psi'-\psi\|_\infty\le\delta$, with probability $1-1/\mathrm{poly}(d)$. It uses **$O(\log d/\delta^2)$ calls to controlled-$U$**. With the explicit constant of [37] **[EXTERNAL]**, $N_{tomo}=36\ln d/\delta^2$.

**[DERIVED] Scale gotcha.** The output is a unit vector in $\mathbb R^d$, so its typical entries are $1/\sqrt d$ (0.036 for $d=768$). The paper argues that a constant $\delta$, analogous to int8 quantization, is enough. But any $\delta\ge\max_k|\psi_k|$ is met by the all-zeros estimate. A meaningful readout needs a *relative* precision $r$, that is $\delta=r/\sqrt d$, which gives
$$N_{tomo}=\frac{36\,d\ln d}{r^2}\quad(=1.8\times10^7\text{ for }d=768,\ r=0.1).$$
This multiplies the per-token cost by $\Theta(d\log d)$, the same order as $L_2$ tomography ($\tilde O(d/\epsilon^2)$). The headline $\tilde O(\sqrt N d)$ then becomes $\tilde O(\sqrt N d^2/r^2)$ per classical output vector.

Options for next-token prediction:

| Route | Cost | Problem |
|---|---|---|
| (i) Tomography, then classical unembedding $O(d\cdot d_{token})$ | $N_{tomo}\times$ state cost $+\,2dV$ FLOPs | The $d\log d/r^2$ factor above |
| (ii) Prepare $\sqrt{\mathrm{softmax}(W_Ux)}$ over the vocabulary and **measure once** to sample the next token **[DERIVED]** | one more softmax block with $\alpha_U=\|W_U\|_F\cdot\alpha_{\psi}$ | No tomography, but it inherits Proposition 1. At the paper's temperature the sampled distribution is within $O(1/\sqrt V)$ of uniform over the vocabulary. At the true temperature the $e^{\beta/2}$ penalty applies. |
| (iii) Amplitude-estimate individual logits | $O(\alpha/\epsilon)$ per logit, so $V$ logits cost $O(V\alpha/\epsilon)$ | $V=50{,}257$ (GPT-2) |

### 3.3 Why $L$ layers cost far more than $L\times$ (single layer)

Self-attention in layer $\ell+1$ needs $K^{(\ell+1)}=S^{(\ell+1)}W_k$ and $V^{(\ell+1)}$ for **all $N$ rows**. A single-token circuit for layer $\ell+1$ therefore needs a block encoding of the whole $S^{(\ell+1)}$, not just one row.

**(a) Measure and reload (the paper's choice, Methods IV.E pp.7–8; C.7 p.30).**
- For layers $1..L-1$, run the single-token circuit for every $j\in[N]$, tomograph each run, and reload the $Nd$ entries into QRAM.
- Prefill cost: $T_{pre}=(L-1)\,N\,C_{tok}+C_{tok}$, where $C_{tok}=T_{state}\cdot N_{tomo}$.
- The paper quotes $\tilde O(LN^{3/2}d)$, treating $N_{tomo}=O(\log d)$. With relative readout (§3.2) this becomes $\tilde O(LN^{3/2}d^2/r^2)$, against classical $O(L(N^2d+Nd^2))$. Leading-order break-even needs $\sqrt N\gtrsim d/r^2\cdot\mathrm{polylog}$, before counting any constants.
- **Error propagation [DERIVED].** Reloaded rows carry $L_\infty$ error $\delta$, so $\|\Delta S^{(\ell+1)}\|\le\|\Delta S^{(\ell+1)}\|_F\le\sqrt{Nd}\,\delta$. A rigorous use of Thm S12 for the next layer then needs $\delta\le\epsilon_{block}/\sqrt{Nd}$, so $N_{tomo}\sim Nd\ln d/\epsilon_{block}^2\gtrsim10^{80}$. The paper's argument (C.7) is heuristic: it assumes the network tolerates int8-like noise. No layer-to-layer Lipschitz constant is given **[UNSPECIFIED IN PAPER]**. If per-layer errors add with Lipschitz constant 1, then $\delta\to\delta/L$ and $N_{tomo}\to L^2N_{tomo}$.
- **Autoregressive decoding [DERIVED].** With the masked attention of Cor. S1, row $j$ of every layer depends only on rows $\le j$. The read-out rows can therefore be kept classically (the quantum analogue of a KV cache). Each new token then costs $L\cdot C_{tok}$, plus $L\cdot d$ word writes into the data structure. The cache must be classical: no-cloning forbids reusing prepared quantum states.

**(b) Coherent composition (no measurement) [DERIVED].**
- Let $U_{row}^{(\ell)}$ be the amplified layer-$\ell$ circuit with the index $j$ held in a register. Use it as $U_R$ in a Gram or Kerenidis–Prakash construction (Lemma S11/S12), with $U_L=H^{\otimes n}$. This gives a block encoding of $S^{(\ell+1)}$ with $\alpha_s^{(\ell+1)}=\sqrt N$, because the LN output rows are exactly unit-norm. One call to $U_{S^{(\ell+1)}}$ costs one call to $U_{row}^{(\ell)}$.
- The amplitude now varies with $j$ (through $Z_j,\varsigma_j,\varsigma'_j$), so a uniform AA must be fixed-point.
- *Query blow-up:* layer $\ell+1$ calls $U_{S^{(\ell+1)}}$ $Q_S$ times, so layer-1 oracles are called $\prod_\ell Q^{(\ell)}\approx Q^L$ times. Equivalently, without amplification the good-branch amplitude decays as $\prod_\ell\alpha_{out}^{(\ell)-1}$, so AA costs $\prod_\ell\alpha_{out}^{(\ell)}$. Scenario 2 gives $10^{141}$ oracle calls for $L=12$ ($10^{146}$ at $\epsilon=10^{-3}$).
- *Precision blow-up:* the layer-$\ell$ output error must satisfy $\sqrt{Nd}\,\epsilon_\ell\le\epsilon^{(\ell+1)}_{block}$, and $\epsilon_{block}=c\,\epsilon^8(\cdots)$. Iterating gives $\log(1/\epsilon^{(1)}_{block})\approx 8^L\log(1/\epsilon)$. For $L=12$ that is $\approx10^{12}$ bits, and since polynomial degrees and QSVT lengths scale with $\log(1/\epsilon_{block})$, each layer's $Q$ grows too.
- The paper's remark that the coherent version "will scale exponentially with $k$" (Methods IV.E p.8) is confirmed and made quantitative (`multilayer()` in `src/estimator.py`).

**Bottom line for the I/O contract.** The paper's single-layer theorem delivers a *quantum state* for *one token* of a *post-LN, bias-free, single-head, near-uniform-attention* layer, given *free, 150-bit-precision QRAM oracles*. Turning it into next-token prediction for a pretrained $L$-layer LLM adds four things: (i) a factor of $\Theta(d\log d/r^2)$ for readout, (ii) a factor of $N$ per non-final layer for measure-and-reload, (iii) an exponential penalty either in $\beta$ (faithful temperature) or in $L$ (coherent stacking), and (iv) the explicit cost of loading data (Track B).

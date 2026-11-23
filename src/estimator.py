"""
estimator.py — Logical-level resource estimator for the single-layer quantum transformer of

    N. Guo, Z. Yu, M. Choi, Y. Han, A. Agrawal, K. Nakaji, A. Aspuru-Guzik, P. Rebentrost,
    "Quantum Transformer: Accelerating model inference via quantum linear algebra",
    arXiv:2402.16714v3 [quant-ph], dated 29/30 Oct 2025 (earlier title:
    "Quantum linear algebra is all you need for Transformer architectures").

Every formula is tagged with one of
    [PAPER <ref>]      taken from the paper (Theorem/Lemma/Eq./page given),
    [DERIVED]          our derivation from the paper's construction (constants made explicit),
    [EXTERNAL <ref>]   constant imported from another source (verify before publication),
    [ASSUMED ORACLE]   unit treated as a black box; counted by calls, not gates,
    [UNSPECIFIED]      the paper leaves this free; we expose a knob with a conservative default.

Design
------
The circuit is built as a tree of `Sub` nodes.  Each node owns
  * "glue" elementary-gate counts (Toffoli, arbitrary rotations, CNOT, Hadamard),
  * calls to child nodes with explicit multiplicities for U and U^dagger, a `controlled` flag
    and a `parallel` flag (copies acting on disjoint registers, e.g. Hadamard-product copies).
`totals()` walks the tree once (memoised) and returns
  * oracle calls split into {U, Udg, cU, cUdg} per oracle (U_S, U_Wq, U_Wk, U_Wv, U_M1, U_M2, U_WO),
  * glue gate totals and Toffoli/oracle *depth* (sequential layers; parallel copies counted once).
Oracle costs (Track A0/A1/B) are applied afterwards so the same tree serves all tracks.

Pure-python (math only); numpy is used only in tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict, replace
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

LN2 = math.log(2.0)
ORACLES = ("U_S", "U_Wq", "U_Wk", "U_Wv", "U_WO", "U_M1", "U_M2")


def log2c(x: float) -> int:
    """ceil(log2(x)) for x >= 1 (returns 0 for x <= 1)."""
    return 0 if x <= 1 else int(math.ceil(math.log2(x) - 1e-12))


# =====================================================================================
# 1. Parameters
# =====================================================================================
@dataclass
class Model:
    """Classical architecture (Appendix A.2, Eqs. (A.1)-(A.6); Table S1)."""
    N: int = 2048          # sequence length (Def. 4 pads to 2^n)
    d: int = 768           # model / embedding dimension (padded to 2^{log d})
    H: int = 12            # attention heads (paper: single head, multi-head only sketched, App. A.2)
    d_ff: Optional[int] = None   # FFN inner dim; paper: "In most practical cases d_ff = 4d" (A.5)
    L: int = 12            # layers (for multilayer / LLM extension)
    vocab: int = 50257     # d_token, unembedding size for next-token prediction (App. C.7)

    def __post_init__(self):
        if self.d_ff is None:
            self.d_ff = 4 * self.d

    @property
    def d_h(self) -> int:
        return max(1, self.d // self.H)

    @property
    def n_sys(self) -> int:
        """System register width. [DERIVED] Def. 4 pads N, d to powers of two; S (N x d),
        QK^T (N x N) and M1 (d_ff x d) are all embedded in one 2^n_sys register."""
        return log2c(max(self.N, self.d, self.d_ff))

    @property
    def log_d(self) -> int:
        return log2c(self.d)


@dataclass
class Norms:
    """Encoding (subnormalisation) factors and data-dependent quantities.

    Defaults = the paper's advantage regime, Table S3 (p.35):
        alpha_s = O(sqrt N), alpha_w = alpha_m = O(1), Z_j = Omega(N), varsigma, varsigma' = Omega(1).
    With QRAM + data structure the factor is the Frobenius norm (App. A.3 p.17; Lemma S11).
    """
    row_norm: float = 1.0        # typical token-row L2 norm  => alpha_s = row_norm*sqrt(N) (Fig.2, Fig.S4)
    alpha_s: Optional[float] = None
    alpha_w: float = 1.0         # ||W_{q,k,v}||_F (normalised models, Table II/S4) — GPT-2 raw: ~3.70*sqrt(d)
    alpha_m: float = 1.0         # ||M_1||_F, ||M_2||_F
    alpha_o: float = 1.0         # ||W_O||_F (multi-head output projection; not in paper)
    varsigma: float = 1.0        # ||G_j + S_j - mean||_2 (Thm S10)
    varsigma2: float = 1.0       # ||phi + psi - mean||_2 (Thm S12 proof)
    zj_over_n: float = 1.0       # Z_j / N ; provably in [1/e, e] for the paper's alpha_0 (our Prop. 1)

    def resolve(self, m: Model) -> "Norms":
        if self.alpha_s is None:
            return replace(self, alpha_s=self.row_norm * math.sqrt(m.N))
        return self


@dataclass
class Precision:
    eps: float = 1e-3            # target L_inf error of the final state (Thm S12 / Def. 2)
    eps_relative: bool = False   # if True, eps is relative to the typical entry size 1/sqrt(d)
    eps_tomo: float = 1e-2       # L_inf readout precision (Thm S14)
    tomo_relative: bool = True   # [DERIVED] entries of the unit output vector are ~1/sqrt(d) (gotcha #3)
    c_block: float = 1.0         # [UNSPECIFIED] hidden constant in eps_block of Thm S12
    c_tomo: float = 36.0         # [EXTERNAL Kerenidis-Landman-Prakash ICLR'20, ell_inf tomography N=36 ln d/delta^2]
    delta_fail: float = 1.0      # [DERIVED] multiplier on the per-stage fixed-point AA failure amplitude:
                                 #   inner AAs (softmax, LN1): delta = delta_fail*sqrt(eps_block)  (the stage error
                                 #   level in Thm S12 proof p.29 is O(sqrt(eps_block))); final AA: delta_fail*eps


@dataclass
class CostModel:
    track: str = "A0"            # "A0": oracle free | "A1": QRAM lookups free, KP rotations charged | "B": explicit QROM
    bits: Optional[int] = None   # data precision bits b; None => ceil(log2(1/eps_block)) [DERIVED]
    qrom: str = "selectswap"     # "unary" (Babbush+18) or "selectswap" (Low-Kliuchnikov-Schaeffer'18; Berry+19)
    t_per_toffoli: int = 4       # [EXTERNAL Gidney'18 temporary-AND: 4T/AND, measurement uncompute]
    rot_a: float = 3.0           # [EXTERNAL Ross-Selinger'16] T(rot) ~ rot_a*log2(1/eps_rot) + rot_b
    rot_b: float = 10.0
    schedule: str = "A"          # "A": amplify LN1 state before FFN (reproduces Thm S12 count) | "B": literal S11
    aa_mode: str = "fixed_point" # "exact" (amplitude known) | "fixed_point" (Yoder-Low-Chuang'14)
    attention: str = "paper"     # "paper": alpha_0 = alpha_s^2 alpha_w^2 (Problem 1) | "faithful": 1/sqrt(d_h)
    multihead: str = "paper"     # "paper": single head on concatenated W (Fig. S5 note) | "lcu": LCU over H heads
    erf_degree: str = "sv"       # "sv": Sachdeva-Vishnoi constructive bound | "paper": c*k*ln(1/eps) (Lemma S5)
    t_rate_hz: float = 1e6       # logical T gates / s (optimistic, many factories)
    flops_rate: float = 1e14     # classical sustained FLOP/s (one modern GPU, fp16, ~30% util.)


# =====================================================================================
# 2. Polynomial degrees and amplitude-amplification round counts
# =====================================================================================
def exp_taylor_degree(scale: float, delta: float) -> int:
    """[DERIVED from PAPER Lemma S17 p.42 & Thm S8 p.23] minimal k such that the Taylor tail of
    e^{scale*x} on [-1,1] is <= delta:  sum_{j>k} scale^j / j! <= delta."""
    if delta <= 0:
        raise ValueError("delta must be > 0")
    log_delta = math.log(delta)
    k = 0
    while True:
        # tail bound: term_{k+1} * 1/(1 - scale/(k+2))
        j = k + 1
        log_term = j * math.log(scale) - math.lgamma(j + 1)
        ratio = scale / (j + 1)
        if ratio < 1 and log_term - math.log(1 - ratio) <= log_delta:
            return max(1, k)
        k += 1
        if k > 10**7:
            raise RuntimeError("degree overflow")


def erf_degree(k: float, eps: float, mode: str = "sv", c: float = 1.0) -> int:
    """Degree of a polynomial p with |p(x) - erf(k x)| <= eps on [-1,1].

    mode="paper": [PAPER Lemma S5 p.27, citing Low's thesis] O(k log(1/eps)) with constant c.
    mode="sv":   [EXTERNAL Sachdeva-Vishnoi 2014, Thm 4.1] e^{-y} on [0,b] has an approximant of degree
                 ceil(sqrt(2 max(b, ln(1/del)) ln(4/del))). Put y=k^2 t^2 (b=k^2) -> even poly of degree
                 2*that in t; integrate (2/sqrt(pi)) int_0^{kx} -> degree +1, error * 2k/sqrt(pi),
                 so del = eps*sqrt(pi)/(2k).  Constructive and rigorous (validated numerically in tests).
    """
    if k <= 0:
        return 1
    if mode == "paper":
        return max(1, int(math.ceil(c * k * math.log(1.0 / eps))))
    dl = eps * math.sqrt(math.pi) / (2.0 * k)
    dl = min(dl, 0.5)
    inner = math.ceil(math.sqrt(2.0 * max(k * k, math.log(1.0 / dl)) * math.log(4.0 / dl)))
    return 2 * int(inner) + 1


def aa_rounds(a_min: float, delta: float, mode: str) -> int:
    """Number R of amplitude-amplification iterations; the circuit uses U (R+1)x and U^dagger Rx.
    mode="exact":       [PAPER cites Brassard-Hoyer-Mosca-Tapp [74]] R = floor(pi/(4 asin a)).
                        Requires the success amplitude a to be known exactly (it is data dependent:
                        Z_j, varsigma, ||G_j+S_j|| are unknown) -> optimistic.
    mode="fixed_point": [EXTERNAL Yoder-Low-Chuang PRL 113, 210501 (2014)] L = 2R+1 >= ln(2/delta)/a
                        guarantees success prob >= 1-delta^2 for every a >= a_min.
    """
    a_min = min(max(a_min, 1e-300), 1.0)
    if a_min >= 1.0:
        return 0
    if mode == "exact":
        theta = math.asin(a_min)
        return max(0, int(math.floor(math.pi / (4 * theta))))
    L = math.ceil(math.log(2.0 / delta) / a_min)
    if L % 2 == 0:
        L += 1
    return (L - 1) // 2


# =====================================================================================
# 3. Error budget  (Thm S12, Eq. (C.33), p.29)
# =====================================================================================
def eps_block(m: Model, nm: Norms, pr: Precision) -> float:
    """[PAPER Thm S12 p.28 / Eq. (C.33) p.29]
        eps_s, eps_w, eps_m = O( eps^8 d^-4 alpha_m^-14 alpha_s^-6 alpha_w^-6 varsigma^2 varsigma'^8 sqrt(Z_j/N) ).
    Hidden constant -> pr.c_block [UNSPECIFIED]. Returned in linear scale (may underflow to ~1e-300;
    use log_eps_block for logs)."""
    return math.exp(log_eps_block(m, nm, pr))


def eps_target(m: Model, pr: Precision) -> float:
    return pr.eps / math.sqrt(m.d) if pr.eps_relative else pr.eps


def log_eps_block(m: Model, nm: Norms, pr: Precision) -> float:
    nm = nm.resolve(m)
    e = eps_target(m, pr)
    return (math.log(pr.c_block) + 8 * math.log(e) - 4 * math.log(m.d) - 14 * math.log(nm.alpha_m)
            - 6 * math.log(nm.alpha_s) - 6 * math.log(nm.alpha_w) + 2 * math.log(nm.varsigma)
            + 8 * math.log(nm.varsigma2) + 0.5 * math.log(nm.zj_over_n))


# =====================================================================================
# 4. Circuit tree engine
# =====================================================================================
@dataclass
class Glue:
    toffoli: float = 0.0
    rot: float = 0.0
    cnot: float = 0.0
    had: float = 0.0
    toffoli_depth: float = 0.0   # sequential Toffoli layers contributed by this node's own glue

    def __add__(self, o: "Glue") -> "Glue":
        return Glue(self.toffoli + o.toffoli, self.rot + o.rot, self.cnot + o.cnot, self.had + o.had,
                    self.toffoli_depth + o.toffoli_depth)

    def scale(self, k: float) -> "Glue":
        return Glue(self.toffoli * k, self.rot * k, self.cnot * k, self.had * k, self.toffoli_depth * k)

    def controlled(self) -> "Glue":
        """[DERIVED] cost of adding one control to every glue gate: CNOT->Toffoli, rotation->2 rot + 2 CNOT,
        Toffoli->Toffoli+1 AND, Hadamard -> controlled-H (~1 Toffoli-equivalent, conservative)."""
        return Glue(toffoli=2 * self.toffoli + self.cnot + self.had,
                    rot=2 * self.rot, cnot=2 * self.rot,
                    had=0.0, toffoli_depth=2 * self.toffoli_depth + self.cnot + self.had)


@dataclass
class Call:
    sub: "Sub"
    fwd: float = 0.0
    inv: float = 0.0
    ctrl: bool = False
    parallel: bool = False


@dataclass(eq=False)
class Sub:
    name: str
    glue: Glue = field(default_factory=Glue)
    calls: List[Call] = field(default_factory=list)
    oracle: bool = False
    note: str = ""

    def __hash__(self):
        return id(self)


@dataclass
class Totals:
    oracle: Dict[str, List[float]] = field(default_factory=lambda: {o: [0.0, 0.0, 0.0, 0.0] for o in ORACLES})
    glue: Glue = field(default_factory=Glue)
    oracle_depth: Dict[str, float] = field(default_factory=lambda: {o: 0.0 for o in ORACLES})

    def add(self, o: "Totals", k: float = 1.0, depth_k: float = 1.0):
        for name in ORACLES:
            for i in range(4):
                self.oracle[name][i] += k * o.oracle[name][i]
            self.oracle_depth[name] += depth_k * o.oracle_depth[name]
        self.glue = self.glue + Glue(o.glue.toffoli * k, o.glue.rot * k, o.glue.cnot * k, o.glue.had * k,
                                     o.glue.toffoli_depth * depth_k)

    def calls(self, name: str) -> float:
        return sum(self.oracle[name])

    def total_calls(self) -> float:
        return sum(self.calls(n) for n in ORACLES)


def totals(sub: Sub) -> Totals:
    memo: Dict[Tuple[int, bool, bool], Totals] = {}

    def rec(s: Sub, inv: bool, ctrl: bool) -> Totals:
        key = (id(s), inv, ctrl)
        if key in memo:
            return memo[key]
        t = Totals()
        if s.oracle:
            idx = (2 if ctrl else 0) + (1 if inv else 0)
            t.oracle[s.name][idx] = 1.0
            t.oracle_depth[s.name] = 1.0
            memo[key] = t
            return t
        g = s.glue.controlled() if ctrl else s.glue
        t.glue = Glue(g.toffoli, g.rot, g.cnot, g.had, g.toffoli_depth)
        for c in s.calls:
            for k, is_inv in ((c.fwd, False), (c.inv, True)):
                if k == 0:
                    continue
                child = rec(c.sub, inv ^ is_inv, ctrl or c.ctrl)
                t.add(child, k, 1.0 if c.parallel else k)
        memo[key] = t
        return t

    return rec(sub, False, False)


def reflection_depth(k: int) -> float:
    """[DERIVED] AND-tree of depth ceil(log2 k) computes the k-qubit zero test."""
    return float(log2c(max(k, 1)))


def reflection_toffolis(k: int) -> float:
    """[EXTERNAL Gidney'18] reflection about |0^k>: (k-1) temporary-AND Toffolis, uncompute by measurement."""
    return max(0, k - 1)


def lcu_prep_glue(m_qubits: int, complex_phases: bool = False) -> Glue:
    """[PAPER Thm S3 p.17 cites Sun et al. [58]] arbitrary 2^m-amplitude state prep; we use the explicit
    Mottonen/Shende-Bullock-Markov count: 2^m - 1 rotations, 2^m - 2 CNOTs (x2 if complex phases)."""
    r = (2 ** m_qubits) - 1
    c = max(0, (2 ** m_qubits) - 2)
    f = 2 if complex_phases else 1
    return Glue(rot=f * r, cnot=f * c)


# =====================================================================================
# 5. Build the single-layer, single-token circuit (Thms S8-S12)
# =====================================================================================
@dataclass
class Breakdown:
    """All intermediate symbolic quantities for one configuration."""
    params: dict
    log_eps_block: float
    eps_block: float
    bits: int
    ell_exp: int
    ell_erf: int
    k_erf: float
    beta: float
    C_f: float
    a_att: float
    R_att: int
    alpha_g: float
    alpha_LN1: float
    R_LN1: int
    alpha_in: float
    alpha_B: float
    alpha_out: float
    R_out: int
    anc: Dict[str, int]
    tree_root: Sub
    tot: Totals
    n_tomo: int
    tomo_eps_abs: float


def build_single_token(m: Model, nm: Norms, pr: Precision, cm: CostModel) -> Breakdown:
    nm = nm.resolve(m)
    n = m.n_sys
    lg_eb = log_eps_block(m, nm, pr)
    eb = math.exp(lg_eb)
    bits = cm.bits if cm.bits else int(math.ceil(-lg_eb / LN2))  # [DERIVED] data precision to reach eps_block

    # ---------- oracles [ASSUMED ORACLE] (Def. 4 p.18) ----------
    O = {o: Sub(o, oracle=True) for o in ORACLES}

    # ---------- softmax polynomial (Thm S8 p.23; Lemma S17 p.42) ----------
    # Frobenius-to-entry bound in Thm S8 proof: ||.|| <= N*delta -> delta = eps_block/N  [PAPER p.24]
    delta_poly = max(eb / m.N, 1e-320)
    if cm.attention == "paper":
        beta = 1.0                                   # logits are x = (QK^T)_{jk}/alpha_0, alpha_0 = alpha_s^2 alpha_w^2
        ell = exp_taylor_degree(0.5, delta_poly)     # f(x) = e^{x/2}
        coeff_sum = math.exp(0.5) - 1.0              # sum_{j>=1} (1/2)^j/j!
        c0 = 1.0
        C_f = math.sqrt(m.N) * c0 + coeff_sum        # [PAPER Thm S8 proof p.23: C_f = sqrt(N) + sum 1/j!] (typo: 1/(2^j j!))
        a_att = math.sqrt(nm.zj_over_n * m.N) / C_f
        a_att_min = math.sqrt(m.N / math.e) / C_f    # [DERIVED] Z_j >= N/e since |x| <= 1 (Prop. 1)
    else:
        # [DERIVED] faithful temperature (reproduce a PRETRAINED model, logits q.k/sqrt(d_h)):
        # true logits = beta * x with x = (QK^T)_{jk}/alpha_0 and beta = alpha_0/sqrt(d_h).
        # The paper's own method (Thm S6 + S8: LCU over Hadamard powers) then needs f(x) = e^{beta x/2},
        # coefficients c_j = (beta/2)^j/j!, so C_f = sqrt(N) + e^{beta/2} - 1 and the success amplitude is
        # sqrt(Z_j)/C_f ~ sqrt(N) e^{-beta/2}: an exponential penalty.  Shifting the expansion point only
        # moves e^{beta/2} into c_0 (same C_f up to sqrt(N)).
        alpha0 = (nm.alpha_s ** 2) * (nm.alpha_w ** 2)
        beta = alpha0 / math.sqrt(m.d_h)
        if beta / 2 > 650:
            raise OverflowError(f"faithful mode: beta={beta:.3g}; e^(beta/2) overflows float — cost is astronomically large")
        ell = exp_taylor_degree(beta / 2.0, delta_poly)
        c0 = 1.0
        C_f = math.sqrt(m.N) + math.exp(beta / 2.0) - 1.0
        a_att = min(1.0, math.sqrt(nm.zj_over_n * m.N) / C_f)
        a_att_min = min(1.0, math.sqrt(m.N * math.exp(-1.0)) / C_f)
    a_amp = a_att if cm.aa_mode == "exact" else a_att_min
    delta_in = max(pr.delta_fail * math.sqrt(eb), 1e-300)
    R_att = aa_rounds(a_amp, delta_in, cm.aa_mode)

    # ---------- QK^T block encoding: Lemma S2 (p.18), Thm S9 proof (p.24) ----------
    # (S W_q)(S W_k)^T = U_S U_Wq U_Wk^dag U_S^dag ; factor alpha_0 = alpha_s^2 alpha_w^2
    qkt = Sub("QK^T", calls=[Call(O["U_S"], fwd=1, inv=1), Call(O["U_Wq"], fwd=1), Call(O["U_Wk"], inv=1)])

    # ---------- Hadamard powers A^{o 2^i}: Thm S5 (p.20), iterated (p.21) ----------
    mpow = int(math.floor(math.log2(ell)))
    hp = [qkt]
    for i in range(1, mpow + 1):
        hp.append(Sub(f"(A/a)^o{2**i}", glue=Glue(cnot=2 * n, toffoli_depth=0),
                      calls=[Call(hp[-1], fwd=2, parallel=True)],
                      note="P = n CNOTs before and after (C.4)"))
    # ---------- SELECT W of the LCU (Thm S6 proof p.21, 'Lemma 8 of [39]' trick) ----------
    m_lcu = log2c(ell + 1)
    ones_row = Glue(toffoli=2 * reflection_toffolis(n), had=4 * n, cnot=2 * n,
                    toffoli_depth=2 * reflection_depth(n))   # (C.11)
    W = Sub("W(select)", glue=ones_row, calls=[Call(h, fwd=1, ctrl=True) for h in hp])
    prep = lcu_prep_glue(m_lcu)
    Uf = Sub("U_f(exp)", glue=prep + prep, calls=[Call(W, fwd=1)])

    # ---------- ancilla counts (paper-literal) ----------
    a_S = n + 2                 # [PAPER Lemma S11 p.38] (||A||_F, n+2, eps)
    a_W = n + 2                 # W embedded in the same 2^n register [DERIVED]
    a_M = n + 2
    a0 = 2 * a_S + 2 * a_W      # [PAPER Thm S9 proof p.24] a_0 = 2a_s + 2a_w
    b_f = ell * a0 + (ell - 1) * n + 2 * log2c(ell + 1)      # [PAPER Thm S6 p.21]
    a_soft = 2 * n + 3 * b_f + 2                             # [PAPER Thm S9 proof p.24]
    a_p = 2 * a_soft + n                                     # [PAPER Thm S5 p.20] a+b+n
    a_g = a_p + a_S + a_W                                    # [PAPER Lemma S2 p.18] a+b
    a_LN1 = 2 * a_g + n + 4                                  # [PAPER Thm S10 p.25]

    # ---------- softmax state with AA (Thm S8 p.23) ----------
    refl = Glue(toffoli=reflection_toffolis(b_f) + reflection_toffolis(b_f + n),
                toffoli_depth=reflection_depth(b_f) + reflection_depth(b_f + n),
                rot=2 if cm.aa_mode == "fixed_point" else 0, cnot=n)
    soft = Sub("softmax-state", glue=refl.scale(R_att) + Glue(cnot=0, had=0),
               calls=[Call(Uf, fwd=R_att, inv=R_att + 1)],
               note="A = U_f^dag (I (x) U_j); AA: A (S_0 A^dag S_good)^R")
    soft_sq = Sub("softmax-row (Hadamard square)", glue=Glue(cnot=2 * n),
                  calls=[Call(soft, fwd=2, parallel=True)])

    # ---------- attention output G_j (Thm S9 p.24) ----------
    if cm.multihead == "lcu" and m.H > 1:
        head = Sub("head_h", calls=[Call(soft_sq, fwd=1), Call(O["U_S"], inv=1), Call(O["U_Wv"], inv=1)])
        hprep = lcu_prep_glue(log2c(m.H))
        G = Sub("G_j (multi-head LCU)", glue=hprep + hprep,
                calls=[Call(head, fwd=m.H, ctrl=True), Call(O["U_WO"], inv=1)])
        alpha_g = m.H * nm.alpha_s * nm.alpha_w * nm.alpha_o      # [DERIVED] LCU over H heads then W_O
        a_g += log2c(m.H) + a_W
    else:
        G = Sub("G_j", calls=[Call(soft_sq, fwd=1), Call(O["U_S"], inv=1), Call(O["U_Wv"], inv=1)])
        alpha_g = nm.alpha_s * nm.alpha_w                          # [PAPER Thm S9 p.24]

    a_LN1 = 2 * a_g + n + 4

    # ---------- residual + LayerNorm 1 (Thm S10 p.25-26) ----------
    res1 = Sub("Res1 = LCU(G,S)", glue=Glue(rot=2), calls=[Call(G, fwd=1, ctrl=True), Call(O["U_S"], fwd=1, ctrl=True)])
    ln1op = Sub("LN1 diag-LCU", glue=Glue(rot=2, cnot=4 * n, had=m.log_d),
                calls=[Call(res1, fwd=2, inv=1, ctrl=True)],
                note="diag amplitude enc. (Thm S7: 1 cU + 1 cU^dag) + mean enc. (1 U), LCU with P1,P2 (C.19-20)")
    ln1 = Sub("LN1 state", glue=Glue(had=m.log_d), calls=[Call(ln1op, fwd=1)])
    alpha_LN1 = (math.sqrt(m.d) + 1.0) * (alpha_g + nm.alpha_s) / nm.varsigma   # [DERIVED, PAPER O() Thm S10]

    # ---------- intermediate amplification (schedule A) ----------
    if cm.schedule == "A":
        R_LN1 = aa_rounds(1.0 / alpha_LN1, delta_in, cm.aa_mode)
        g = Glue(toffoli=reflection_toffolis(a_LN1) + reflection_toffolis(a_LN1 + n),
                 toffoli_depth=reflection_depth(a_LN1) + reflection_depth(a_LN1 + n),
                 rot=2 if cm.aa_mode == "fixed_point" else 0)
        psi = Sub("LN1 amplified", glue=g.scale(R_LN1), calls=[Call(ln1, fwd=R_LN1 + 1, inv=R_LN1)])
        alpha_in = 1.0
        a_psi = a_LN1 + (1 if cm.aa_mode == "fixed_point" else 0)
    else:
        R_LN1 = 0
        psi = ln1
        alpha_in = alpha_LN1
        a_psi = a_LN1

    # ---------- FFN with GELU (Thm S11 p.27-28; Cor. S2) ----------
    k_erf = alpha_in * nm.alpha_m / math.sqrt(2.0)        # f = 1/4(1+erf(alpha alpha_m x/sqrt2))  [PAPER p.27]
    ell_erf = erf_degree(k_erf, max(eb, 1e-300), cm.erf_degree)
    m1psi = Sub("U_M1 . psi", calls=[Call(O["U_M1"], fwd=1), Call(psi, fwd=1)])
    a_diag = 2 * (a_psi + a_M) + n + 2                    # Thm S7: (alpha, 2a+n+2)
    diag = Sub("diag(M1 psi) [Thm S7]", glue=Glue(cnot=2 * n), calls=[Call(m1psi, fwd=1, inv=1, ctrl=True)])
    qsvt_glue = Glue(rot=2 * (ell_erf + 1), toffoli=(ell_erf + 1) * reflection_toffolis(a_diag),
                     toffoli_depth=(ell_erf + 1) * reflection_depth(a_diag))
    qsvt = Sub("QSVT erf", glue=qsvt_glue,
               calls=[Call(diag, fwd=math.ceil(ell_erf / 2), inv=math.floor(ell_erf / 2))])
    B = Sub("B = M2 GELU(M1 psi)", calls=[Call(m1psi, fwd=1), Call(qsvt, fwd=1), Call(O["U_M2"], fwd=1)])
    alpha_B = 2.0 * alpha_in * nm.alpha_m ** 2           # [PAPER Thm S11 p.27 / S12 proof p.28]
    a_B = 2 * a_psi + n + 2 * a_M + 4                    # [PAPER Thm S11 p.27]

    # ---------- residual + LayerNorm 2 (Thm S12 proof p.28-29) ----------
    res2 = Sub("Res2 = LCU(B,psi)", glue=Glue(rot=2), calls=[Call(B, fwd=1, ctrl=True), Call(psi, fwd=1, ctrl=True)])
    ln2op = Sub("LN2 diag-LCU", glue=Glue(rot=2, cnot=4 * n, had=m.log_d), calls=[Call(res2, fwd=2, inv=1, ctrl=True)])
    ln2 = Sub("LN2 state", glue=Glue(had=m.log_d), calls=[Call(ln2op, fwd=1)])
    alpha_out = (math.sqrt(m.d) + 1.0) * (alpha_B + alpha_in) / nm.varsigma2   # [DERIVED; PAPER O() p.29]
    a_out = 2 * (a_B + 1) + n + 4

    # ---------- final amplification -> (1, a, eps) state of Thm S12 ----------
    R_out = aa_rounds(1.0 / alpha_out, max(pr.delta_fail * eps_target(m, pr), 1e-300), cm.aa_mode)
    gout = Glue(toffoli=reflection_toffolis(a_out) + reflection_toffolis(a_out + n),
                toffoli_depth=reflection_depth(a_out) + reflection_depth(a_out + n),
                rot=2 if cm.aa_mode == "fixed_point" else 0)
    out = Sub("Transformer(S,j) state", glue=gout.scale(R_out), calls=[Call(ln2, fwd=R_out + 1, inv=R_out)])

    tot = totals(out)

    # ---------- tomography (Thm S14 p.30) ----------
    tomo_abs = pr.eps_tomo / math.sqrt(m.d) if pr.tomo_relative else pr.eps_tomo
    n_tomo = int(math.ceil(pr.c_tomo * math.log(m.d) / tomo_abs ** 2))

    anc = dict(n_sys=n, a_S=a_S, a_W=a_W, a_M=a_M, a0=a0, b_f=b_f, a_soft=a_soft, a_p=a_p, a_g=a_g,
               a_LN1=a_LN1, a_psi=a_psi, a_diag=a_diag, a_B=a_B, a_out=a_out,
               peak_logical=n + a_out + (1 if cm.aa_mode == "fixed_point" else 0) + 1)
    return Breakdown(params=dict(model=asdict(m), norms=asdict(nm), precision=asdict(pr), cost=asdict(cm)),
                     log_eps_block=lg_eb, eps_block=eb, bits=bits, ell_exp=ell, ell_erf=ell_erf, k_erf=k_erf,
                     beta=beta, C_f=C_f, a_att=a_att, R_att=R_att, alpha_g=alpha_g, alpha_LN1=alpha_LN1,
                     R_LN1=R_LN1, alpha_in=alpha_in, alpha_B=alpha_B, alpha_out=alpha_out, R_out=R_out,
                     anc=anc, tree_root=out, tot=tot, n_tomo=n_tomo, tomo_eps_abs=tomo_abs)


# =====================================================================================
# 6. Oracle cost models (Track A0 / A1 / B)
# =====================================================================================
def _oracle_shape(m: Model, name: str) -> Tuple[int, int]:
    """(rows, cols) of the matrix behind each oracle (Def. 4 p.18; App. A.2)."""
    return {"U_S": (m.N, m.d), "U_Wq": (m.d, m.d), "U_Wk": (m.d, m.d), "U_Wv": (m.d, m.d),
            "U_WO": (m.d, m.d), "U_M1": (m.d_ff, m.d), "U_M2": (m.d, m.d_ff)}[name]


def qrom_toffolis(L: int, b: int, mode: str) -> Tuple[float, int]:
    """Toffolis for one lookup + measurement-based unlookup of L words of b bits, and extra qubits.
    unary:      [EXTERNAL Babbush et al. PRX 8, 041015 (2018)] L-1 ANDs; unlookup ~L (conservative).
    selectswap: [EXTERNAL Low-Kliuchnikov-Schaeffer arXiv:1812.00954; Berry et al. Quantum 3, 208 (2019)]
                lookup ceil(L/lam)+b(lam-1), unlookup ceil(L/lam')+lam'; extra qubits lam*b."""
    if L <= 1:
        return 0.0, 0
    if mode == "unary":
        return float((L - 1) + L), log2c(L)
    lam = max(1, 2 ** int(round(math.log2(max(1.0, math.sqrt(L / b))))))
    lam2 = max(1, 2 ** int(round(math.log2(max(1.0, math.sqrt(L))))))
    t = math.ceil(L / lam) + b * (lam - 1) + math.ceil(L / lam2) + lam2
    return float(t), lam * b + log2c(L)


def oracle_cost(m: Model, name: str, bits: int, cm: CostModel) -> Dict[str, float]:
    """Cost of ONE call of a Kerenidis-Prakash data-structure block encoding U = U_L^dag U_R
    [PAPER Lemma S11 p.38, refs [17],[34]].  U_R prepares |i>|A_i>/||A_i|| (row tree, log(cols) levels),
    U_L prepares |phi_norms>|j> (norm tree, log(rows) levels). Each level: lookup angle, controlled R_y by a
    b-bit register via phase-gradient addition (b Toffolis), unlookup.  [DERIVED]
    Track A0: everything free.  Track A1: lookups free, rotations charged.  Track B: lookups charged too."""
    if cm.track == "A0":
        return dict(toffoli=0.0, extra_qubits=0, qram_queries=0.0)
    r, c = _oracle_shape(m, name)
    lr, lc = log2c(r), log2c(c)
    levels = lr + lc
    tof_rot = 2.0 * levels * bits                       # U_R and U_L
    queries = 2.0 * levels * 2                          # lookup + unlookup per level, both preps
    if cm.track == "A1":
        return dict(toffoli=tof_rot, extra_qubits=bits, qram_queries=queries)
    tof_lk = 0.0
    extra = bits
    # row tree: level k addresses r * 2^k nodes; norm tree: 2^k nodes
    for k in range(lc):
        t, q = qrom_toffolis(r * 2 ** k, bits, cm.qrom)
        tof_lk += t
        extra = max(extra, bits + q)
    for k in range(lr):
        t, q = qrom_toffolis(2 ** k, bits, cm.qrom)
        tof_lk += t
        extra = max(extra, bits + q)
    return dict(toffoli=tof_rot + 2.0 * tof_lk, extra_qubits=extra, qram_queries=0.0)


# =====================================================================================
# 7. Roll-up: T-count, qubits, wall clock, tomography, classical comparison
# =====================================================================================
@dataclass
class Result:
    bd: Breakdown
    oracle_calls: Dict[str, List[float]]
    total_oracle_calls: float
    glue_toffoli: float
    glue_rot: float
    oracle_toffoli: float
    t_count_state: float            # T-count to prepare the output state once
    t_count_readout: float          # x n_tomo copies (classical vector)
    t_depth_state: float
    logical_qubits: int
    eps_rot: float
    t_per_rot: float
    qram_queries_state: float
    paper_formula_queries: float    # Thm S12 count with all constants = 1
    paper_informal_queries: float   # Thm 1: sqrt(N) d log^2(1/eps)


def estimate(m: Model, nm: Norms = None, pr: Precision = None, cm: CostModel = None) -> Result:
    nm = (nm or Norms()).resolve(m)
    pr = pr or Precision()
    cm = cm or CostModel()
    bd = build_single_token(m, nm, pr, cm)
    tot = bd.tot
    # rotation synthesis budget: total rotation error <= eps_block (two-pass)  [DERIVED]
    n_rot = max(1.0, tot.glue.rot)
    lg_rot = bd.log_eps_block - math.log(n_rot)
    t_rot = cm.rot_a * (-lg_rot / LN2) + cm.rot_b
    # oracle Toffolis
    otof = 0.0
    extra_q = 0
    qq = 0.0
    for name in ORACLES:
        c = oracle_cost(m, name, bd.bits, cm)
        k = tot.calls(name)
        otof += k * c["toffoli"]
        qq += k * c["qram_queries"]
        if k > 0:
            extra_q = max(extra_q, int(c["extra_qubits"]))
    T = cm.t_per_toffoli * (tot.glue.toffoli + otof) + t_rot * tot.glue.rot
    # depth: glue toffoli depth + oracle sequential depth x per-oracle depth (lookups sequential)
    od = 0.0
    for name in ORACLES:
        c = oracle_cost(m, name, bd.bits, cm)
        od += tot.oracle_depth[name] * c["toffoli"]
    # [DERIVED] upper bound: temporary-AND has T-depth 2; rotations are taken fully sequential
    Tdepth = 2.0 * (tot.glue.toffoli_depth + od) + t_rot * tot.glue.rot
    qubits = bd.anc["peak_logical"] + extra_q
    # paper's own formula (Thm S12 p.28) with constants = 1
    ell_paper = m.n_sys * (-bd.log_eps_block)          # l = O(n log(1/eps_block))
    paper_q = (m.d * nm.alpha_s * nm.alpha_w * nm.alpha_m ** 3 * ell_paper * math.sqrt(1.0 / nm.zj_over_n)
               / (nm.varsigma * nm.varsigma2) * (-bd.log_eps_block))
    e = eps_target(m, pr)
    paper_inf = math.sqrt(m.N) * m.d * math.log(1 / e) ** 2
    return Result(bd=bd, oracle_calls=tot.oracle, total_oracle_calls=tot.total_calls(),
                  glue_toffoli=tot.glue.toffoli, glue_rot=tot.glue.rot, oracle_toffoli=otof,
                  t_count_state=T, t_count_readout=T * bd.n_tomo, t_depth_state=Tdepth,
                  logical_qubits=qubits, eps_rot=math.exp(lg_rot), t_per_rot=t_rot,
                  qram_queries_state=qq, paper_formula_queries=paper_q, paper_informal_queries=paper_inf)


# ----------------------------- classical baselines -----------------------------------
def classical_flops(m: Model, mode: str = "single_token_reassoc") -> float:
    """Classical FLOPs (multiply-add = 2 FLOPs).
    'paper_naive'          : [PAPER Table S1 p.17, Sec. II.D p.6] compute V=SW_v etc. for all tokens: O(N d^2)
    'single_token_reassoc' : [DERIVED] one token, one layer, no cache, using u_h = W_k,h q_h and S u_h:
                             O(H N d + d^2) — matches App. D.1 p.35 'classical run time O(Nd + d^2)'.
    'kv_cached_token'      : [DERIVED] autoregressive step with K/V cache: 6d^2+2d^2 (QKV,O) + 4Nd + 4 d d_ff.
    """
    N, d, H, f = m.N, m.d, m.H, m.d_ff
    if mode == "paper_naive":
        return 6.0 * N * d * d + 4.0 * N * d + 3.0 * N * H + 2.0 * d * d + 4.0 * d * f + 10 * f + 16 * d
    if mode == "single_token_reassoc":
        return 2 * d * d + 2 * d * d + 4.0 * H * N * d + 3.0 * N * H + 2 * d * d + 2 * d * d + 4.0 * d * f + 10 * f + 16 * d
    if mode == "kv_cached_token":
        return 8.0 * d * d + 4.0 * N * d + 3.0 * N * H + 4.0 * d * f + 10 * f + 16 * d
    raise ValueError(mode)


def unembed_flops(m: Model) -> float:
    """[PAPER App. C.7 p.30] next-token: linear map to d_token + softmax: O(d * d_token)."""
    return 2.0 * m.d * m.vocab + 5.0 * m.vocab


def wall_clock(res: Result, m: Model, cm: CostModel, readout: bool = True) -> Dict[str, float]:
    tq = (res.t_count_readout if readout else res.t_count_state) / cm.t_rate_hz
    tc = classical_flops(m, "single_token_reassoc") / cm.flops_rate
    return dict(quantum_s=tq, classical_s=tc, ratio=tq / tc)


# ----------------------------- multilayer / LLM extension -----------------------------
def multilayer(m: Model, nm: Norms, pr: Precision, cm: CostModel, n_generate: int = 1) -> Dict[str, float]:
    """[PAPER Methods IV.E p.7-8, App. C.7 p.30] + [DERIVED] accounting for an L-layer decoder.

    (a) measure-and-reload ('incoherent', the paper's choice): layers 1..L-1 need ALL N rows read out
        (N single-token runs x tomography), then the N x d matrix is reloaded; layer L needs only row j.
        Prefill cost = (L-1)*N*C_tok + C_tok, C_tok = state T-count x n_tomo.
    (b) masked attention + classical KV-style cache of read-out rows (Cor. S1 p.25 makes rows causal):
        each generated token costs L*C_tok + L*d reload writes.
    (c) coherent composition: layer l+1 block-encodes S^(l+1) from the (amplified) row circuits of layer l;
        U_S^(l+1) costs Q = (#U_S-calls of one layer) calls of layer-l oracles -> Q^L total, and the
        eps^8 law nests: log(1/eps_block^(1)) ~ 8^L log(1/eps)  (reported in log10).
    """
    r = estimate(m, nm, pr, cm)
    C_tok = r.t_count_readout
    prefill = (m.L - 1) * m.N * C_tok + C_tok
    reload_writes = (m.L - 1) * m.N * m.d
    per_gen = m.L * C_tok
    total_incoherent = prefill + (n_generate - 1) * per_gen
    # coherent (c)
    Q = r.total_oracle_calls
    log10_coherent_calls = m.L * math.log10(max(Q, 1.0))
    nmr = nm.resolve(m)
    lg = math.log(eps_target(m, pr))
    for _ in range(m.L):
        # output error of layer l must be <= eps_block(next)/sqrt(N d)  (||dS||<=||dS||_F<=sqrt(Nd)eps_inf)
        lg_next_eps = lg
        lg = (math.log(pr.c_block) + 8 * lg_next_eps - 4 * math.log(m.d) - 14 * math.log(nmr.alpha_m)
              - 6 * math.log(math.sqrt(m.N)) - 6 * math.log(nmr.alpha_w)) - 0.5 * math.log(m.N * m.d)
    log10_bits_coherent = math.log10(-lg / LN2)
    cl_prefill = m.L * (24.0 * m.N * m.d ** 2 + 2.0 * m.N ** 2 * m.d)
    cl_gen = m.L * classical_flops(m, "kv_cached_token") + unembed_flops(m)
    return dict(C_tok_T=C_tok, prefill_T=prefill, per_generated_token_T=per_gen,
                total_incoherent_T=total_incoherent, reload_writes=reload_writes,
                coherent_log10_oracle_calls=log10_coherent_calls,
                coherent_log10_bits_needed=log10_bits_coherent,
                classical_prefill_flops=cl_prefill, classical_per_token_flops=cl_gen,
                quantum_prefill_s=prefill / cm.t_rate_hz, classical_prefill_s=cl_prefill / cm.flops_rate,
                quantum_per_token_s=per_gen / cm.t_rate_hz, classical_per_token_s=cl_gen / cm.flops_rate)


def crossover_N(d: int, H: int, nm: Norms, pr: Precision, cm: CostModel, lo: float = 2 ** 6,
                hi: float = 2 ** 120, readout: bool = True) -> Optional[float]:
    """Smallest N (power-of-two grid) where quantum wall-clock <= classical wall-clock for one
    layer / one token, with alpha_s = row_norm*sqrt(N). Returns None if no crossover below `hi`."""
    k = int(math.log2(lo))
    while 2 ** k <= hi:
        m = Model(N=2 ** k, d=d, H=H)
        nmk = replace(nm, alpha_s=None)
        r = estimate(m, nmk, pr, cm)
        w = wall_clock(r, m, cm, readout)
        if w["ratio"] <= 1.0:
            return float(2 ** k)
        k += 2
    return None


# ----------------------------- Proposition 1 (attention flattening) -------------------
def attention_tv_bound(N: int) -> float:
    """[DERIVED, Prop. 1] For the paper's alpha_0 (Problem 1 p.18): x = (QK^T)_{j.}/alpha_0 satisfies
    ||x||_2 <= ||QK^T||/alpha_0 <= 1 (Def. 1 and Lemma S13), hence with |e^x - 1| <= (e-1)|x| on [-1,1]:
        TV(softmax(x), uniform) <= (e-1) sqrt(N) / (N - (e-1) sqrt(N)) = (e-1)/(sqrt N - (e-1)).
    i.e. the paper's quantum attention is within O(1/sqrt N) total variation of mean-pooling."""
    s = math.sqrt(N)
    if s <= math.e - 1:
        return 1.0
    return min(1.0, (math.e - 1) / (s - (math.e - 1)))


def summary_row(r: Result) -> Dict[str, float]:
    bd = r.bd
    return dict(
        eps_block_log10=bd.log_eps_block / math.log(10), bits=bd.bits, ell_exp=bd.ell_exp, ell_erf=bd.ell_erf,
        R_att=bd.R_att, R_LN1=bd.R_LN1, R_out=bd.R_out, alpha_LN1=bd.alpha_LN1, alpha_out=bd.alpha_out,
        oracle_calls=r.total_oracle_calls, US_calls=sum(r.oracle_calls["U_S"]),
        T_state=r.t_count_state, T_readout=r.t_count_readout, n_tomo=bd.n_tomo,
        qubits=r.logical_qubits, paper_formula=r.paper_formula_queries, paper_informal=r.paper_informal_queries)


if __name__ == "__main__":
    m = Model()
    r = estimate(m)
    for k, v in summary_row(r).items():
        print(f"{k:>18s}: {v:.4g}" if isinstance(v, float) else f"{k:>18s}: {v}")

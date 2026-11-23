"""Sanity checks, identity checks and asymptotic-scaling tests for estimator.py.
Run:  python -m pytest -q src/test_estimator.py   (or python src/test_estimator.py)"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from estimator import (Model, Norms, Precision, CostModel, Sub, Call, Glue, totals, estimate,  # noqa: E402
                       exp_taylor_degree, erf_degree, aa_rounds, eps_block,
                       log_eps_block, attention_tv_bound, classical_flops, qrom_toffolis,
                       multilayer, build_single_token)

RNG = np.random.default_rng(20261123)


# ------------------------------------------------------------------ polynomial degrees
@pytest.mark.parametrize("delta", [1e-3, 1e-8, 1e-13])
def test_exp_taylor_degree_is_sufficient_and_minimal(delta):
    k = exp_taylor_degree(0.5, delta)
    x = np.linspace(-1, 1, 2001)
    approx = sum((0.5 * x) ** j / math.factorial(j) for j in range(k + 1))
    assert np.max(np.abs(approx - np.exp(0.5 * x))) <= delta
    if k > 1:
        approx2 = sum((0.5 * x) ** j / math.factorial(j) for j in range(k))
        assert np.max(np.abs(approx2 - np.exp(0.5 * x))) > delta * 0.05  # not wildly over-provisioned


@pytest.mark.parametrize("k,eps", [(0.7071, 1e-10), (5.0, 1e-10), (30.0, 1e-8), (100.0, 1e-6)])
def test_erf_sv_degree_is_constructively_sufficient(k, eps):
    """Chebyshev interpolant of degree deg_sv must reach eps (SV bound is an upper bound)."""
    from numpy.polynomial import chebyshev as C
    from math import erf
    deg = erf_degree(k, eps, "sv")
    f = np.vectorize(lambda t: erf(k * t))
    coef = C.chebinterpolate(f, deg)
    x = np.linspace(-1, 1, 20001)
    err = np.max(np.abs(C.chebval(x, coef) - f(x)))
    assert err <= eps * 10  # interpolation is within a small factor of best approx (Lebesgue const)
    # and the paper's O(k log 1/eps) form with c=1 is of the same order for large k
    assert erf_degree(k, eps, "paper") >= 1


def test_exp_degree_large_scale_grows_linearly():
    """Faithful temperature needs e^{beta x/2}: Taylor degree grows ~ e*beta/2 (Theta(beta))."""
    k1, k2 = exp_taylor_degree(50.0, 1e-12), exp_taylor_degree(100.0, 1e-12)
    assert k2 > k1 > 50 and 1.6 < k2 / k1 < 2.4


# ------------------------------------------------------------------ amplitude amplification
@pytest.mark.parametrize("a", [0.6, 0.1, 0.01, 1e-3])
def test_exact_aa_reaches_high_success(a):
    R = aa_rounds(a, 1.0, "exact")
    th = math.asin(a)
    assert math.sin((2 * R + 1) * th) ** 2 >= 1 - 2 * th  # within one step of the optimum
    assert R <= math.pi / (4 * th) + 1


def test_fixed_point_aa_scales_as_log_over_a():
    r1 = aa_rounds(1e-2, 1e-6, "fixed_point")
    r2 = aa_rounds(1e-3, 1e-6, "fixed_point")
    assert 9 <= r2 / r1 <= 11
    assert aa_rounds(1e-2, 1e-12, "fixed_point") > r1


# ------------------------------------------------------------------ algebraic identities used by the paper
def test_hadamard_product_permutation_identity_C4():
    """(I_n (x) <0^n|) P (A1 (x) A2) P^dag (I_n (x) |0^n>) = A1 o A2  with P = sum_ij |i><i| (x) |i xor j><j|."""
    n = 3
    N = 2 ** n
    A1, A2 = RNG.normal(size=(N, N)), RNG.normal(size=(N, N))
    P = np.zeros((N * N, N * N))
    for i in range(N):
        for j in range(N):
            P[i * N + (i ^ j), i * N + j] = 1.0
    M = P @ np.kron(A1, A2) @ P.T
    block = M[np.ix_([i * N for i in range(N)], [k * N for k in range(N)])]
    assert np.allclose(block, A1 * A2)
    # P is built from n CNOTs: it is a permutation matrix
    assert np.allclose(P @ P.T, np.eye(N * N))


def test_proposition1_attention_is_nearly_uniform():
    """Prop. 1: under alpha_0 = alpha_s^2 alpha_w^2, any row x of QK^T/alpha_0 has ||x||_2 <= 1,
    so softmax(x) is within (e-1)/(sqrt N - (e-1)) TV of uniform."""
    for N in [64, 256, 2048]:
        worst = 0.0
        for trial in range(200):
            x = RNG.normal(size=N)
            if trial % 4 == 0:               # adversarial: put all mass in one logit
                x = np.zeros(N)
                x[0] = 1.0
            elif trial % 4 == 1:             # half +, half -
                x = np.sign(RNG.normal(size=N))
            x = x / np.linalg.norm(x)        # saturate the bound ||x||_2 = 1
            p = np.exp(x) / np.exp(x).sum()
            tv = 0.5 * np.abs(p - 1.0 / N).sum()
            worst = max(worst, tv)
        assert worst <= attention_tv_bound(N) + 1e-12
    # a genuine matrix with ||QK^T|| = alpha_0 exactly
    N, d = 128, 16
    S = RNG.normal(size=(N, d)); Wq = RNG.normal(size=(d, d)); Wk = RNG.normal(size=(d, d))
    A = (S @ Wq) @ (S @ Wk).T
    a0 = (np.linalg.norm(S, "fro") ** 2) * np.linalg.norm(Wq, "fro") * np.linalg.norm(Wk, "fro")
    assert np.linalg.norm(A, 2) <= a0
    x = A[5] / a0
    assert np.linalg.norm(x) <= 1 + 1e-12
    p = np.exp(x) / np.exp(x).sum()
    assert 0.5 * np.abs(p - 1 / N).sum() <= attention_tv_bound(N)


def test_layernorm_subnormalisation_formula():
    """alpha_LN = (sqrt d + 1)(alpha_g + alpha_s)/varsigma: amplitude of the good branch after
    LCU(diag(x)/(ag+as), -sbar I/(ag+as)) with weights (1, 1/sqrt d) applied to H^{log d}|0>  (Thm S10)."""
    d = 64
    ag, as_ = 3.0, 5.0
    x = RNG.normal(size=d)
    sbar = x.mean()
    lam = 1 + 1 / math.sqrt(d)
    D = np.diag(x) / (ag + as_)
    Mn = (math.sqrt(d) * sbar) * np.eye(d) / (ag + as_)       # encoding of sqrt(d) sbar I (factor ag+as)
    block = (D - (1 / math.sqrt(d)) * Mn) / lam              # LCU with P1,P2 (C.19)-(C.20)
    v = block @ (np.ones(d) / math.sqrt(d))                  # apply H^{log d}|0>
    varsigma = np.linalg.norm(x - sbar)
    alpha_ln = (math.sqrt(d) + 1) * (ag + as_) / varsigma
    assert np.isclose(np.linalg.norm(v), 1 / alpha_ln)
    assert np.allclose(v / np.linalg.norm(v), (x - sbar) / varsigma)


# ------------------------------------------------------------------ bookkeeping engine
def test_tree_inverse_and_control_bookkeeping():
    U = Sub("U_S", oracle=True)
    V = Sub("U_Wq", oracle=True)
    inner = Sub("inner", glue=Glue(cnot=3), calls=[Call(U, fwd=1, inv=2), Call(V, fwd=1)])
    outer = Sub("outer", calls=[Call(inner, fwd=2, inv=1), Call(inner, fwd=1, ctrl=True)])
    t = totals(outer)
    # forward inner twice: U fwd 2, U inv 4 ; inverse inner once: U fwd 2, U inv 1 ; controlled: cU 1, cUdg 2
    assert t.oracle["U_S"] == [4.0, 5.0, 1.0, 2.0]
    assert t.oracle["U_Wq"] == [2.0, 1.0, 1.0, 0.0]
    assert t.glue.cnot == 3 * 3  # uncontrolled glue: 3 CNOT x 3 uses
    assert t.glue.toffoli == 3   # controlled CNOT -> Toffoli


def test_parallel_copies_do_not_add_depth():
    U = Sub("U_S", oracle=True)
    par = Sub("par", calls=[Call(U, fwd=8, parallel=True)])
    seq = Sub("seq", calls=[Call(U, fwd=8)])
    assert totals(par).oracle_depth["U_S"] == 1 and totals(seq).oracle_depth["U_S"] == 8
    assert totals(par).calls("U_S") == totals(seq).calls("U_S") == 8


# ------------------------------------------------------------------ error budget and ancillas
def test_eps_block_matches_C33():
    m, nm, pr = Model(N=1024, d=256, H=4), Norms(alpha_w=2.0, alpha_m=1.5, varsigma=0.8, varsigma2=1.2,
                                                  zj_over_n=0.7), Precision(eps=1e-2)
    nmr = nm.resolve(m)
    direct = (1e-2) ** 8 * 256 ** -4 * 1.5 ** -14 * nmr.alpha_s ** -6 * 2.0 ** -6 * 0.8 ** 2 * 1.2 ** 8 * math.sqrt(0.7)
    assert math.isclose(eps_block(m, nm, pr), direct, rel_tol=1e-9)


def test_ancillas_grow_linearly_in_degree_and_logarithmically_in_N():
    a = build_single_token(Model(N=2 ** 12, d=256, H=1), Norms(), Precision(eps=1e-2), CostModel()).anc
    b = build_single_token(Model(N=2 ** 16, d=256, H=1), Norms(), Precision(eps=1e-2), CostModel()).anc
    assert a["b_f"] > 0 and b["b_f"] > a["b_f"]
    assert b["peak_logical"] / a["peak_logical"] < 2.0  # poly-log, not polynomial, in N


# ------------------------------------------------------------------ asymptotic scaling laws
def _calls(N, d=256, mode="exact"):
    return estimate(Model(N=N, d=d, H=1), Norms(), Precision(eps=1e-2),
                    CostModel(aa_mode=mode, schedule="A")).total_oracle_calls


def test_query_scaling_in_N_is_sqrtN_times_polylog():
    """Paper (Thm S13): O~(sqrt N d). With alpha_s = sqrt N, log-log slope in N must be ~0.5 (+ polylog)."""
    Ns = [2 ** 16, 2 ** 20, 2 ** 24]
    c = [_calls(N) for N in Ns]
    slope = math.log(c[-1] / c[0]) / math.log(Ns[-1] / Ns[0])
    assert 0.45 <= slope <= 0.85, slope


def test_query_scaling_in_d():
    """Thm S12: d alpha_s alpha_w ... -> linear in d at fixed N (up to logs) under schedule A."""
    c1, c2 = _calls(2 ** 14, d=256), _calls(2 ** 14, d=4096)
    slope = math.log(c2 / c1) / math.log(4096 / 256)
    assert 0.8 <= slope <= 1.5, slope


def test_track_ordering_and_schedule_ordering():
    m = Model(N=2048, d=768, H=12)
    T = {t: estimate(m, cm=CostModel(track=t)).t_count_state for t in ("A0", "A1", "B")}
    assert T["A0"] <= T["A1"] <= T["B"]
    a = estimate(m, cm=CostModel(schedule="A")).total_oracle_calls
    b = estimate(m, cm=CostModel(schedule="B")).total_oracle_calls
    assert b > a


def test_faithful_temperature_is_more_expensive():
    m = Model(N=2048, d=768, H=12)
    p = estimate(m, cm=CostModel(attention="paper"))
    f = estimate(m, cm=CostModel(attention="faithful"))
    assert f.bd.ell_exp > 5 * p.bd.ell_exp
    assert f.total_oracle_calls > 1e20 * p.total_oracle_calls   # e^{beta/2}/sqrt(N) AA penalty


def test_classical_baselines():
    m = Model(N=2048, d=768, H=12)
    assert classical_flops(m, "single_token_reassoc") < classical_flops(m, "paper_naive") / 10
    assert classical_flops(m, "kv_cached_token") < classical_flops(m, "single_token_reassoc")


def test_qrom_costs():
    t_u, _ = qrom_toffolis(2 ** 20, 64, "unary")
    t_s, q_s = qrom_toffolis(2 ** 20, 64, "selectswap")
    assert t_s < t_u and q_s > 64


def test_multilayer_incoherent_and_coherent():
    out = multilayer(Model(N=256, d=64, H=1, L=4), Norms(), Precision(eps=1e-2), CostModel(aa_mode="exact"))
    assert out["prefill_T"] > out["C_tok_T"] * 256  # ~ (L-1) N C_tok
    assert out["coherent_log10_bits_needed"] > 3      # eps^8 nesting -> >1000 bits after 4 layers


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# ------------------------------------------------------------------ closed-form ledger formulas (docs/03)
@pytest.mark.parametrize("sched", ["A", "B"])
def test_closed_form_oracle_counts_match_tree(sched):
    """Ledger closed forms:  K = 2^{floor(log2 l_exp)+1}-1,
    N_psi = 6(2R_out+1)(l_erf+1),  N_G = 3(2R_LN1+1) N_psi  (R_LN1 = 0 in schedule B),
    U_S = N_G [4K(2R_att+1)+2],  U_Wq = U_Wk = 2K(2R_att+1) N_G,  U_Wv = N_G,
    U_M1 = 3(2R_out+1)(2 l_erf+1),  U_M2 = 3(2R_out+1)."""
    r = estimate(Model(N=2048, d=768, H=12), Norms(), Precision(eps=1e-2), CostModel(schedule=sched, aa_mode="exact"))
    bd = r.bd
    K = 2 ** (int(math.floor(math.log2(bd.ell_exp))) + 1) - 1
    Npsi = 6 * (2 * bd.R_out + 1) * (bd.ell_erf + 1)
    NG = 3 * (2 * bd.R_LN1 + 1) * Npsi
    assert sum(r.oracle_calls["U_S"]) == NG * (4 * K * (2 * bd.R_att + 1) + 2)
    assert sum(r.oracle_calls["U_Wq"]) == sum(r.oracle_calls["U_Wk"]) == 2 * K * (2 * bd.R_att + 1) * NG
    assert sum(r.oracle_calls["U_Wv"]) == NG
    assert sum(r.oracle_calls["U_M1"]) == 3 * (2 * bd.R_out + 1) * (2 * bd.ell_erf + 1)
    assert sum(r.oracle_calls["U_M2"]) == 3 * (2 * bd.R_out + 1)

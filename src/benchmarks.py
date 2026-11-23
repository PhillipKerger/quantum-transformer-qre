"""
benchmarks.py — numerical scenarios for the quantum-transformer resource estimate.

Writes results/benchmark_tables.md, results/benchmark_data.json and results/fig_*.png.
Run from the repo root:   python src/benchmarks.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(__file__))
from estimator import (Model, Norms, Precision, CostModel, estimate, multilayer, classical_flops,  # noqa: E402
                       unembed_flops, wall_clock, attention_tv_bound, summary_row, oracle_cost)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)

OPT = dict(aa_mode="exact", schedule="A")          # optimistic constants (paper-faithful best case)
CON = dict(aa_mode="fixed_point", schedule="A")    # conservative: unknown amplitudes -> fixed-point AA
LIT = dict(aa_mode="fixed_point", schedule="B")    # literal reading of Thm S11 (no intermediate AA)


def fmt(x, nd=3):
    if x is None:
        return f"none ≤ 2^{KMAX}"
    if isinstance(x, str):
        return x
    if isinstance(x, int) and abs(x) < 10 ** 6:
        return f"{x:,d}"
    if x == 0:
        return "0"
    if math.isinf(x):
        return "∞"
    e = int(math.floor(math.log10(abs(x))))
    if -2 <= e < 5:
        return f"{x:.{nd}g}"
    return f"{x / 10 ** e:.{nd - 1}f}e{e:+d}"


def table(headers, rows):
    s = "| " + " | ".join(headers) + " |\n|" + "|".join(["---"] * len(headers)) + "|\n"
    for r in rows:
        s += "| " + " | ".join(fmt(c) if not isinstance(c, str) else c for c in r) + " |\n"
    return s


def run_point(m, nm, pr, cmkw, track="A0", qrom="selectswap"):
    return estimate(m, nm, pr, CostModel(track=track, qrom=qrom, **cmkw))


DATA = {}


def scenario_block(name, m, eps_list, eps_tomo=1e-2):
    md = f"### {name}: N={m.N}, d={m.d}, H={m.H}, d_ff={m.d_ff} (n_sys={m.n_sys})\n\n"
    rows_core, rows_T, rows_wall = [], [], []
    for eps in eps_list:
        pr = Precision(eps=eps, eps_tomo=eps_tomo)
        nm = Norms()
        for lab, kw in (("optimistic", OPT), ("conservative", CON), ("literal S11", LIT)):
            rA0 = run_point(m, nm, pr, kw, "A0")
            rA1 = run_point(m, nm, pr, kw, "A1")
            rB = run_point(m, nm, pr, kw, "B")
            s = summary_row(rA0)
            DATA[f"{name}|eps={eps}|{lab}"] = dict(summary=s, T_A1=rA1.t_count_state, T_B=rB.t_count_state)
            us = rA0.oracle_calls["U_S"]
            rows_core.append([f"{eps:g}", lab, f"{s['eps_block_log10']:.1f}", s["bits"], s["ell_exp"], s["ell_erf"],
                              s["R_att"], s["R_LN1"], s["R_out"], rA0.logical_qubits])
            rows_T.append([f"{eps:g}", lab, rA0.total_oracle_calls,
                           f"{fmt(us[0])} / {fmt(us[1])} / {fmt(us[2])} / {fmt(us[3])}",
                           rA0.t_count_state, rA1.t_count_state, rB.t_count_state, rA0.paper_formula_queries])
            wA = wall_clock(rA0, m, CostModel(**kw), readout=True)
            wB = wall_clock(rB, m, CostModel(**kw), readout=True)
            rows_wall.append([f"{eps:g}", lab, rA0.bd.n_tomo, rA0.t_count_readout, rB.t_count_readout,
                              classical_flops(m, "paper_naive"), classical_flops(m, "single_token_reassoc"),
                              wA["quantum_s"], wB["quantum_s"], wA["classical_s"], wA["ratio"]])
    md += "**(a) Precision chain, polynomial degrees, AA rounds, logical qubits (Track A0 register count)**\n\n"
    md += table(["ε", "constants", "log10 ε_block", "bits b", "ℓ_exp", "ℓ_erf", "R_att", "R_LN1", "R_out",
                 "peak logical qubits"], rows_core)
    md += "\n**(b) One output *state* |Transformer(S,j)⟩ (no readout)**\n\n"
    md += table(["ε", "constants", "oracle calls (all)", "U_S calls  U / U† / cU / cU†", "T (A0)", "T (A1)",
                 "T (B, select-swap QROM)", "paper Thm S12 formula (consts=1)"], rows_T)
    md += (f"\n**(c) Classical vector Transformer(S,j) via ℓ∞ tomography (ε_tomo = {eps_tomo:g} relative "
           f"⇒ {eps_tomo:g}/√d absolute), vs classical FLOPs**\n\n")
    md += table(["ε", "constants", "n_tomo", "T readout (A0)", "T readout (B)", "classical FLOPs (paper naive O(Nd²))",
                 "classical FLOPs (re-associated O(HNd+d²))", "quantum s (A0)", "quantum s (B)", "classical s",
                 "quantum/classical time (A0)"], rows_wall)
    return md + "\n"


def multilayer_block(m, eps_list):
    md = f"### Scenario 2 projection to L = {m.L} layers (next-token prediction, Track A0, optimistic constants)\n\n"
    rows = []
    for eps in eps_list:
        ml = multilayer(m, Norms(), Precision(eps=eps, eps_tomo=0.1), CostModel(**OPT), n_generate=1)
        DATA[f"multilayer|eps={eps}"] = ml
        rows.append([f"{eps:g}", ml["C_tok_T"], ml["prefill_T"], ml["per_generated_token_T"],
                     ml["quantum_prefill_s"], ml["classical_prefill_s"], ml["quantum_per_token_s"],
                     ml["classical_per_token_s"], f"10^{ml['coherent_log10_oracle_calls']:.0f}",
                     f"10^{ml['coherent_log10_bits_needed']:.1f}"])
    md += table(["ε", "C_tok = T(state)×n_tomo", "prefill T: (L−1)·N·C_tok + C_tok", "per generated token T (masked + cache): L·C_tok",
                 "quantum prefill s", "classical prefill s", "quantum s / new token", "classical s / new token (KV cache)",
                 "coherent L-layer oracle calls", "coherent: bits of precision needed in layer-1 data"], rows)
    return md + "\n"


def sensitivity_block():
    md = "### Sensitivity: Frobenius/spectral ratio r_W = ‖W‖_F/‖W‖₂ (with ‖W‖₂ = 1) and readout precision ε_tomo\n\n"
    md += ("Crossover N* = smallest N = 4^k at which quantum wall-clock ≤ classical wall-clock for one layer, one token "
           "(d = 768, H = 12, α_s = √N, ε = 1e-2, T-rate 1e6 /s vs 1e14 FLOP/s, optimistic constants, Track A0). "
           "Classical baseline = re-associated O(HNd + d²) single-token algorithm.\n\n")
    rws = [1.0, 2.0, 4.0, 8.0, round(math.sqrt(768), 1)]
    etomo = [0.3, 0.1, 0.03, 0.01]
    rows = []
    grid = {}
    for rw in rws:
        row = [f"{rw:g}"]
        for et in etomo:
            nstar = crossover(768, 12, Norms(alpha_w=rw, alpha_m=rw), Precision(eps=1e-2, eps_tomo=et), CostModel(**OPT), True)
            grid[(rw, et)] = nstar
            row.append(nfmt(nstar))
        nst = crossover(768, 12, Norms(alpha_w=rw, alpha_m=rw), Precision(eps=1e-2), CostModel(**OPT), False)
        row.append(nfmt(nst))
        rows.append(row)
    DATA["sensitivity_grid"] = {f"rW={k[0]},etomo={k[1]}": v for k, v in grid.items()}
    md += table(["r_W (=α_w=α_m)"] + [f"N* with readout ε_tomo={e:g}" for e in etomo] + ["N* state only (no readout)"], rows)
    md += "\nSensitivity to the logical T-gate rate (r_W = 1, ε_tomo = 0.1, state + readout, Track A0):\n\n"
    rows = []
    for rate in (1e6, 1e8, 1e10):
        nstar = crossover(768, 12, Norms(), Precision(eps=1e-2, eps_tomo=0.1), CostModel(t_rate_hz=rate, **OPT), True)
        nst = crossover(768, 12, Norms(), Precision(eps=1e-2, eps_tomo=0.1), CostModel(t_rate_hz=rate, **OPT), False)
        rows.append([f"{rate:.0e} T/s", nfmt(nstar), nfmt(nst)])
        DATA[f"trate={rate}"] = [nstar, nst]
    md += table(["logical T rate", "N* with readout", "N* state only"], rows)
    md += "\nSame grid under Track B (explicit select-swap QROM loading):\n\n"
    rows = []
    for rw in [1.0, 4.0]:
        row = [f"{rw:g}"]
        for et in [0.3, 0.03]:
            nstar = crossover(768, 12, Norms(alpha_w=rw, alpha_m=rw), Precision(eps=1e-2, eps_tomo=et),
                              CostModel(track="B", **OPT), True)
            row.append(nfmt(nstar))
        rows.append(row)
    md += table(["r_W", "N* (B) ε_tomo=0.3", "N* (B) ε_tomo=0.03"], rows)
    return md + "\n"


KMAX = 400


def nfmt(N):
    if not N:
        return f"none ≤ 2^{KMAX}"
    k = int(round(math.log2(N)))
    return f"2^{k} (≈{fmt(float(N), 2)})"


def crossover(d, H, nm, pr, cm, readout):
    k = 6
    while k <= KMAX:
        m = Model(N=2 ** k, d=d, H=H)
        r = estimate(m, replace(nm, alpha_s=None), pr, cm)
        w = wall_clock(r, m, cm, readout)
        if w["ratio"] <= 1.0:
            return float(2 ** k)
        k += 2
    return None


def query_crossover(d, H, eps=1e-2):
    """Paper-style metric: oracle calls (unit cost) vs classical FLOPs, ignoring gate speed & readout."""
    for k in range(6, KMAX + 1, 2):
        m = Model(N=2 ** k, d=d, H=H)
        r = estimate(m, Norms(), Precision(eps=eps), CostModel(**OPT))
        if r.total_oracle_calls <= classical_flops(m, "single_token_reassoc"):
            return 2 ** k, r.total_oracle_calls
    return None, None


def faithful_block():
    md = "### Faithful-temperature attention (reproducing a pretrained model's softmax(QKᵀ/√d_h))\n\n"
    rows = []
    for (N, d, H) in [(128, 256, 4), (512, 256, 4), (2048, 768, 12)]:
        m = Model(N=N, d=d, H=H)
        rp = estimate(m, Norms(), Precision(eps=1e-2), CostModel(**OPT))
        try:
            rf = estimate(m, Norms(), Precision(eps=1e-2), CostModel(attention="faithful", **OPT))
            rows.append([f"{N}", f"{d}", f"{H}", rp.bd.ell_exp, rf.bd.ell_exp, f"{rf.bd.beta:.3g}",
                         rp.bd.R_att, rf.bd.R_att, rp.total_oracle_calls, rf.total_oracle_calls])
        except OverflowError as e:
            rows.append([f"{N}", f"{d}", f"{H}", rp.bd.ell_exp, "–", "overflow", rp.bd.R_att, "–", rp.total_oracle_calls, "astronomical"])
    md += table(["N", "d", "H", "ℓ_exp (paper α₀)", "ℓ_exp (faithful)", "β = α₀/√d_h", "R_att (paper)",
                 "R_att (faithful)", "oracle calls (paper)", "oracle calls (faithful)"], rows)
    md += "\nProposition 1 (attention flattening under the paper's α₀ = α_s²α_w²): TV(softmax row, uniform) ≤ (e−1)/(√N − (e−1)).\n\n"
    md += table(["N", "TV bound"], [[f"{N}", attention_tv_bound(N)] for N in [128, 512, 2048, 8192, 32768, 131072]])
    return md + "\n"


def headline_block():
    md = "### Paper headline vs. this ledger (Scenario 2, ε = 1e-3, Track A0, state only)\n\n"
    m = Model(N=2048, d=768, H=12)
    rows = []
    for lab, kw in (("optimistic", OPT), ("conservative", CON), ("literal S11", LIT)):
        r = estimate(m, Norms(), Precision(eps=1e-3), CostModel(**kw))
        rows.append([lab, r.paper_informal_queries, r.paper_formula_queries, r.total_oracle_calls,
                     r.total_oracle_calls / r.paper_formula_queries])
    md += table(["constants", "Thm 1 Õ(√N d log²(1/ε)) as written", "Thm S12 expression (all O-consts = 1)",
                 "this ledger: oracle calls", "ledger / Thm S12"], rows)
    qN, qc = query_crossover(768, 12)
    md += (f"\nPaper-style crossover (oracle calls at unit cost vs classical re-associated FLOPs, no readout, "
           f"no gate-speed penalty): N* = {nfmt(qN)}.\n")
    DATA["query_crossover_N"] = qN
    return md + "\n"


def track_b_detail():
    md = "### Per-call cost of one data-structure block-encoding (Track A1 / B), Scenario 2, b = 152 bits\n\n"
    m = Model(N=2048, d=768, H=12)
    rows = []
    for o in ("U_S", "U_Wq", "U_M1"):
        a1 = oracle_cost(m, o, 152, CostModel(track="A1"))
        bu = oracle_cost(m, o, 152, CostModel(track="B", qrom="unary"))
        bs = oracle_cost(m, o, 152, CostModel(track="B", qrom="selectswap"))
        rows.append([o, a1["toffoli"], a1["qram_queries"], bu["toffoli"], bs["toffoli"], bs["extra_qubits"]])
    md += table(["oracle", "Toffoli (A1: rotations only)", "QRAM queries (A1)", "Toffoli (B, unary QROM)",
                 "Toffoli (B, select-swap)", "extra qubits (B, select-swap)"], rows)
    return md + "\n"


def export_block():
    """Logical metrics for the surface-code stage (Phase 5 bridge)."""
    md = "### Logical-level exports for surface-code mapping (one output state; readout multiplies T-count by n_tomo)\n\n"
    rows = []
    exp = {}
    for scen, m, eps_list in (("S1", Model(N=128, d=256, H=4), [1e-1, 1e-2, 1e-3]),
                              ("S2", Model(N=2048, d=768, H=12), [1e-2, 1e-3])):
        for eps in eps_list:
            for lab, kw in (("optimistic", OPT), ("conservative", CON)):
                for tr in ("A0", "B"):
                    r = run_point(m, Norms(), Precision(eps=eps, eps_tomo=0.1), kw, tr)
                    rows.append([scen, f"{eps:g}", lab, tr, r.logical_qubits, r.t_count_state, r.t_depth_state,
                                 r.glue_rot, r.t_per_rot, r.bd.n_tomo, r.t_count_readout])
                    exp[f"{scen}|{eps}|{lab}|{tr}"] = dict(logical_qubits=r.logical_qubits, T_count=r.t_count_state,
                                                          T_depth_upper=r.t_depth_state, rotations=r.glue_rot,
                                                          T_per_rotation=r.t_per_rot, eps_rot=r.eps_rot,
                                                          n_tomo=r.bd.n_tomo, T_count_with_readout=r.t_count_readout,
                                                          oracle_calls=r.total_oracle_calls)
    with open(os.path.join(OUT, "logical_exports.json"), "w") as f:
        json.dump(exp, f, indent=1)
    md += table(["scen.", "ε", "constants", "track", "peak logical qubits", "T-count", "T-depth (upper bd.)",
                 "arbitrary rotations", "T per rotation", "n_tomo", "T-count incl. readout"], rows)
    return md + "\n"


def figures():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return ""
    Ns = [2 ** k for k in range(8, 61, 4)]
    curves = {}
    for lab, cm in (("quantum state, A0 (opt.)", CostModel(**OPT)), ("quantum +readout, A0 (opt.)", CostModel(**OPT)),
                    ("quantum +readout, B (opt.)", CostModel(track="B", **OPT))):
        ys = []
        for N in Ns:
            m = Model(N=N, d=768, H=12)
            r = estimate(m, Norms(), Precision(eps=1e-2, eps_tomo=0.1), cm)
            ys.append((r.t_count_readout if "readout" in lab else r.t_count_state) / cm.t_rate_hz)
        curves[lab] = ys
    cl = [classical_flops(Model(N=N, d=768, H=12), "single_token_reassoc") / 1e14 for N in Ns]
    cn = [classical_flops(Model(N=N, d=768, H=12), "paper_naive") / 1e14 for N in Ns]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for lab, ys in curves.items():
        ax.loglog(Ns, ys, label=lab, lw=2)
    ax.loglog(Ns, cl, "k--", label="classical O(HNd+d²) @1e14 FLOP/s", lw=2)
    ax.loglog(Ns, cn, "k:", label="classical naive O(Nd²) (paper baseline)", lw=1.5)
    ax.set_xlabel("sequence length N"); ax.set_ylabel("wall-clock seconds (one layer, one token)")
    ax.set_title("d=768, H=12, ε=1e-2, ε_tomo=0.1 (rel.), T-rate 1e6/s")
    ax.legend(fontsize=7); ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    p = os.path.join(OUT, "fig_wallclock_vs_N.png")
    fig.savefig(p, dpi=160)
    import shutil
    shutil.copy(p, os.path.join(ROOT, "latex", "fig_wallclock_vs_N.png"))
    return "![wall clock vs N](fig_wallclock_vs_N.png)\n\n"


def main():
    md = "# Benchmark tables (generated by `src/benchmarks.py`)\n\n"
    md += ("Conventions. *Oracle calls* count uses of the input block encodings U_S, U_Wq, U_Wk, U_Wv, U_M1, U_M2 "
           "(Def. 4). **Track A0** = oracles free (QRAM + data structure assumed, unit cost). **Track A1** = QRAM "
           "lookups free but the Kerenidis–Prakash rotation arithmetic charged. **Track B** = explicit select-swap "
           "QROM loading charged. T = 4·Toffoli + (3·log2(1/ε_rot)+10)·rotations. 'optimistic' = exact amplitude "
           "amplification with known amplitudes + amplify-before-FFN schedule (reproduces the structure of Thm S12); "
           "'conservative' = fixed-point AA (amplitudes are data-dependent); 'literal S11' = no intermediate AA "
           "(Thm S11 applied to the un-amplified LN1 state). Norm regime = Table S3: α_s = √N, α_w = α_m = 1, "
           "Z_j = N, ς = ς' = 1. ε is the absolute ℓ∞ error of the output state; typical entries are 1/√d.\n\n")
    md += "## Scenario 1 — toy transformer\n\n"
    md += scenario_block("Scenario 1", Model(N=128, d=256, H=4), [1e-1, 1e-2, 1e-3], eps_tomo=0.1)
    md += "## Scenario 2 — GPT-2-small scale\n\n"
    m2 = Model(N=2048, d=768, H=12, L=12)
    md += scenario_block("Scenario 2", m2, [1e-2, 1e-3], eps_tomo=0.1)
    md += multilayer_block(m2, [1e-2, 1e-3])
    md += "## Paper headline vs ledger\n\n" + headline_block()
    md += "## Track A1/B oracle detail\n\n" + track_b_detail()
    md += "## Logical exports (bridge to physical estimates)\n\n" + export_block()
    md += "## Sensitivity and crossover\n\n" + sensitivity_block()
    md += "## Attention temperature\n\n" + faithful_block()
    md += "## Figure\n\n" + figures()
    with open(os.path.join(OUT, "benchmark_tables.md"), "w") as f:
        f.write(md)
    with open(os.path.join(OUT, "benchmark_data.json"), "w") as f:
        json.dump(DATA, f, indent=1, default=float)
    print(md)


if __name__ == "__main__":
    main()

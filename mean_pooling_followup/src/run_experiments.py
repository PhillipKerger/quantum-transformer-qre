"""Deterministic synthetic pilot; no pretrained LLM or quantum simulation."""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mean_pooling import (attention_row, block_error_certificate, cancellation_example,
                          paper_scale, transformer_row)

SEED = 20261219


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def serial(row):
    return {k: v for k, v in row.items() if not isinstance(v, np.ndarray)}


def dense_cases():
    rng = np.random.default_rng(SEED)
    rows = []
    for n in [16, 64, 256, 1024, 2048]:
        d = 32
        for repeat in range(12):
            s = rng.normal(size=(n, d)); s /= np.linalg.norm(s, axis=1)[:, None]
            weights = [rng.normal(size=(d, d)) for _ in range(3)]
            weights = [w / np.linalg.norm(w, "fro") for w in weights]
            alpha = paper_scale(s, weights[0], weights[1])
            for causal in [False, True]:
                for j in sorted({0, n // 4, n - 1}):
                    row = serial(attention_row(s, *weights, j, alpha, causal))
                    rows.append({"family": "dense_random_unit_rows", "N": n, "d": d,
                                 "repeat": repeat, "causal": causal, "query_0based": j,
                                 "alpha0": alpha, **row})
    return rows


def aligned_cases():
    rows = []
    w = np.diag([1., 0.])
    for n in [16, 64, 256, 1024, 2048]:
        s = np.tile([[-1., 0.], [1., 0.]], (n // 2, 1))
        for mode, alpha in [("paper_global", float(n)), ("standard_d2", math.sqrt(2))]:
            r = attention_row(s, w, w, w, n - 1, alpha, True)
            rows.append({"family": "balanced_rank_one", "N": n, "mode": mode,
                         "tv": r["tv"], "attention_error": r["abs_output_error"],
                         "inverse_N_bound": 2 * math.tanh(1 / (2 * n))})
    return rows


def temperature_cases():
    n = 256
    s = np.tile([[-1., 0.], [1., 0.]], (n // 2, 1))
    w = np.diag([1., 0.])
    rows = []
    for beta in [1, 2, 4, 16, 64, 128, 256, 512, 1024]:
        r = attention_row(s, w, w, w, n - 1, n, True, beta)
        rows.append({"N": n, "beta": beta, "tv": r["tv"],
                     "attention_error": r["abs_output_error"],
                     "range_tv_bound": r["range_tv_bound"],
                     "quantum_cost": "not_estimated_in_this_pilot"})
    return rows


def block_cases():
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for n in [16, 64, 256, 1024]:
        d = 16
        for repeat in range(12):
            s = rng.normal(size=(n, d)); s /= np.linalg.norm(s, axis=1)[:, None]
            weights = [rng.normal(size=(d, d)) for _ in range(3)]
            weights = [w / np.linalg.norm(w, "fro") for w in weights]
            m1, m2 = rng.normal(size=(d, 2*d)), rng.normal(size=(2*d, d))
            m1 /= np.linalg.norm(m1, 2); m2 /= np.linalg.norm(m2, 2)
            alpha = paper_scale(s, weights[0], weights[1])
            exact = transformer_row(s, *weights, m1, m2, n-1, alpha, True)
            mean = transformer_row(s, *weights, m1, m2, n-1, alpha, True, use_mean=True)
            cert = block_error_certificate(exact, m1, m2, exact["attention_error"])
            rows.append({"N": n, "d": d, "repeat": repeat,
                         "attention_error": exact["attention_error"],
                         "final_state_error": float(np.linalg.norm(exact["output"] - mean["output"])),
                         "first_centered_norm": exact["first_centered_norm"],
                         "second_centered_norm": exact["second_centered_norm"],
                         "certificate_bound": cert["bound"], "certified": cert["certified"]})
    return rows


def main():
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    dense, aligned, temperature, blocks = dense_cases(), aligned_cases(), temperature_cases(), block_cases()
    cancel = [cancellation_example(n) for n in [16, 64, 256, 1024]]
    for name, rows in [("dense_rows", dense), ("aligned_rows", aligned),
                       ("temperature_sweep", temperature), ("block_rows", blocks)]:
        write_csv(out / f"{name}.csv", rows)
    summary = {
        "seed": SEED,
        "scope": "synthetic floating-point classical pilot only; no pretrained-model quality result",
        "dense_rows": len(dense), "full_block_rows": len(blocks),
        "dense_max_tv_over_factor_bound": max(r["tv"] / r["factor_tv_bound"] for r in dense if r["factor_tv_bound"]),
        "dense_max_output_error_over_factor_bound": max(r["abs_output_error"] / r["factor_output_bound"] for r in dense if r["factor_output_bound"]),
        "dense_max_output_error_over_spectral_bound": max(r["abs_output_error"] / r["spectral_output_bound"] for r in dense if r["spectral_output_bound"]),
        "block_certificates_passed": int(sum(bool(r["certified"] and r["final_state_error"] <= r["certificate_bound"] + 1e-12) for r in blocks)),
        "block_max_final_state_error": max(r["final_state_error"] for r in blocks),
        "aligned": aligned, "temperature": temperature, "cancellation": cancel,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    p = [r for r in aligned if r["mode"] == "paper_global"]
    st = [r for r in aligned if r["mode"] == "standard_d2"]
    ns = [r["N"] for r in p]
    ax[0].loglog(ns, [r["attention_error"] for r in p], "o-", label="Paper scaling: balanced example")
    ax[0].loglog(ns, [r["inverse_N_bound"] for r in p], "--", label="Proved 2 tanh(1/(2N)) bound")
    ax[0].loglog(ns, [r["attention_error"] for r in st], "s-", label="Standard scaling (d=2)")
    ax[0].set(xlabel="Sequence length N", ylabel="Attention output L2 error", title="A. Tight inverse-N order")
    ax[0].legend(fontsize=8)
    for n in sorted({r["N"] for r in blocks}):
        rr = [r for r in blocks if r["N"] == n]
        ax[1].scatter([n]*len(rr), [r["final_state_error"] for r in rr], s=15, alpha=.65, color="#24688f")
    ax[1].set(xscale="log", yscale="log", xlabel="Sequence length N", ylabel="Final normalized state L2 error",
              title="B. Conditioned synthetic blocks")
    ax[2].semilogx([r["N"] for r in cancel], [r["final_state_trace_distance"] for r in cancel], "o-", color="#b84e43", label="Final state trace distance")
    ax[2].semilogx([r["N"] for r in cancel], [r["tv"] for r in cancel], "s-", color="#24688f", label="Attention TV distance")
    ax[2].set(xlabel="Sequence length N", ylabel="Distance", title="C. Cancellation defeats normalization")
    ax[2].legend(fontsize=8)
    fig.savefig(out / "mean_pooling_pilot.png", dpi=180)
    fig.savefig(out / "mean_pooling_pilot.pdf")
    plt.close(fig)

    lines = ["# Generated numerical pilot", "", f"Seed: {SEED}. All data are synthetic.", "",
             f"Dense attention rows: {len(dense)}; conditioned full blocks: {len(blocks)}.", "",
             "## Balanced construction: paper versus standard scaling", "",
             "| N | Paper attention error | Standard attention error (d=2) | Proved bound |", "|---:|---:|---:|---:|"]
    for r, s in zip(p, st):
        lines.append(f"| {r['N']} | {r['attention_error']:.6g} | {s['attention_error']:.6g} | {r['inverse_N_bound']:.6g} |")
    lines += ["", "## Full-block cancellation counterexample", "",
              "| N | Attention TV | Attention output error | Mean residual centered norm | Final state trace distance |",
              "|---:|---:|---:|---:|---:|"]
    for r in cancel:
        lines.append(f"| {r['N']} | {r['tv']:.6g} | {r['attention_error']:.6g} | {r['first_centered_norm_mean']:.6g} | {r['final_state_trace_distance']:.9f} |")
    lines += ["", "## Validation ratios", "",
              f"Maximum observed TV / factorized bound: {summary['dense_max_tv_over_factor_bound']:.6g}.",
              f"Maximum output error / factorized bound: {summary['dense_max_output_error_over_factor_bound']:.6g}.",
              f"Maximum output error / spectral bound: {summary['dense_max_output_error_over_spectral_bound']:.6g}.",
              f"Full-block certificates passed: {summary['block_certificates_passed']}/{len(blocks)}.",
              f"Largest final-state error among conditioned random blocks: {summary['block_max_final_state_error']:.6g}.", "",
              "No task accuracy, perplexity, pretrained-model behavior, GPU speedup, or physical resource conclusion was measured."]
    (out / "pilot_tables.md").write_text("\n".join(lines) + "\n")
    tex = [r"% Generated by src/run_experiments.py; do not hand-edit.",
           r"\newcommand{\PilotDenseRows}{" + str(len(dense)) + "}",
           r"\newcommand{\PilotBlockRows}{" + str(len(blocks)) + "}",
           r"\newcommand{\PilotCertificates}{" + str(summary["block_certificates_passed"]) + "}",
           r"\newcommand{\PilotMaxBlockError}{" + f"{summary['block_max_final_state_error']:.6g}" + "}",
           r"\newcommand{\PilotCancellationTable}{%",
           r"\begin{tabular}{rrrr}", r"\toprule",
           r"$N$ & Attention TV & Attention error & Final-state trace distance \\", r"\midrule"]
    for r in cancel:
        tex.append(f"{r['N']} & {r['tv']:.6g} & {r['attention_error']:.6g} & {r['final_state_trace_distance']:.9f}" + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}}"]
    (out / "pilot_values.tex").write_text("\n".join(tex) + "\n")
    print(json.dumps({k:v for k,v in summary.items() if k not in ["aligned", "temperature", "cancellation"]}, indent=2))


if __name__ == "__main__":
    main()

"""Rebuild the four-model comparisons offline from the numerical archives."""
import argparse
import csv
from pathlib import Path

import floors_qwen
import policies
import sweep
import validation


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def matched_policies(results):
    path = sweep.ROOT / "Phase11C/results"
    docs = [r["doc"] for r in read(path / "anchors.csv") if r["doc"] not in ("4550", "9536")]
    data = read(path / "quality.csv") + read(results / "policies.csv")
    groups = {}
    for r in data:
        if r["doc"] in docs:
            groups.setdefault((r["model"], r["policy"]), []).append(r)
    if len(groups) != 9 or len(set(docs)) != 62:
        raise ValueError("Expected six published and three supplementary policies")
    summary = []
    for rows in groups.values():
        if [r["doc"] for r in rows] != docs:
            raise ValueError("Mismatched Phase 11C targets")
        summary.append(policies.summarize(rows))
    sweep.write_csv(results / "policies_matched.csv", summary)
    sweep.write_csv(results / "policies_summary.csv",
                    [r for r in summary if r["model"] == sweep.MODEL])
    return summary


def write_comparisons(results):
    md = ["# Four-model comparisons", "",
          "Each model is compared with its own native next-token distribution. "
          "The thresholds are 0.05 for predictive total variation (TV) and "
          "0.10 nat for the increase in negative log likelihood (ΔNLL).", "",
          "## Phase 11C · Full-prefix interventions at 256 tokens", "",
          "All rows use the same 62 articles. The bounds are marginal 95% article "
          "bootstrap endpoints. Qwen includes both top-k settings without selecting a winner.", "",
          "| Model | Policy | Mean TV | TV upper | Mean ΔNLL | ΔNLL upper | Top-1 match |",
          "|---|---|---:|---:|---:|---:|---:|"]
    for row in matched_policies(results):
        name = validation.MODELS[row["model"]][0]
        md.append(f"| {name} | {row['policy']} | {row['tv']:.5f} | {row['tv_hi']:.5f} | "
                  f"{row['delta']:.5f} | {row['delta_hi']:.5f} | {row['agree']:.2%} |")
    md.extend(["", "## Phase 11D · Final-position sampling", "",
               "All entries below are simultaneous 95% upper endpoints. We paired the "
               "articles across models, lengths and budgets and recomputed each table "
               "separately. Each article contributes two targets and two trials per target."])
    tex = []
    for suffix, title in [("", "All three lengths"), ("_short", "Shorter contexts")]:
        rows = read(results / f"joint_upper{suffix}.csv")
        docs, family = rows[0]["docs"], 6 * len(rows)
        md.extend(["", f"### {title} · {docs} articles and {family} means", "",
                   "| Model | N | 64 · TV | 64 · ΔNLL | 435 · TV | 435 · ΔNLL | "
                   "15,625 · TV | 15,625 · ΔNLL |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
        tex.extend([r"\begin{table}[htbp]", r"\centering\scriptsize\setlength{\tabcolsep}{3pt}",
                    r"\caption{Final-position sampling on " + docs + r" shared articles. "
                    r"Simultaneous 95\% upper endpoints over " + str(family) + r" means.}",
                    r"\begin{tabular}{lrrrrrrr}", r"\toprule",
                    r" & & \multicolumn{2}{c}{64 draws} & \multicolumn{2}{c}{435 draws}"
                    r" & \multicolumn{2}{c}{15,625 draws}\\",
                    r"Model & $N$ & TV & $\Delta$NLL & TV & $\Delta$NLL & TV & $\Delta$NLL\\",
                    r"\midrule"])
        for row in rows:
            cells = [validation.MODELS[row["model"]][0], row["N"]]
            for k in sweep.SHOTS:
                cells.extend(f"{float(row[f'{m}_{k}']):.5f}" for m in ("tv", "delta"))
            md.append("| " + " | ".join(cells) + " |")
            tex.append(" & ".join(cells) + r"\\")
        tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    md.extend(["", "The [Phase 12 held-out table](validation.md) uses 64 other articles "
               "and marginal intervals at 435 draws."])
    (results / "comparisons.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (results / "sweep.tex").write_text("\n".join(tex), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    results = parser.parse_args().results
    validation.generate(results)
    sweep.summarize(results)
    floors_qwen.generate(results)
    write_comparisons(results)

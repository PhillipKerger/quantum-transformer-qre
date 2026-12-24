"""Build the paired PG-19 tables and Gemma timing summary after report.py.

Each model scores 16 of its own tokens per book. All contrasts and intervals
are within a model. The paired CSV uses Qwen's conventions for signed NLL
changes, with norm_nll naming exact normalized softmax explicitly.
"""
import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))

from qwen_5090.scale.design import GRID, LENGTHS, SWEEP
from qwen_5090.scale.summarize import require, timings, write

QWEN = HERE.parent / "qwen_5090/scale"
CONTRASTS = ("delta_native", "mean_minus_exact", "linear_minus_exact",
             "tv_native", "tv_mean", "tv_linear")


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check_pairing(results):
    qwen = [(r["book_id"], r["endpoint"]) for r in read(QWEN/"books.csv") if r["split"] == "test"]
    anchors = [(r["book_id"], r["qwen_endpoint"]) for r in read(results/"anchors.csv")
               if r["split"] == "test"]
    audit = json.loads((results/"bootstrap.json").read_text())
    require(len(qwen) == 32 and qwen == anchors and audit["books"] == [k for k, _ in qwen],
            "Expected the same PG-19 books and Qwen reference endpoints")
    require(tuple(audit["lengths"]) == LENGTHS, "Expected all seven lengths")


def indexed(path, *fields):
    rows = read(path)
    data = {(int(r["n"]), *(r[f] for f in fields)): r for r in rows}
    require(len(data) == len(rows), f"Duplicate setting in {path}")
    return data


def number(row, field):
    x = float(row[field])
    require(isfinite(x), f"Missing or invalid {field} at {row['n']} {row['mode']}")
    return x


def normalized(model, n, row):
    out = dict(model=model, n=n, books=int(row["books"]), targets=int(row["targets"]),
               native_nll=number(row, "native_nll"), norm_nll=number(row, "nll"),
               mean_nll=number(row, "mean_nll"), linear_nll=number(row, "linear_nll"),
               match_linear=number(row, "match_linear"))
    require(out["books"] == 32 and out["targets"] == 512, "Expected 32 books with 16 targets each")
    for field in CONTRASTS:
        for suffix in ("", "_lo", "_hi", "_joint_lo", "_joint_hi"):
            if field+suffix in row:
                out[field+suffix] = number(row, field+suffix)
    for field, lhs, rhs in (("delta_native", "norm_nll", "native_nll"),
                            ("mean_minus_exact", "mean_nll", "norm_nll"),
                            ("linear_minus_exact", "linear_nll", "norm_nll")):
        require(isclose(out[field], out[lhs]-out[rhs], abs_tol=1e-10),
                f"NLL contrast mismatch for {model} at {n}")
    return out


def lengths(gemma, qwen):
    rows = []
    tex = [r"% Same 32 books. N and NLL use each model's tokenizer.",
           r"% TV and top-1 agreement are relative to that model's normalized softmax.",
           r"\begingroup\small\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{rrrrrrr}", r"\toprule",
           r"$N$ & Native NLL & Norm NLL & Native TV & Mean TV & Taylor TV & Taylor top-1 \\"]
    for model, family, data in (("Qwen3-4B-Base", "Qwen", qwen), ("Gemma 4 E4B", "Gemma", gemma)):
        tex += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\textbf{{{model}}} "
                rf"(NLL in nats per {family} token)}} \\"]
        for n in LENGTHS:
            r = normalized(model, n, data[n, "norm"])
            rows.append(r)
            tex.append(f"{n} & {r['native_nll']:.3f} & {r['norm_nll']:.3f} & "
                       f"{r['tv_native']:.4f} & {r['tv_mean']:.5f} & {r['tv_linear']:.5f} & "
                       f"{100*r['match_linear']:.2f}" + r"\% \\")
    return rows, tex


def sweep(gemma, costs):
    labels = {k: f"{int(k[1:])/1000:g}" for k in GRID if k.startswith("t")}
    labels.update(norm="Norm", native="1", geo25="G25", geo50="G50", geo75="G75")
    tex = [r"% Gemma 4 E4B. Delta NLL is exact minus native, in nats per Gemma token.",
           r"% U gives joint 95\% upper limits. Linear TV uses the positivity guard when needed.",
           r"% Costs are conditional median log10 loader CCX counts per final-query row.",
           r"\begingroup\small\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{rlrrrrrrr}", r"\toprule",
           r"\multicolumn{7}{c}{} & \multicolumn{2}{c}{Loader cost ($\log_{10}$ CCX)} \\",
           r"\cmidrule(lr){8-9}",
           r"$N$ & Scale & $\Delta$NLL & $U$ & Native TV & $U$ & Linear TV & Local & Global \\"]
    for n in SWEEP:
        tex.append(r"\midrule")
        for mode in GRID:
            q = gemma[n, mode]
            require(int(q["books"]) == 32 and int(q["targets"]) == 512, "Incomplete sweep")
            values = [number(q, name) for name in ("delta_native", "delta_native_joint_hi",
                                                   "tv_native", "tv_native_joint_hi", "tv_linear")]
            fields = [str(n), labels[mode], *(f"{x:.4f}" for x in values[:4]), f"{values[4]:.5f}"]
            for group, width, keys in (("local", 256, min(n, 512)), ("global", 512, n)):
                c = costs[n, mode, group]
                require(int(c["books"]) == 32 and int(c["head_dim"]) == width
                        and int(c["keys"]) == keys, f"Invalid {group} cost at {n} {mode}")
                fields.append(f"{number(c, 'log10_loader_ccx_median'):.2f}")
            tex.append(" & ".join(fields) + r" \\")
    return tex


def tables(results):
    check_pairing(results)
    gemma = indexed(results/"quality.csv", "mode")
    paired, length_tex = lengths(gemma, indexed(QWEN/"results/quality.csv", "mode"))
    sweep_tex = sweep(gemma, indexed(results/"resources.csv", "mode", "group"))
    timings(results)
    write(results/"paired_lengths.csv", paired)
    for name, lines in (("lengths.tex", length_tex), ("sweep.tex", sweep_tex)):
        lines += [r"\bottomrule", r"\end{tabular}", r"\endgroup", ""]
        (results/name).write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE/"results")
    tables(p.parse_args().results)

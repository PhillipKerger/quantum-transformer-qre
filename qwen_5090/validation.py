"""Replay the Phase 12 validation table and append the Qwen3-4B-Base row."""
import argparse
import csv
from pathlib import Path

import numpy as np


ORIGINAL = Path(__file__).resolve().parents[1] / "Phase12" / "validation"
MODELS = {
    "pythia": ("Pythia-160M", 12, 12),
    "opt": ("OPT-125M", 12, 12),
    "smol": ("SmolLM2-135M", 30, 9),
    "qwen3_4b": ("Qwen3-4B-Base", 36, 32),
}
FIELDS = (
    "model delta lo hi TV loTV hiTV agreement pass rows old_gtN new_gtN "
    "old_sqrt_gtN new_sqrt_gtN improved median_log10_gain"
).split()
BOOT = np.random.default_rng(20261227).integers(64, size=(10000, 64))


def summarize(model, archive, docs):
    _, layers, heads = MODELS[model]
    if (docs.shape != (64, 3) or len(set(docs[:, 1])) != 64
            or not np.array_equal(archive["docs"], docs)):
        raise ValueError(f"{model}: articles or target offsets differ from Phase 12")
    pred, bounds = archive["pred"], archive["bounds"]
    if (pred.shape != (64, 2, 3) or not np.isfinite(pred).all()
            or not np.isin(pred[..., 2], [0, 1]).all()
            or not ((0 <= pred[..., 1]) & (pred[..., 1] <= 1)).all()):
        raise ValueError(f"{model}: invalid paired predictions")
    if bounds.shape != (64, layers, heads, 3) or not np.isfinite(bounds).all():
        raise ValueError(f"{model}: invalid bounds")
    norm, capped, exact = np.moveaxis(bounds, -1, 0)
    if (np.any(capped > norm + 1e-8) or np.any(capped < exact - 1e-8)
            or np.any(exact > 1e-8) or np.any(exact < -np.log(256) - 1e-8)):
        raise ValueError(f"{model}: inconsistent rejection bounds")

    # Pair the two interventions before resampling whole articles.
    x = pred.mean(axis=1)
    ci = np.quantile(x[BOOT].mean(axis=1), [.025, .975], axis=0)
    passed = int(ci[1, 0] <= .10 and ci[1, 1] <= .05)
    # Bounds store ln(G/N). Compare G and sqrt(G) with N in log space.
    counts = [(v > limit).sum() for limit in (0, np.log(256)) for v in (norm, capped)]
    row = [model, x[:, 0].mean(), *ci[:, 0], x[:, 1].mean(), *ci[:, 1],
           x[:, 2].mean(), passed, norm.size, *counts, (capped < norm - 1e-8).sum(),
           np.median(norm - capped) / np.log(10)]
    return dict(zip(FIELDS, row, strict=True))


def replay():
    with np.load(ORIGINAL / "pythia.npz") as first:
        docs = first["docs"]
    with (ORIGINAL / "validation.csv").open(newline="") as f:
        expected = list(csv.DictReader(f))
    rows = []
    for model, old in zip(("pythia", "opt", "smol"), expected, strict=True):
        with np.load(ORIGINAL / f"{model}.npz") as archive:
            row = summarize(model, archive, docs)
        if old["model"] != model or any(
            not np.isclose(row[k], float(old[k]), atol=1e-12, rtol=0) for k in FIELDS[1:]
        ):
            raise ValueError(f"{model}: could not reproduce Phase 12 validation.csv")
        rows.append(row)
    return docs, rows


def tables(rows):
    md = [
        "# Phase 12 held-out check at 256 tokens", "",
        "Each model used the same 64 articles and target offsets. We averaged two "
        "final-position simulations per article with 435 draws per query head per layer. "
        "Intervals are marginal 95% percentile limits from 10,000 article resamples. "
        "Both upper limits must meet their respective thresholds.", "",
        "| Model | ΔNLL in nats (limit 0.10) | Predictive TV (limit 0.05) | Greedy agreement |",
        "|---|---|---|---|",
    ]
    tex = [
        r"\begin{table}[htbp]", r"\centering\small",
        r"\caption{Held-out predictions at 256 tokens and 435 draws per head. "
        r"Upper limits are marginal 95\% bootstrap endpoints over 64 articles.}",
        r"\label{tab:phase12-qwen-validation}", r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"Model & $\Delta$NLL & Upper & TV & Upper & Top-1 match\\", r"\midrule",
    ]
    for r in rows:
        name = MODELS[r["model"]][0]
        md.append(f"| {name} | {r['delta']:.5f} [{r['lo']:.5f}, {r['hi']:.5f}] | "
                  f"{r['TV']:.5f} [{r['loTV']:.5f}, {r['hiTV']:.5f}] | {r['agreement']:.2%} |")
        tex.append(f"{name} & {r['delta']:.5f} & {r['hi']:.5f} & {r['TV']:.5f} & "
                   f"{r['hiTV']:.5f} & {100 * r['agreement']:.2f}" + r"\%\\")
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    md.extend(["", "## Access sensitivity", "",
               "Counts compare the centered norm bound with the capped block bound on native rows.",
               "", "| Model | Rows | G > N (norm → capped) | √G > N (norm → capped) |",
               "|---|---:|---:|---:|"])
    for r in rows:
        md.append(f"| {MODELS[r['model']][0]} | {r['rows']:,} | {r['old_gtN']:,} → "
                  f"{r['new_gtN']:,} | {r['old_sqrt_gtN']:,} → {r['new_sqrt_gtN']:,} |")
    return "\n".join(md) + "\n", "\n".join(tex) + "\n"


def generate(results):
    docs, rows = replay()
    with np.load(results / "qwen3_4b_validation.npz") as archive:
        rows.append(summarize("qwen3_4b", archive, docs))
    md, tex = tables(rows)
    with (results / "validation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (results / "validation.md").write_text(md, encoding="utf-8")
    (results / "validation.tex").write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    generate(parser.parse_args().results)

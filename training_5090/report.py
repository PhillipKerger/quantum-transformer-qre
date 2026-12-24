"""CPU-only checks, paired summaries and LaTeX tables from the numerical archives."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = ("standard", "guo", "mean", "taylor")
EVAL = (*TRAIN, "projected")
SYNTH = ("standard", "guo", "mean", "projected")
TASKS = ("recall", "paired", "aligned", "count", "lm")
SEEDS = (1701, 1702, 1703)
NAMES = dict(standard="Standard", guo="Guo", mean="Mean", taylor="Taylor", projected="Projected",
             recall="Sequential", paired="Paired", aligned="Aligned", count="Counting")


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        out = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def summarize(results, tasks=TASKS, output=None):
    output = results if output is None else output
    runs, trace, metrics, diag, precision = [], [], [], [], []
    aggregate = defaultdict(list)
    init, order, lm = {}, {}, {}
    test = json.loads((HERE/"corpus.json").read_text())["splits"]["test"]
    article_sizes = np.diff(test["starts"]+[test["tokens"]])
    for task in tasks:
        language = task == "lm"
        for train in TRAIN if language else SYNTH:
            for seed in SEEDS:
                key = f"{task}_{train}_{seed}"
                with np.load(results/"raw"/f"{key}.npz", allow_pickle=False) as f:
                    a = dict(f)
                r = json.loads(str(a["run"]))
                ids = dict(task=task, trained=train, seed=seed)
                check((r["task"], r["mode"], r["seed"]) == (task, train, seed), key)
                check(r["init_sha256"] == init.setdefault((task, seed), r["init_sha256"]),
                      "Unpaired initialization")
                check(r["tokens"] == (100663296 if language else 10485760), "Token budget")
                check(r["steps"] == (6144 if language else 1536), "Update count")
                check(r["final_sha256"] != r["init_sha256"], "No learning")
                if language:
                    check(r["order_sha256"] == order.setdefault(seed, r["order_sha256"]),
                          "Unpaired training examples")
                runs.append(dict(**ids, **{k: r[k] for k in ("parameters", "steps", "tokens",
                    "train_seconds", "peak_gib", "init_sha256", "final_sha256")},
                    order_sha256=r.get("order_sha256"), eval_seconds=float(a["eval_seconds"]),
                    eval_peak_gib=float(a["peak_gib"]), tokens_per_second=r["tokens"]/r["train_seconds"]))
                trace.extend(dict(**ids, **log) for log in r["history"])
                check(tuple(a["modes"]) == EVAL, "Inference order")
                check(tuple(a["lengths"]) == ((256,) if language else (64, 128, 256, 512, 1024)),
                      "Length coverage")
                check(np.isfinite(a["precision"]).all(), "Precision")
                for mode, row in zip(EVAL, a["precision"], strict=True):
                    precision.append(dict(**ids, inference=mode, **dict(zip(a["checks"], row, strict=True))))
                for n in a["lengths"]:
                    v, d = a[f"values_{n}"], a[f"diags_{n}"]
                    docs, counts = a[f"doc_{n}"], a[f"sizes_{n}"]
                    check(v.shape == (5, len(counts), 6) and np.isfinite(v).all(), "Quality")
                    check(d.shape == (5, 10 if language else 3, 8 if language else 4, 9)
                          and np.isfinite(d).all(), "Diagnostics")
                    check(tuple(a["fields"]) == ("loss", "correct", "tv_trained", "match_trained",
                                                 "tv_guo", "match_guo"), "Fields")
                    check(np.all(v[..., 0] >= 0) and np.all(v[..., 1:] >= 0) and
                          np.all(v[..., 1:] <= counts[None, :, None]*(1+1e-6)), "Probability range")
                    self_row, guo = EVAL.index(train), EVAL.index("guo")
                    for ix, col in ((self_row, 2), (guo, 4)):
                        check((v[ix, :, col] == 0).all() and
                              (v[ix, :, col+1] == counts).all(), "Self comparison")
                    if language:
                        np.testing.assert_array_equal(np.bincount(docs, counts), article_sizes)
                        totals = np.zeros((5, len(article_sizes), 6))
                        for m in range(5):
                            np.add.at(totals[m], docs, v[m])
                        lm[train, seed] = totals
                    else:
                        check(len(counts)==2048 and (counts == 1).all(), "Synthetic examples")
                    means = v.sum(1)/counts.sum()
                    for m, mode in enumerate(EVAL):
                        fields = dict(**ids, inference=mode, n=int(n))
                        loss, acc, tv, match, gt, gm = means[m]
                        record = dict(**fields, observations=counts.sum(), nll=loss, accuracy=acc,
                                      delta_nll=loss-means[self_row, 0], tv_trained=tv, match_trained=match,
                                      tv_guo=gt, match_guo=gm)
                        metrics.append(record)
                        aggregate[task, train, mode, int(n)].append(record)
                        diag.append(dict(**fields, **dict(zip(a["diagnostics"],
                                    d[m].astype(float).mean((0, 1)), strict=True))))
    summary = []
    for (task, train, mode, n), group in aggregate.items():
        check(len(group) == 3, "Seed coverage")
        rec = dict(task=task, trained=train, inference=mode, n=n, observations=group[0]["observations"])
        for field in ("nll", "accuracy", "delta_nll", "tv_trained", "match_trained", "tv_guo", "match_guo"):
            vals = [r[field] for r in group]
            rec.update({field: np.mean(vals), field+"_min": min(vals), field+"_max": max(vals)})
        if task == "lm":
            rec["perplexity"] = math.exp(rec["nll"])
        summary.append(rec)
    for name, records in (("runs", runs), ("learning", trace), ("precision", precision),
                          ("metrics", metrics), ("diagnostics", diag), ("summary", summary)):
        write(output/f"{name}.csv", records)
    if "lm" in tasks:
        paired(output, lm, article_sizes)
    return summary


def paired(results, lm, counts):
    """Paired whole-article resampling, holding the three training seeds fixed."""
    b = len(counts)
    rng = np.random.default_rng(1704)
    freq = np.stack([np.bincount(row, minlength=b) for row in rng.integers(b, size=(10000, b))])
    comparisons = []
    def scores(train, mode):
        return np.stack([lm[train, seed][EVAL.index(mode)] for seed in SEEDS])
    def report(name, x):
        arr = x.mean(0)
        boot = (freq@arr)/(freq@counts)
        lo, hi = np.quantile(boot, [.025, .975])
        row = dict(comparison=name, estimate=arr.sum()/counts.sum(), lo=lo, hi=hi)
        row.update({f"seed_{seed}": x[i].sum()/counts.sum() for i, seed in enumerate(SEEDS)})
        comparisons.append(row)
    for tr in ("guo", "mean", "taylor"):
        report(tr+" vs standard, native NLL", scores(tr,tr)[:,:,0]-scores("standard","standard")[:,:,0])
    for alt in ("mean", "taylor", "standard", "projected"):
        report("guo trained, "+alt+" minus guo NLL", scores("guo",alt)[:,:,0]-scores("guo","guo")[:,:,0])
        report("guo trained, "+alt+" TV", scores("guo",alt)[:,:,2])
    write(results/"paired.csv", comparisons)


def tables(results, summary):
    data = {(r["task"], r["trained"], r["inference"], r["n"]): r for r in summary}
    end = [r"\bottomrule", r"\end{tabular}", ""]
    lang = [r"% Test NLL in nats/token, averaged over three seeds. Rows show training law.",
            r"\begin{tabular}{lrrrrr}", r"\toprule",
            "Training " + "".join(" & "+NAMES[m] for m in EVAL) + r" \\", r"\midrule"]
    for tr in TRAIN:
        row = [NAMES[tr]]
        for inf in EVAL:
            value = data["lm",tr,inf,256]["nll"]
            row.append(f"{value:.5f}")
        lang.append(" & ".join(row)+r" \\")
    synth = [r"% Test accuracy (\%) averaged over three seeds under the training law.",
             r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Task & Attention & 64 & 128 & 256 & 512 & 1024 \\", r"\midrule"]
    for task in TASKS[:-1]:
        if task != TASKS[0]:
            synth.append(r"\midrule")
        for tr in SYNTH:
            row = [NAMES[task], NAMES[tr]]
            for n in (64,128,256,512,1024):
                value = data[task,tr,tr,n]["accuracy"]*100
                row.append(f"{value:.2f}")
            synth.append(" & ".join(row)+r" \\")
    for name, lines in (("language", lang), ("retrieval", synth)):
        (results/f"{name}.tex").write_text("\n".join(lines+end), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE/"results")
    args = p.parse_args()
    rows = summarize(args.results)
    tables(args.results, rows)

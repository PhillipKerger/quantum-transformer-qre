"""CPU analysis of spectral checks and per-query conditional preparation costs."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .report import HERE, TASKS, SEEDS, NORMS, laws, write
else:
    from report import HERE, TASKS, SEEDS, NORMS, laws, write
    sys.path.insert(0, str(HERE.parent))

from qwen_5090.scale.resources import centered, EPS
from scale_aware.src.scale_cost import estimate


def direct(folder):
    """Independent CPU FP64 checks at fixed, previously fitted weights."""
    with (folder/"direct.csv").open() as f:
        data = list(csv.DictReader(f))
    result = []
    if len(data) != 2*3*60*3:
        raise ValueError("Missing direct eigensolve rows")
    for mode in ("SS","SF"):
        for rule in ("exact","estimate","taylor"):
            items = [r for r in data if r["trained"]==mode and r["rule"]==rule]
            if [(int(r["seed"]),int(r["article"])) for r in items] != [(s,i) for s in SEEDS for i in range(60)]:
                raise ValueError("Direct audit article layout mismatch")
            if any(int(r["targets"])!=256 for r in items):
                raise ValueError("Direct audit requires full windows")
            loss = np.mean([float(r["nll"]) for r in items])
            if rule == "exact":
                base = loss
            result.append(dict(trained=mode, rule=rule, articles=60, seeds=3, targets=len(items)*256,
                               nll=loss, delta_exact=loss-base,
                               mean_tv=np.mean([float(r["tv"]) for r in items]),
                               max_tv=max(float(r["max_tv"]) for r in items),
                               flips=sum(int(r["flips"]) for r in items)))
    return result


def summarize(folder, tasks):
    runs, errors, rows, costs = [], [], [], []
    for task in tasks:
        width = 64 if task == "lm" else 32
        for mode in laws(task):
            data, precision = [], []
            for seed in SEEDS:
                path = folder/"raw"/f"{task}_{mode}_{seed}.npz"
                with np.load(path, allow_pickle=False) as f:
                    log = json.loads(str(f["run"]))
                    run = {k:log[k] for k in ("task","mode","seed","parameters","tokens","steps",
                           "train_seconds","peak_gib","init_sha256","final_sha256")}
                    run.update(order_sha256=log.get("order_sha256",""),
                               reused_control=int(mode in ("guo","mean","standard")),
                               eval_seconds=float(f["eval_seconds"]), eval_peak_gib=float(f["peak_gib"]))
                    runs.append(run)
                    if mode == "mean":
                        continue
                    data.append(f["rows"])
                    diag = f["diagnostics"].tolist()
                    if mode in NORMS[1:]:
                        precision.append([f[key].ravel() for key in
                                          ("input2_error","weight2_error","exact_swap_tv")])
            if precision:
                row = dict(task=task, trained=mode, sequences=len(precision))
                for key, values in zip(("input2", "weight2", "exact_swap_tv"), zip(*precision)):
                    values = np.concatenate(values)
                    row.update({key+"_count":len(values), key+"_min":values.min(),
                                key+"_mean":values.mean(), key+"_p95":np.percentile(values,95),
                                key+"_max":values.max()})
                errors.append(row)
            if not data:
                continue
            stacked = np.stack(data)
            if not np.isfinite(stacked).all():
                raise ValueError(f"Invalid diagnostics for {task}, {mode}")
            metrics = dict(zip(diag, stacked.reshape(-1, len(diag)).T, strict=True))
            meta = dict(task=task, trained=mode, n=256, width=width, rows=len(metrics["beta"]))
            row = meta.copy()
            for k, v in metrics.items():
                row[k+"_mean"] = v.mean()
                row[k+"_max"] = v.max()
                row[k+"_median"] = np.median(v)
            if mode in NORMS and (row["score_l2_max"]>1.0001 or row["negative_linear_max"]):
                raise ValueError("Normalized row outside contract")
            rows.append(row)

            raw = estimate(256, metrics["beta"], metrics["raw_logZ"], EPS, route="LCU")
            center = centered(256, metrics["B"], metrics["logZ_lower"], metrics["logZ"], width)
            budget = dict(**meta, eps=EPS)
            for k, v in dict(beta=metrics["beta"], matrix_degree=raw["degree"],
                             matrix_log10_calls=raw["log10_calls_fixed"], B=metrics["B"],
                             centered_degree=center["degree"],
                             centered_log10_calls=center["log10_calls"],
                             centered_log10_loader_ccx=center["log10_loader_ccx"]).items():
                if not np.isfinite(v).all():
                    raise ValueError("Nonfinite resource estimate")
                budget[k+"_median"] = np.median(v)
                budget[k+"_p95"] = np.percentile(v,95)
            costs.append(budget)
    return runs, errors, rows, costs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE/"results")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = p.parse_args()
    data = summarize(args.results, args.tasks)
    if "lm" in args.tasks and (args.results/"direct.csv").is_file():
        write(args.results/"direct_summary.csv", direct(args.results))
    for stem, rows in zip(("runs", "precision", "diagnostics", "resources"), data):
        write(args.results/(stem+".csv"), rows)
        print(stem, len(rows))
    for task in args.tasks:
        runs = [row for row in data[0] if row["task"]==task]
        print(task, "new training seconds", round(sum(r["train_seconds"] for r in runs
                    if not r["reused_control"]), 2),
              "eval seconds", round(sum(r["eval_seconds"] for r in runs),2))

"""Validate the full Guo grid and rebuild the numerical tables with NumPy."""
import argparse
import csv
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from guo_5090.plan import (DEPTHS, N_AUDIT, N_TEST, PLAN, SEEDS, TASKS, TRAIN,
                           WIDTHS, design, key)

MODES = ("guo", "mean", "taylor", "standard")


def probabilities(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    return np.exp(logp), logp


def tv(p, q):
    return .5 * np.abs(p-q).sum(-1)


def scores(meta, data):
    p, logp = probabilities(data["logits"])
    a, _ = probabilities(data["audit_logits"])
    pred = p.argmax(-1)
    native = MODES.index(meta["train"])
    for j, mode in enumerate(MODES):
        delta = tv(p[:, j], p[:, 0])
        precision = tv(p[:len(a), j], a[:, j])
        yield dict(**meta, inference=mode,
                   accuracy=(pred[:, j] == data["labels"]).mean(),
                   nll=-logp[np.arange(len(p)), j, data["labels"]].mean(),
                   tv_to_guo=delta.mean(), max_tv_to_guo=delta.max(),
                   flip_to_guo=(pred[:, j] != pred[:, 0]).mean(),
                   tv_to_native=tv(p[:, j], p[:, native]).mean(),
                   flip_to_native=(pred[:, j] != pred[:, native]).mean(),
                   precision_tv=precision.mean(), max_precision_tv=precision.max(),
                   precision_flip=(pred[:len(a), j] != a[:, j].argmax(-1)).mean())


def sensitivity(meta, data):
    # The initial model is shared. Count it once.
    for prefix in (("init_", "") if meta["train"] == "guo" else ("",)):
        stats = data[prefix+"stats"]
        cols = dict(zip(data["columns"], stats.transpose(2, 0, 1), strict=True))
        p, _ = probabilities(data["init_logits" if prefix else "audit_logits"])
        for j, mode in enumerate(MODES[1:], 1):
            trace = cols[mode+"_trace_last"][:, -1]
            worst = trace.argmax()
            infid = cols[mode+"_infidelity_mean"][:, -1]
            delta = tv(p[:, j], p[:, 0])
            row = {**meta, "train": "initial" if prefix else meta["train"]}
            row.update(inference=mode, tv_to_guo=delta.mean(), max_tv_to_guo=delta.max(),
                       flip_to_guo=(p[:, j].argmax(-1) != p[:, 0].argmax(-1)).mean(),
                       l2=cols[mode+"_l2_last"][:, -1].mean(),
                       trace=trace.mean(), max_trace=trace.max(),
                       fidelity=1-np.mean(trace**2), infidelity=np.mean(trace**2),
                       final_rows_l2=cols[mode+"_l2_mean"][:, -1].mean(),
                       final_rows_trace=cols[mode+"_trace_mean"][:, -1].mean(),
                       final_rows_infidelity=infid.mean(),
                       max_all_trace=cols[mode+"_trace_max"].max(),
                       max_all_l2=cols[mode+"_l2_max"].max(),
                       guo_max_abs_score=cols["guo_max_abs_score"].max(),
                       guo_max_tv_uniform=cols["guo_row_tv_max"].max(),
                       min_denominator=cols["denominator"].min(),
                       max_denominator=cols["denominator"].max(),
                       worst_final_episode=worst)
            for which, name in [("guo", "guo"), ("swap", mode)]:
                for g in ("gamma1", "gamma2"):
                    minimum = cols[name+"_"+g+"_min"].min(axis=1)
                    row[which+"_"+g+"_min"] = minimum.min()
                    row[which+"_"+g+"_at_worst_episode"] = minimum[worst]
            for metric in ("fixed_tv_max", "fixed_attn_l2_max", "fixed_hidden_l2_max"):
                row[metric] = cols[mode+"_"+metric].max() if mode != "standard" else ""
            yield row


def load(path, job):
    name = key(*job)
    record = json.loads((path/(name+".json")).read_text())
    buf = (path/(name+".npz")).read_bytes()
    if record["scores_sha256"] != hashlib.sha256(buf).hexdigest():
        raise ValueError(f"Corrupt archive at {name}")
    if tuple(record[k] for k in ("task", "width", "depth", "seed", "law")) != job:
        raise ValueError(f"Unexpected run at {name}")
    if (record["plan"] != [list(row) for row in PLAN] or
            record["steps"] != sum(n for n, _, _ in PLAN) or
            record["init_sha256"] == record["final_sha256"]):
        raise ValueError(f"Invalid training at {name}")
    with np.load(io.BytesIO(buf), allow_pickle=False) as data:
        pack = dict(data)
    classes = 16 if job[0] == "recall" else 8
    if (tuple(pack["laws"]) != MODES or len(set(pack["columns"])) != len(pack["columns"])
            or pack["labels"].max() >= classes):
        raise ValueError(f"Unexpected labels at {name}")
    shapes = {"labels": (N_TEST,), "logits": (N_TEST, len(MODES), classes),
              "audit_logits": (N_AUDIT, len(MODES), classes),
              "init_logits": (N_AUDIT, len(MODES), classes),
              "stats": (N_AUDIT, job[2], len(pack["columns"])),
              "init_stats": (N_AUDIT, job[2], len(pack["columns"]))}
    for k, shape in shapes.items():
        if pack[k].shape != shape or not np.isfinite(pack[k]).all():
            raise ValueError(f"Invalid {k} at {name}")
    return record, pack


def run(path):
    predictions, dynamics, records = [], [], []
    starts, heldout = {}, {}
    for job in design():
        task, width, depth, seed, train = job
        record, data = load(path, job)
        stamp = (record["init_sha256"], record["parameters"])
        if starts.setdefault(job[:-1], stamp) != stamp:
            raise ValueError("Unmatched initialization")
        identity = (record["test_sha256"], data["labels"].tobytes())
        if heldout.setdefault(task, identity) != identity:
            raise ValueError("Different test data within a task")
        meta = dict(task=task, width=width, depth=depth, seed=seed, train=train)
        predictions.extend(scores(meta, data))
        dynamics.extend(sensitivity(meta, data))
        records.append(record)
    if len({r["source_sha256"] for r in records}) != 1:
        raise ValueError("Mixed study versions")
    return predictions, dynamics, records


def summarize(predictions, dynamics):
    cells = defaultdict(list)
    def cell(r):
        return (r["task"], r["width"], r["depth"], r["train"])
    swaps = {(cell(r), r["seed"], r["inference"]): r for r in dynamics}
    for row in predictions:
        cells[cell(row)].append(row)
    for k, rows in cells.items():
        result = dict(zip(("task", "width", "depth", "train"), k, strict=True))

        def collect(name, values):
            if len(values) != len(SEEDS):
                raise ValueError(f"Expected three seeds at {k}")
            result[name] = np.mean(values)
            result[name+"_min"] = min(values)
            result[name+"_max"] = max(values)

        native = [r for r in rows if r["train"] == r["inference"]]
        for name in ("accuracy", "nll"):
            collect(name, [r[name] for r in native])
        for mode in MODES:
            subset = [r for r in rows if r["inference"] == mode]
            collect(mode+"_accuracy", [r["accuracy"] for r in subset])
            collect(mode+"_precision_tv", [r["precision_tv"] for r in subset])
            if mode == "guo":
                continue
            for name in ("trace", "l2", "tv_to_guo", "infidelity", "flip_to_guo"):
                collect(mode+"_"+name, [swaps[k, seed, mode][name] for seed in SEEDS])
        yield result


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def tables(grid, records):
    out = ["# Depth and width in the single-head Guo block", "",
           "Each cell averages three separate training runs. Native accuracy shows the",
           "three-seed range in brackets. The frozen Guo column uses **standard-trained**",
           "weights with only the attention law changed. All three accuracies use the same",
           "2,048 examples at length 256, evaluated in FP32.", "",
           "The last four columns use **Guo-trained** weights on the 32-example FP64",
           "audit. D measures final-query pure-state trace distance and TV compares",
           "predictive distributions. Both compare a full replacement rollout to exact Guo.",
           "See [the protocol](../methods.md) and [all seed ranges](grid.csv).", ""]
    cells = {(r["task"], r["width"], r["depth"], r["train"]): r for r in grid}
    def acc(r):
        return f'{r["accuracy"]:.2%} [{r["accuracy_min"]:.2%}, {r["accuracy_max"]:.2%}]'
    for task, title in zip(TASKS, ("Aligned recall", "Counting"), strict=True):
        out += [f"## {title}", "",
                "| Width | Layers | Standard | Guo | Frozen Guo | Mean D | Taylor D | Mean TV | Taylor TV |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for d in WIDTHS:
            for depth in DEPTHS:
                g, s = (cells[task, d, depth, law] for law in TRAIN)
                out.append(f'| {d} | {depth} | {acc(s)} | {acc(g)} | {s["guo_accuracy"]:.2%} | '
                           f'{g["mean_trace"]:.3g} | {g["taylor_trace"]:.3g} | '
                           f'{g["mean_tv_to_guo"]:.3g} | {g["taylor_tv_to_guo"]:.3g} |')
        out.append("")
    elapsed = sum(r["seconds"] for r in records)
    peak = max(r["peak_gib"] for r in records)
    out += [f'The {len(records)} runs totaled {elapsed/60:.1f} minutes of measured run time on',
            f'{records[0]["gpu"]}. Peak allocated device memory was {peak:.2f} GiB.',
            "These timings exclude the pilot, process startup and cleanup between runs.", ""]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE/"results")
    path = parser.parse_args().results
    predictions, dynamics, records = run(path)
    grid = list(summarize(predictions, dynamics))
    save(path/"scores.csv", predictions)
    save(path/"sensitivity.csv", dynamics)
    save(path/"grid.csv", grid)
    (path/"tables.md").write_text(tables(grid, records), encoding="utf-8")
    print("Checked", len(records), "runs and", len(grid), "training cells")


if __name__ == "__main__":
    main()

"""Check the paired archives and generate the manuscript tables on CPU."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .design import LENGTHS, SWEEP, GRID, METRICS, FIELDS, COLUMNS
    from .resources import write_summary
else:
    from design import LENGTHS, SWEEP, GRID, METRICS, FIELDS, COLUMNS
    from resources import write_summary

HERE = Path(__file__).resolve().parent
SEED = 20261223
THRESHOLDS = {"delta_native": .10, "tv_native": .05, "tv_mean": .01, "tv_linear": .01}


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def validate(results, n, keys):
    modes = GRID if n in SWEEP else ("norm", "native")
    with np.load(results/f"quality_{n}.npz") as q, np.load(results/f"rows_{n}.npz") as rows:
        for a in (q, rows):
            require(tuple(a["books"]) == keys and tuple(a["modes"]) == modes
                    and int(a["n"]) == n, f"Unmatched books or settings at {n}")
        require(tuple(q["columns"]) == COLUMNS and tuple(q["metrics"]) == METRICS
                and tuple(rows["fields"]) == FIELDS
                and tuple(q["reductions"]) == ("mean", "max", "min"), "Schema mismatch")
        v, diag, native, mean = q["values"], q["diag"], q["native_nll"], q["mean_nll"]
        stats = rows["stats"]
    require(len(native) == len(keys) and stats.shape == (len(modes), len(keys), 36, 32, len(FIELDS))
            and np.isfinite(stats).all(), f"Invalid row statistics at {n}")
    np.testing.assert_allclose(stats[0, ..., FIELDS.index("beta")], 1., atol=2e-7)
    np.testing.assert_allclose(stats[-1, ..., FIELDS.index("scale")], 128**-.5, atol=1e-7)
    yield from quality_rows(n, modes, v, diag, native, mean)


def head_diagnostics(mode, diag):
    """Summarize one setting, given [book, reduction, metric]."""
    local = {f"local_{metric}": float(diag[:, 0, i].astype(float).mean())
             for i, metric in enumerate(METRICS)
             if mode == "norm" or metric != "taylor_tv_bound"}
    local.update(local_linear_tv_max=float(diag[:, 1, 1].max()),
                 local_norm_z_max=float(diag[:, 1, 4].max()),
                 local_weight_min=float(diag[:, 2, 6].min()))
    return local


def quality_rows(n, modes, v, diag, native, mean):
    """Shared predictive comparisons and per-head diagnostics for paired books."""
    m, b = len(modes), len(native)
    require(v.shape == (m, b, 16, len(COLUMNS)) and native.shape == mean.shape == (b, 16)
            and diag.shape == (m, b, 3, len(METRICS)), f"Shape error at {n}")
    missing = np.zeros(v.shape, dtype=bool)
    if len(modes) == 2:
        missing[-1, ..., -4:] = True
    require(np.isnan(v[missing]).all() and np.isfinite(v[~missing]).all()
            and np.isfinite(diag).all(), "Missing or invalid values")
    np.testing.assert_allclose(v[..., 0]-native, v[..., 1], atol=1e-12)
    np.testing.assert_allclose(v[..., 0]-mean, v[..., 5], atol=1e-12)
    np.testing.assert_allclose(v[-1, ..., 0], native, atol=1e-12)
    require((v[-1, ..., [1, 2, 4]] == 0).all() and (v[-1, ..., 3] == 1).all(),
            "Native self-comparison failed")
    for name in ("native", "mean", "linear"):
        dist = v[..., COLUMNS.index("tv_"+name)]
        match = v[..., COLUMNS.index("match_"+name)]
        valid = np.isfinite(dist)
        require(np.all((dist[valid] >= 0) & (dist[valid] <= 1+1e-12))
                and np.isin(match[valid], (0, 1)).all(), "TV or agreement out of range")
    require((diag[0, :, 1, 4] <= 1.00001).all() and (diag[0, :, 1, 5] == 0).all()
            and (diag[0, :, 1, 1] <= diag[0, :, 1, 8]+1e-6).all()
            and diag[:, :, 2, 6].min() >= 0, "Local weight or bound check failed")
    for j, mode in enumerate(modes):
        a = dict(zip(COLUMNS, np.moveaxis(v[j], -1, 0), strict=True))
        a.update(native_nll=native, mean_nll=mean)
        a["mean_minus_exact"] = -a.pop("delta_mean")
        a["linear_minus_exact"] = -a.pop("delta_linear")
        a["linear_nll"] = a["linear_minus_exact"] + a["nll"]
        agg = {k: x.mean(1) for k, x in a.items() if np.isfinite(x).all()}
        yield dict(n=n, mode=mode, books=b, targets=b*16), agg, head_diagnostics(mode, diag[j])


def summarize(results, lengths=LENGTHS):
    with (HERE/"books.csv").open() as f:
        keys = tuple(row["book_id"] for row in csv.DictReader(f) if row["split"] == "test")
    b = len(keys)
    require(b == len(set(keys)) == 32, "Unexpected test manifest")
    settings = (item for n in lengths for item in validate(results, n, keys))
    return aggregate(results, lengths, b, settings)


def aggregate(results, lengths, b, settings):
    """Use one paired bootstrap across every setting of the same ordered cohort."""
    draws = np.random.default_rng(SEED).integers(b, size=(10000 if b > 1 else 0, b))
    freq = np.array([np.bincount(ix, minlength=b) for ix in draws])
    records, family, diagnostics = [], [], []
    for desc, x, local in settings:
        require(desc["books"] == b, "Paired comparisons require the same book count")
        row = {**desc, **{k: v.mean() for k, v in x.items()}, **local}
        records.append(row)
        for name in ("delta_native", "tv_native", "tv_mean", "tv_linear",
                     "mean_minus_exact", "linear_minus_exact"):
            if name not in x or b < 2:
                continue
            means = freq @ x[name] / b
            row[name+"_lo"], row[name+"_hi"] = np.quantile(means, [.025, .975])
            if name in THRESHOLDS:
                error = x[name].std(ddof=1)/np.sqrt(b)
                family.append((row, name, error))
                if error > 0:
                    diagnostics.append(x[name])
        for name in ("tv_mean", "tv_linear"):
            if name in x:
                row[name+"_max_book"] = x[name].max()
    # One paired resample for the entire family. Deterministic self-comparisons
    # have zero standard error and do not enter the maximum.
    z = 0.0 if b > 1 else None
    if diagnostics:
        x = np.stack(diagnostics, axis=1)
        se = x.std(axis=0, ddof=1)/np.sqrt(b)
        z = np.quantile(np.abs((freq@x/b-x.mean(0))/se).max(1), .95)
    for row, name, error in family:
        row[name+"_joint_lo"] = row[name]-z*error
        row[name+"_joint_hi"] = row[name]+z*error
        row[name+"_pass"] = int(row[name+"_joint_hi"] <= THRESHOLDS[name])
    if b > 1:
        for row in records:
            row["native_pass"] = int(row["tv_native_pass"] and row["delta_native_pass"])
    write(results/"quality.csv", records)
    details = dict(seed=SEED, draws=len(freq), lengths=list(lengths), thresholds=THRESHOLDS,
                   joint_multiplier=z, nonconstant_means=len(diagnostics))
    (results/"bootstrap.json").write_text(json.dumps(details, indent=2)+"\n")
    return records


def timings(results):
    with (results/"benchmark.csv").open() as f:
        trials = list(csv.DictReader(f))
    table = []
    require(len(trials) == 9*len(LENGTHS), "Missing benchmark timings")
    for n in LENGTHS:
        for kind in ("exact", "mean", "linear"):
            runs = [r for r in trials if int(r["n"]) == n and r["kind"] == kind]
            require(sorted(int(r["trial"]) for r in runs) == [0, 1, 2], "Trial mismatch")
            record = dict(n=n, kind=kind, prefill_tokens=n-8)
            for name in ("cache_mib", "prefill_s", "step_ms", "peak_prefill_gib",
                         "peak_decode_gib", "max_tv"):
                a = np.array([float(r[name]) for r in runs])
                if name == "cache_mib":
                    require(a.min() == a.max(), "Cache size changed")
                record[name] = np.median(a) if name in ("prefill_s", "step_ms") else a.max()
            table.append(record)
    write(results/"timings.csv", table)



def manuscript(results, records):
    """Small booktabs fragments for the two comparisons."""
    with (results/"resources.csv").open() as f:
        budget = {(int(r["n"]), r["mode"]): r for r in csv.DictReader(f)}
    length = [r"% All 32 books. NLL in nats. TV is from exact normalized attention.",
              r"\begin{tabular}{rrrrrrr}", r"\toprule",
              r"$N$ & Native NLL & Norm NLL & Native TV & Mean TV & Taylor TV & Taylor top-1 \\",
              r"\midrule"]
    sweep = [r"% Native comparisons use the exact softmax trajectory. Cost is log10 median loader CCX.",
             r"% Linear uses the positivity guard when needed. U is the joint 95\% upper endpoint.",
             r"\begin{tabular}{rlrrrrrr}", r"\toprule",
             r"$N$ & Scale & $\Delta$NLL & $U$ & Native TV & $U$ & Linear TV & Cost \\",
             r"\midrule"]
    labels = {k: f"{int(k[1:])/1000:g}" for k in GRID if k.startswith("t")}
    labels.update(norm="Norm", native="1", geo25="G25", geo50="G50", geo75="G75")
    for r in records:
        n, mode = r["n"], r["mode"]
        if mode == "norm":
            length.append(f"{n} & {r['native_nll']:.3f} & {r['nll']:.3f} & "
                          f"{r['tv_native']:.4f} & {r['tv_mean']:.5f} & {r['tv_linear']:.5f} & "
                          f"{r['match_linear']*100:.2f}" + r"\% \\")
        if n in SWEEP:
            if mode == "norm" and n != SWEEP[0]:
                sweep.append(r"\midrule")
            cost = float(budget[n, mode]["log10_loader_ccx_median"])
            sweep.append(f"{n} & {labels[mode]} & {r['delta_native']:.4f} & "
                         f"{r['delta_native_joint_hi']:.4f} & {r['tv_native']:.4f} & "
                         f"{r['tv_native_joint_hi']:.4f} & {r['tv_linear']:.5f} & "
                         f"{cost:.2f}" + r" \\")
    for rows, name in [(length, "lengths.tex"), (sweep, "sweep.tex")]:
        rows += [r"\bottomrule", r"\end{tabular}", ""]
        (results/name).write_text("\n".join(rows), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE/"results")
    args = parser.parse_args()
    records = summarize(args.results)
    write_summary(args.results)
    timings(args.results)
    manuscript(args.results, records)

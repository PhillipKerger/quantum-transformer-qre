"""Audit and summarize saved arrays without checkpoints, tokenizers or a GPU."""
import argparse
import csv
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def controls(lengths):
    """Analytical examples. Scalar values align with the two score levels."""
    for n in lengths:
        # (case, multiplicity of first group, score pair, value pair)
        a = n ** -.5
        for label, count, z, v in [
            ("constant_negative", n // 2, (-a, -a), (1, -1)),
            ("balanced_row_bound", n // 2, (a, -a), (1, -1)),
            ("one_spike", 1, (1, 0), (1, 0)),
            ("balanced_entry_only", n // 2, (1, -1), (1, -1)),
        ]:
            frac = np.array([count, n - count]) / n
            w = np.exp(z) * frac
            p = w / w.sum()
            y = p @ v
            second = p @ np.square(v)
            var = max(0., second - y ** 2)
            yield dict(n=n, example=label, score_l2=np.sqrt(n * (frac @ np.square(z))),
                       tv=.5 * np.abs(p - frac).sum(), y=y, mean_error=abs(y - frac @ v),
                       cost_unit=math.e / w.sum(), cost_abs=np.exp(max(map(abs, z))) / w.sum(),
                       cost_best=np.exp(max(z)) / w.sum(), mse_times_m=var,
                       target_1pct_value_rms=math.ceil(10000 * var / second))


def load(folder):
    meta = json.loads((folder / "meta.json").read_text())
    for path in [HERE / name for name in ("study.py", "model.py", "corpus.py", "kernels.py")] + [
            HERE.parent / "training_5090" / "decoder.py", HERE.parent / "tight_5090" / "norms.py"]:
        if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != meta["sources"][path.name]:
            raise ValueError(f"Protocol digest differs for {path.name}")
    with (HERE.parent / "tight_5090" / "results" / "runs.csv").open() as f:
        hashes = {("FF" if r["mode"] == "guo" else "SS") + "_" + r["seed"]: r["final_sha256"]
                  for r in csv.DictReader(f) if r["task"] == "lm" and r["mode"] in ("guo", "SS")}
    with (HERE.parent / "qwen_5090" / "scale" / "books.csv").open() as f:
        source = {r["book_id"]: r["book_sha256"] for r in csv.DictReader(f) if r["split"] == "test"}
    with (folder / "books.csv").open() as f:
        manifest = list(csv.DictReader(f))
    books = [r["book_id"] for r in manifest if int(r["selected"])]
    if len(manifest) != 32 or source != {r["book_id"]: r["book_sha256"] for r in manifest}:
        raise ValueError("Source book digests differ")
    for r in manifest:
        n = int(r["tokens"])
        if int(r["selected"]) != (n >= 131072) or int(r["end"]) != (
                (n + 131072) // 2 if n >= 131072 else 0):
            raise ValueError("Inconsistent book window")
    if len(books) != 10 or len(set(books)) != 10:
        raise ValueError("Expected ten distinct eligible books")
    seeds = [1701] if meta["pilot"] else [1701, 1702, 1703]
    if meta["weights"] != {f"{law}_{seed}": hashes[f"{law}_{seed}"]
                           for law in ("FF", "SS") for seed in seeds}:
        raise ValueError("Trained weight digests differ")
    if meta["pilot"]:
        books = books[:1]
    lengths = [256, 1024, 4096, 16384, 32768, 65536, 131072]
    expected = list(itertools.product(["FF", "SS"], seeds, books, lengths))
    if expected != list(map(tuple, meta["cases"])) or lengths != meta["lengths"]:
        raise ValueError("Missing, duplicate or misordered case")
    h, r, batch, budgets = (meta[k] for k in ("heads", "repeats", "batch", "budgets"))
    if (h, r, batch, budgets, meta["envelopes"]) != (8, 16, 4, [64, 435, 4096, 15625],
                                                       ["unit", "tight"]):
        raise ValueError("Unexpected protocol")
    cells = len(expected)
    mc = (cells, 2, h, r, len(budgets))
    timing = (cells, len(meta["stages"]), meta["trials"])
    shapes = dict(rows=(cells, h, len(meta["metrics"])), proposals=mc, squared_error=mc,
                  padded=(cells, 2, r // batch), timed_padded=timing, peak_bytes=timing,
                  seconds=timing)
    with np.load(folder / "results.npz", allow_pickle=False) as file:
        data = dict(file)
    for name, shape in shapes.items():
        if data[name].shape != shape or not np.isfinite(data[name]).all():
            raise ValueError(f"Invalid {name}")
    p = data["proposals"]
    if (np.any(p < budgets) or np.any(np.diff(p) < np.diff(budgets)) or
            np.any(p[..., -1] > data["padded"].repeat(batch, -1)[:, :, None, :]) or
            np.any(data["squared_error"] < 0) or np.any(data["seconds"] <= 0)):
        raise ValueError("Invalid proposal counts, squared errors or timings")
    for i, stage in enumerate(meta["stages"]):
        if stage.startswith("sample_"):
            m = int(stage.split("_")[-1])
            if (data["timed_padded"][:, i] < m).any():
                raise ValueError("Invalid timed proposal count")
    return meta, data


def rms(a):
    return np.sqrt(np.mean(np.square(a)))


def p95(a):
    return np.percentile(a, 95)


def summarize(meta, data):
    metrics, samples, times, storage = [], [], [], []
    h, d = meta["heads"], meta["head_dim"]
    for law, n in itertools.product(["FF", "SS"], meta["lengths"]):
        mask = [c[0] == law and c[-1] == n for c in meta["cases"]]
        ident = dict(law=law, n=n)
        rows = {name: data["rows"][mask, :, i] for i, name in enumerate(meta["metrics"])}
        var, yr, vr = (rows[key] for key in ("variance", "y_norm", "value_rms"))
        if np.any(var <= 0) or np.any(yr <= 0) or np.any(vr <= 0):
            raise ValueError("Relative errors require nondegenerate rows")
        np.testing.assert_allclose(var + yr**2, vr**2, rtol=1e-11)
        np.testing.assert_allclose(rows["scale"] * rows["weight_norm2"] * rows["input_norm2"], 1)
        if (np.any(rows["l2"] > 1 + 1e-10) or np.any(rows["max_abs"] > rows["cauchy"])
                or np.any(rows["training_ratio"] < 1 - 1e-8)):
            raise ValueError("Norm checks failed")
        row = dict(**ident, head_rows=yr.size, max_score_l2=rows["l2"].max(),
                   max_score_abs=rows["max_abs"].max(), max_cauchy=rows["cauchy"].max(),
                   median_tv=np.median(rows["tv_uniform"]), max_tv=rows["tv_uniform"].max(),
                   max_training_ratio=rows["training_ratio"].max(),
                   p95_training_ratio=p95(rows["training_ratio"]), rms_y=rms(yr),
                   rms_value=rms(vr), median_native_best=np.median(rows["native_best_cost"]),
                   max_native_best=rows["native_best_cost"].max(),
                   median_native_cauchy_log10=np.median(rows["native_cauchy_log10"]))
        for scale_name, scale in (("value", vr), ("output", yr)):
            required = np.ceil(10000 * var / scale**2)
            row[f"median_m_1pct_{scale_name}"] = np.median(required)
            row[f"p95_m_1pct_{scale_name}"] = p95(required)
        for method in ("mean", "taylor"):
            e = rows[f"{method}_error"]
            row.update({f"{method}_rmse": rms(e), f"{method}_value_rmse": rms(e / vr),
                        f"{method}_relative_rmse": rms(e / yr),
                        f"{method}_max_relative": (e / yr).max()})
        metrics.append(row)

        for i, label in enumerate(meta["envelopes"]):
            mu = rows[f"{label}_cost"]
            bound = 1 if label == "unit" else rows["cauchy"]
            if np.any(mu < 1 - 1e-12) or np.any(mu > np.exp(bound + 1 / np.sqrt(n)) + 1e-12):
                raise ValueError("Oracle costs contradict row contraction")
            for j, m in enumerate(meta["budgets"]):
                sq = data["squared_error"][mask, i, :, :, j]
                err = np.sqrt(sq)
                p = data["proposals"][mask, i, :, :, j]
                stage = meta["stages"].index(f"sample_{label}_{m}")
                padded = data["timed_padded"][mask, stage].mean()
                samples.append(dict(
                    **ident, envelope=label, m=m, estimates=err.size,
                    expected_cost=mu.mean(), observed_cost=p.mean() / m,
                    logical_key_reads=p.mean(), timed_padded_key_reads=padded,
                    value_reads=m, timed_kv_fraction=(padded + m) / (2 * n),
                    rmse=rms(err), predicted_rmse=np.sqrt(var.mean() / m),
                    mse_ratio=sq.mean() * m / var.mean(),
                    value_rmse=rms(err / vr[..., None]), relative_rmse=rms(err / yr[..., None]),
                    relative_p95=p95(err / yr[..., None]),
                    relative_under_1pct=(err <= .01 * yr[..., None]).mean(),
                    beats_mean=(err < rows["mean_error"][..., None]).mean(),
                    beats_taylor=(err < rows["taylor_error"][..., None]).mean(),
                ))

        for j, name in enumerate(meta["stages"]):
            us = np.median(data["seconds"][mask, j], axis=-1) * 1e6
            times.append(dict(**ident, stage=name, median_us=np.median(us), p95_us=p95(us),
                              max_extra_bytes=data["peak_bytes"][mask, j].max()))
        storage.append(dict(**ident, raw_kv_bytes=2 * h * n * d * 8, mean_sum_bytes=h * d * 8,
                            taylor_stats_bytes=h * (2*d + d*d) * 8, tight_extra_bytes=h * 8,
                            input_summary_bytes=(1 if law == "FF" else (h*d)**2) * 8))
    return metrics, samples, times, storage


def markdown(folder, meta, metrics, samples, times):
    sample = {(r["law"], r["n"], r["envelope"], r["m"]): r for r in samples}
    stage = {(r["law"], r["n"], r["stage"]): r["median_us"] for r in times}
    count = sum(r["head_rows"] for r in metrics)
    lines = [
        "# Rejection sampling on trained heads" if not meta["pilot"] else "# Pilot only",
        "",
        f"{count:,} final attention rows with 16 random streams per envelope and row.",
        "Every length above 256 extrapolates past the training context.",
        "Each vector error below is the RMS of the Euclidean error divided by",
        "the norm of that row's exact softmax output. These are descriptive",
        "summaries over the fixed cohort. No language-model predictions were tested.",
        "",
        "## Logical proposals per acceptance and relative vector RMS error",
        "",
        "Proposal columns report measured stopping counts at 15,625 accepted indices.",
        "Vector sampling columns use the tighter Cauchy envelope. The two envelopes",
        "target the same distribution. [All budgets and analytic checks](sampling.csv).",
        "",
        "| Law | Tokens | Unit | Tight | Mean | Taylor | 435 draws | 15,625 draws |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in metrics:
        law, n = r["law"], r["n"]
        unit = sample[law, n, "unit", 15625]["observed_cost"]
        tight = sample[law, n, "tight", 15625]["observed_cost"]
        a = sample[law, n, "tight", 435]["relative_rmse"]
        b = sample[law, n, "tight", 15625]["relative_rmse"]
        lines.append(f"| {law} | {n:,} | {unit:.4f} | {tight:.6f} | "
                     f"{r['mean_relative_rmse']:.3g} | {r['taylor_relative_rmse']:.3g} | "
                     f"{a:.3g} | {b:.3g} |")
    lines.extend(["", "## Calibration", ""])
    for label in meta["envelopes"]:
        group = [r for r in samples if r["envelope"] == label]
        deviation = max(abs(r["observed_cost"] / r["expected_cost"] - 1) for r in group)
        ratio = [r["mse_ratio"] for r in group]
        lines.append(f"* {label.capitalize()} envelope. Largest relative deviation from predicted "
                     f"proposal cost {deviation:.3%}. Observed / predicted vector MSE "
                     f"{min(ratio):.4f} to {max(ratio):.4f} across laws, lengths and budgets.")
    lines.extend([
        "", "## Predicted budgets for 1% vector RMS error", "",
        "Medians over individual rows, based on full-row moments. The reference",
        "magnitude is either the RMS norm of one sampled value or the norm of the",
        "exact output. These are theoretical sample counts for this estimator.",
        "No high-probability guarantee follows from an RMS target.",
        "",
        "| Law | Tokens | 1% of value RMS | 1% of output norm |",
        "|---|---:|---:|---:|",
    ])
    for r in metrics:
        lines.append(f"| {r['law']} | {r['n']:,} | {r['median_m_1pct_value']:,} | "
                     f"{r['median_m_1pct_output']:,} |")
    lines.extend([
        "", "## Measured query and setup times", "",
        "Microseconds per batch of eight heads on one final token. Median of five",
        "synchronized wall-clock timings per case, then median across cases.",
        "Cached queries omit setup. Setup columns give selected separate stages.",
        "Tight queries include the bound calculation from a stored maximum key norm.",
        "See [all stages](timing.csv) and [stored bytes](storage.csv) for the full",
        "costs, including scale construction and Taylor moments.",
        "",
        "| Law | Tokens | Exact | Mean | Taylor | Tight 435 | Tight 15,625 | KV setup | Input norm | Max K | Taylor setup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in metrics:
        law, n = r["law"], r["n"]
        names = ("exact", "mean", "taylor", "sample_tight_435", "sample_tight_15625",
                 "project_kv", "input_norm", "max_key_norm", "build_taylor")
        times_us = [stage[law, n, key] for key in names]
        lines.append(f"| {law} | {n:,} | " + " | ".join(f"{us:.1f}" for us in times_us) + " |")
    lines.extend(["", "![Cost and error tradeoffs](tradeoff.png)", ""])
    (folder / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def plot(folder, metrics, samples, times):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, layout="constrained")
    colors = {"Mean": "#99610c", "Exact": "#263e5c", "Taylor": "#218067",
              "435 draws": "#c04927", "15,625 draws": "#84468f"}
    for j, law in enumerate(["FF", "SS"]):
        selected = [row for row in metrics if row["law"] == law]
        n = [row["n"] for row in selected]
        ax[0, j].set_title({"FF": "Frobenius (FF)", "SS": "Direct spectral (SS)"}[law])
        for label in ["Mean", "Taylor", "435 draws", "15,625 draws"]:
            if label in ("Mean", "Taylor"):
                y = [r[label.lower() + "_relative_rmse"] for r in selected]
            else:
                y = [r["relative_rmse"] for r in samples if r["law"] == law
                     and r["envelope"] == "tight" and r["m"] == (435 if label == "435 draws" else 15625)]
            ax[0, j].plot(n, y, "o-", color=colors[label], markersize=4, label=label)
        for label, key in [("Exact", "exact"), ("Taylor", "taylor"), ("Mean", "mean"),
                           ("435 draws", "sample_tight_435"),
                           ("15,625 draws", "sample_tight_15625")]:
            us = [r["median_us"] for r in times if r["law"] == law and r["stage"] == key]
            ax[1, j].plot(n, us, "o-", color=colors[label], markersize=4, label=label)
        for axis in ax[:, j]:
            axis.set_xscale("log", base=2)
            axis.set_yscale("log")
            axis.grid(axis="y", which="major", alpha=.22)
            axis.set_xticks(n, ["256", "1K", "4K", "16K", "32K", "64K", "128K"], fontsize=9)
            axis.spines[["right", "top"]].set_visible(False)
        ax[1, j].set_xlabel("Tokens  (K = 1,024)")
    for a, b in ax:
        lo = min(a.get_ylim()[0], b.get_ylim()[0])
        hi = max(a.get_ylim()[1], b.get_ylim()[1])
        for axis in (a, b):
            axis.set_ylim(lo, hi)
    ax[0, 0].set_ylabel("Relative vector RMS error")
    ax[1, 0].set_ylabel("Cached query, µs for eight heads")
    handles = {l.get_label(): l for a in ax[:, 0] for l in a.lines}
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle("Final-row estimates with a stored key-norm bound", fontsize=14)
    fig.savefig(folder / "tradeoff.png", dpi=160)
    plt.close(fig)


def report(folder):
    meta, data = load(folder)
    metrics, samples, times, storage = summarize(meta, data)
    write_csv(folder / "deterministic.csv", metrics)
    write_csv(folder / "sampling.csv", samples)
    write_csv(folder / "timing.csv", times)
    write_csv(folder / "storage.csv", storage)
    write_csv(folder / "controls.csv", list(controls(meta["lengths"])))
    markdown(folder, meta, metrics, samples, times)
    plot(folder, metrics, samples, times)
    print(f"{len(meta['cases'])} cases audited in {folder}")
    for label in meta["envelopes"]:
        group = [r for r in samples if r["envelope"] == label]
        deviation = max(abs(r["observed_cost"] / r["expected_cost"] - 1) for r in group)
        ratio = [r["mse_ratio"] for r in group]
        print(f"{label} max relative proposal discrepancy {deviation:.4g},"
              f" observed / predicted MSE {min(ratio):.4g} to {max(ratio):.4g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report(HERE.parent / "tmp" / HERE.name / "pilot" if args.pilot else HERE / "results")

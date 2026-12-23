"""Recreate the Phase 11D quality tables and Phase 12 native-row diagnostics.

Run from the repository root with python qwen_5090/sweep.py --results qwen_5090/results.
Only NumPy and the standard library are required. The two earlier studies are read-only.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from .floors_qwen import floor
else:
    from floors_qwen import floor


ROOT = Path(__file__).resolve().parents[1]
PHASE11D = ROOT / "Phase11D"
ORIGINAL = ("pythia", "opt", "smol")
MODEL = "qwen3_4b"
# Layers, query heads per layer, head width. Shared K/V heads are counted
# separately for each independent query-head preparation in this schedule.
LAYOUT = {"pythia": (12, 12, 64), "opt": (12, 12, 64),
          "smol": (30, 9, 64), MODEL: (36, 32, 128)}
LENGTHS = (256, 512, 1024)
SHOTS = (64, 435, 15625)
LIMITS = {"tv": 0.05, "delta": 0.10}
FIELDS = ("range", "maximum", "logZ", "U", "Npmax", "logG", "gap")


def anchors():
    """Preserve the original paired character cuts even if Qwen counts fewer tokens."""
    records = json.loads((PHASE11D / "inputs/anchors11d.json").read_text(encoding="utf8"))
    docs = np.array([(r["doc"], r["article_sha256"], r["char"])
                     for r in records if r["corpus"] == "news"], dtype=str)
    if (docs.shape != (128, 3) or len(set(docs[:, 1])) != 64
            or not np.array_equal(docs[::2, :2], docs[1::2, :2])):
        raise ValueError("Expected two consecutive targets per Phase 11D news article")
    return docs


def bootstrap_indices(count=64):
    # The same article draws are used at every length, budget and checkpoint.
    return np.random.default_rng(20261224).integers(count, size=(10_000, count))


def article_means(quality):
    """Reduce [position, native + 3 budgets × 2 trials, metric] to [article, K, metric]."""
    if quality.shape not in ((128, 7, 3), (120, 7, 3)) or not np.isfinite(quality).all():
        raise ValueError("Expected pairs of valid final-position records for all three budgets")
    if (not np.all(quality[:, 0, 1:] == (0, 1))
            or not np.all((quality[..., 1] >= 0) & (quality[..., 1] <= 1 + 1e-12))
            or not np.isin(quality[..., 2], (0, 1)).all()):
        raise ValueError("Invalid native baseline, TV or top-1 indicator")
    return quality[:, 1:].reshape(-1, 2, 3, 2, 3).mean(axis=(1, 3))


def marginal_rows(model, n, native_nll, means, indices):
    """Phase11D/src/study.py uses separate two-sided article percentile intervals."""
    layers, heads, width = LAYOUT[model]
    counts = floor(n, width)
    for i, k in enumerate(SHOTS):
        row = dict(model=model, n=n, K=k, docs=len(means), replicates=2, native_nll=native_nll)
        for j, name in enumerate(("delta", "tv", "top1")):
            x = means[:, i, j]
            lo, hi = np.quantile(x[indices].mean(axis=1), [0.025, 0.975])
            row.update({name: x.mean(), name + "_lo": lo, name + "_hi": hi})
        row["mean_pass"] = int(all(row[m] <= limit for m, limit in LIMITS.items()))
        row["upper_pass"] = int(all(row[m + "_hi"] <= limit for m, limit in LIMITS.items()))
        # The median conditional loader cost would require fitting a routing policy.
        row.update(floor_ccx=layers * heads * k * counts["min_loader_ccx"],
                   ratio_floor=k * counts["vector_ops_ratio"], conditional_med_log10_ccx="")
        yield row


def joint_rows(means, indices):
    """Phase11D/src/robustness.py uses the maximum absolute standardized deviation."""
    labels, columns = [], []
    for (model, n), values in means.items():
        for i, k in enumerate(SHOTS):
            for j, name in ((1, "tv"), (0, "delta")):
                labels.append(dict(model=model, n=n, K=k, metric=name, threshold=LIMITS[name]))
                columns.append(values[:, i, j])
    x = np.stack(columns, axis=1)
    mu = x.mean(axis=0)
    scale = x.std(axis=0, ddof=1) / math.sqrt(len(x))
    if not np.all(scale > 0):
        raise ValueError("Zero standard error in a simultaneous interval")
    counts = np.array([np.bincount(draw, minlength=len(x)) for draw in indices])
    deviations = (counts @ x / len(x) - mu) / scale
    critical = np.quantile(np.abs(deviations).max(axis=1), 0.95)
    for i, row in enumerate(labels):
        hi = mu[i] + critical * scale[i]
        row.update(mean=mu[i], scale=scale[i], critical=critical, lo=mu[i] - critical * scale[i],
                   hi=hi, upper_pass=int(hi <= row["threshold"]))
    return labels


def checked_original(indices):
    """Verify the 54 original means and intervals before extending to 72."""
    means = {}
    for model in ORIGINAL:
        for n in LENGTHS:
            with np.load(PHASE11D / f"inputs/{model}_{n}.npz") as archive:
                means[model, n] = article_means(archive["test_quality"])
    actual = joint_rows(means, indices)
    with (PHASE11D / "results/joint.csv").open(newline="", encoding="utf8") as f:
        for row, old in zip(actual, csv.DictReader(f), strict=True):
            for field, value in row.items():
                if isinstance(value, str):
                    matches = value == old[field]
                else:
                    matches = math.isclose(value, float(old[field]), rel_tol=1e-10, abs_tol=1e-12)
                if not matches:
                    raise ValueError(f"Phase 11D joint table mismatch in {field} for {old}")
    return means


def access_row(model, n, rows, fields):
    """Reproduce Phase12/analyze.py's native attention summaries, in log units."""
    if (tuple(fields) != FIELDS or rows.ndim != 4 or rows.shape[0] not in (120, 128)
            or rows.shape[-1] != len(FIELDS) or not rows.size or not np.isfinite(rows).all()):
        raise ValueError(f"Unexpected Phase 12 capture at N={n}")
    score_range, maximum, _, bound, peak, log_g, gap = rows.reshape(-1, len(FIELDS)).T
    if np.any(maximum > bound + 1e-7):
        raise ValueError(f"Centered score exceeds bound at N={n}")
    # No 64-dimensional loader estimate or duplicate Phase 11D gap archive for Qwen.
    return dict(model=model, N=n, rows=len(peak), R50=np.median(score_range),
                R95=np.quantile(score_range, 0.95), frac_R_ge_lnN=np.mean(score_range >= math.log(n)),
                median_Npmax=np.median(peak), median_pmax=np.median(peak) / n,
                median_log10_G=np.median(log_g) / math.log(10),
                frac_G_gt_N=np.mean(log_g > math.log(n)),
                frac_sqrtG_gt_N=np.mean(log_g > 2 * math.log(n)),
                median_log10_slack=np.median(bound - maximum) / math.log(10),
                median_log10_base_CCX="", gap_fail=int((gap > 0.001).sum()), max_gap_difference="")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_joint(results, means, suffix=""):
    """Recompute the entire simultaneous family for these models and articles."""
    count = len(next(iter(means.values())))
    joint = joint_rows(means, bootstrap_indices(count))
    upper = {}
    for row in joint:
        key = row["model"], row["n"]
        table_row = upper.setdefault(key, dict(model=key[0], N=key[1], docs=count))
        table_row[f"{row['metric']}_{row['K']}"] = row["hi"]
    write_csv(results / f"joint{suffix}.csv", joint)
    write_csv(results / f"joint_upper{suffix}.csv", list(upper.values()))
    print(f"{len(joint)} simultaneous limits on {count} shared articles, "
          f"critical value {joint[0]['critical']:.8f}")


def summarize(results):
    if results.resolve() in {(ROOT / phase / "results").resolve() for phase in ("Phase11D", "Phase12")}:
        raise ValueError("Use a separate directory for the expanded tables")
    means = checked_original(bootstrap_indices())
    docs = anchors()
    common = np.ones(64, dtype=bool)
    quality, summary = [], []
    for n in LENGTHS:
        with np.load(results / f"{MODEL}_{n}.npz") as archive:
            targets = archive["docs"].astype(str)
            keep = np.ones(64, dtype=bool)
            if n == 1024 and targets.shape == (120, 3):
                # Four first cuts fall short of 1024 Qwen tokens. Keep both
                # targets or neither, matching by article hash in canonical order.
                keep = np.isin(docs[::2, 1], targets[:, 1])
                if not np.array_equal(np.flatnonzero(~keep) * 2, [20, 36, 76, 100]):
                    raise ValueError("Unexpected set of missing 1024-token articles")
            if not np.array_equal(targets, docs[keep.repeat(2)]):
                raise ValueError(f"Phase 11D article IDs, hashes or cuts do not match at N={n}")
            common &= keep
            q, rows = archive["test_quality"], archive["rows"]
            if len(q) != len(targets) or rows.shape != (len(targets), *LAYOUT[MODEL][:2], len(FIELDS)):
                raise ValueError(f"Expected paired predictions and all 36 layers × 32 heads at N={n}")
            means[MODEL, n] = article_means(q)
            quality.extend(marginal_rows(MODEL, n, q[:, 0, 0].mean(), means[MODEL, n],
                                         bootstrap_indices(keep.sum())))
            summary.append(access_row(MODEL, n, rows, archive["fields"]))
    # Use the same ordered articles for every column of the joint bootstrap.
    paired = {key: x[common] if len(x) == 64 else x for key, x in means.items()}
    print("Verified all 54 original simultaneous intervals.")
    write_joint(results, paired)
    # Full cohort at the two shorter lengths, with its own 48-mean family.
    short = {key: x for key, x in means.items() if key[1] in (256, 512)}
    write_joint(results, short, "_short")
    write_csv(results / "quality.csv", quality)
    write_csv(results / "model_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    summarize(parser.parse_args().results)

"""Summarize paired Gemma 4 E4B PG-19 archives on CPU. Run --plot for lengths.png.

quality.csv follows Qwen's end-to-end and per-row conventions. Its local_
prefix denotes measurements on fixed inputs, pooled across all layers.
diagnostics.csv separates those measurements by attention group. In both
diagnostics.csv and resources.csv, n is the model input length and keys is
the actual number of visible keys at the last query. A book CCX sum covers
only the layers in the named group. The head_dim column is the feature
width of that group. The guard fraction is over all queries.
"""

import argparse
import json
from math import e, exp
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))

from qwen_5090.scale import resources
from qwen_5090.scale.design import COLUMNS, FIELDS, GRID, METRICS
from qwen_5090.scale.summarize import aggregate, head_diagnostics, quality_rows, require, write

GROUPS = ("local", "global")


def cohort(results, lengths):
    """Use the ordered intersection for every paired statistic and cost."""
    if lengths is None:
        q, r = ({int(path.stem.split("_")[-1]) for path in results.glob(f"{stem}_*.npz")}
                for stem in ("quality", "rows"))
        require(q == r and q, f"Expected paired quality_N.npz and rows_N.npz in {results}")
        lengths = sorted(q)
    else:
        lengths = list(lengths)
    require(lengths == sorted(set(lengths)) and lengths, "Provide increasing unique lengths")
    eligible = {}
    previous = None
    for n in lengths:
        with np.load(results/f"quality_{n}.npz") as q:
            books = tuple(q["books"].tolist())
            run = (tuple(q["windows"]), int(q["head_dim"]), int(q["global_head_dim"]))
        require(books and len(set(books)) == len(books), f"Missing or duplicate books at {n}")
        if previous is not None:
            require(run == architecture, f"Architecture changed at {n}")
            require(tuple(b for b in previous if b in books) == books,
                    f"Book subsets must be nested in the same order at {n}")
        eligible[n], previous, architecture = len(books), books, run
    return lengths, previous, eligible


def validate_groups(n, windows, diag, groups):
    """Reconstruct pooled reductions and verify the bound on each support."""
    require(np.issubdtype(windows.dtype, np.integer) and windows.ndim == 1
            and windows.min() == 0 and len(np.unique(windows)) == 2,
            "Expected global layers and one positive sliding-window width")
    require(groups.shape == (*diag.shape[:2], 2, 3, len(METRICS))
            and np.isfinite(groups).all(), f"Bad group diagnostics at {n}")
    counts = np.array([(windows > 0).sum(), (windows == 0).sum()])
    pooled = np.stack([np.average(groups[..., 0, :], weights=counts, axis=2),
                       groups[..., 1, :].max(2), groups[..., 2, :].min(2)], axis=2)
    np.testing.assert_allclose(pooled, diag, rtol=1e-5, atol=1e-9)
    for g, mask in enumerate((windows > 0, windows == 0)):
        span = min(n, int(windows[mask][0]) or n)
        bound = (e-2)*exp(span**-.5)/span
        norm = groups[0, :, g]
        np.testing.assert_allclose(norm[..., METRICS.index("taylor_tv_bound")], bound, rtol=1e-5)
        require((norm[:, 1, METRICS.index("linear_tv")] <= bound+1e-6).all(),
                f"Taylor bound violated for {GROUPS[g]} at {n}")
        yield g, mask, span


def settings(results, lengths, books, diagnostics, costs):
    heads = None
    for n in lengths:
        with np.load(results/f"quality_{n}.npz") as q, np.load(results/f"rows_{n}.npz") as r:
            modes = tuple(q["modes"].tolist())
            require(modes in (GRID, ("norm", "native")), f"Unknown scale grid at {n}")
            for name in ("n", "books", "modes", "windows", "head_dim", "global_head_dim"):
                require(np.array_equal(q[name], r[name]), f"Unmatched {name} at {n}")
            require(int(q["n"]) == n and tuple(q["columns"]) == COLUMNS
                    and tuple(q["metrics"]) == METRICS and tuple(r["fields"]) == FIELDS
                    and tuple(q["reductions"]) == ("mean", "max", "min")
                    and ("groups" not in q or tuple(q["groups"]) == GROUPS), "Schema mismatch")
            windows = q["windows"]
            widths = (int(q["head_dim"]), int(q["global_head_dim"]))
            keys = q["books"].tolist()
            keep = [keys.index(b) for b in books]
            native, mean = q["native_nll"][keep], q["mean_nll"][keep]
            v, diag, groups = (q[name][:, keep] for name in ("values", "diag", "group_diag"))
            raw = r["stats"]
            if heads is None:
                heads = raw.shape[-2]
            require(raw.shape == (len(modes), len(keys), len(windows), heads, len(FIELDS))
                    and heads > 0, f"Bad row statistics at {n}")
            stats = raw[:, keep]
        np.testing.assert_allclose(stats[0, ..., FIELDS.index("beta")], 1., atol=2e-7)
        # Gemma 4 uses a unit score multiplier for both feature widths.
        np.testing.assert_allclose(stats[-1, ..., FIELDS.index("scale")], 1., atol=1e-7)
        np.testing.assert_allclose(groups[-1, ..., METRICS.index("native_ratio")], 1., atol=1e-6)
        by_group = list(validate_groups(n, windows, diag, groups))
        for j, mode in enumerate(modes):
            for g, mask, span in by_group:
                layers, width = int(mask.sum()), widths[g]
                meta = dict(n=n, mode=mode, group=GROUPS[g], keys=span, layers=layers,
                            heads=heads, head_dim=width, books=len(books))
                metrics = head_diagnostics(mode, groups[j, :, g])
                diagnostics.append({**meta, **{k.removeprefix("local_"): v for k, v in metrics.items()}})
                cost = resources.summarize(span, mode, stats[j][:, mask],
                                           layers=layers, heads=heads, width=width)
                # summarize() uses the visible key count as n. Keep the original N for joins.
                costs.append({**meta, **cost, "n": n})
        yield from quality_rows(n, modes, v, diag, native, mean)


def summarize(results, lengths=None):
    lengths, books, eligible = cohort(results, lengths)
    diagnostics, costs = [], []
    data = settings(results, lengths, books, diagnostics, costs)
    records = aggregate(results, lengths, len(books), data)
    write(results/"diagnostics.csv", diagnostics)
    write(results/"resources.csv", costs)
    bootstrap = results/"bootstrap.json"
    details = json.loads(bootstrap.read_text())
    details.update(books=books, eligible_books=eligible)
    bootstrap.write_text(json.dumps(details, indent=2)+"\n")
    return records, diagnostics


def plot(results, records, diagnostics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in records if r["mode"] == "norm"]
    x = np.arange(len(rows))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 4.3))
    fig.subplots_adjust(left=.075, bottom=.23, top=.86, right=.98, wspace=.24)
    a.set_title("A   Prediction TV from normalized softmax", loc="left", weight="bold")
    b.set_title("B   Normalized attention TV from uniform", loc="left", weight="bold")
    for field, label, color, marker in [("tv_native", "Native Gemma 4", "#bc4724", "D"),
                                        ("tv_mean", "Running mean", "#007e72", "s"),
                                        ("tv_linear", "Taylor", "#2259a8", "o")]:
        if field+"_lo" in rows[0]:
            a.fill_between(x, [r[field+"_lo"] for r in rows], [r[field+"_hi"] for r in rows],
                           color=color, alpha=.16, linewidth=0)
        a.plot(x, [r[field] for r in rows], marker=marker, color=color, label=label)
    for group, label, color, marker in [("local", "Sliding window", "#007e72", "s"),
                                        ("global", "Full prefix", "#2259a8", "o")]:
        values = [r["mean_tv"] for r in diagnostics if r["mode"] == "norm" and r["group"] == group]
        b.plot(x, values, marker=marker, color=color, label=label)
    for ax in (a, b):
        if all(np.min(line.get_ydata()) > 0 for line in ax.lines):
            ax.set_yscale("log")
        ax.set_xticks(x, [f"{r['n']:,}" for r in rows], fontsize=9)
        ax.set_xlabel("Context length (tokens)", labelpad=7)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dde4eb")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=3, frameon=False, fontsize=9.5)
    fig.savefig(results/"lengths.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE/"results")
    parser.add_argument("--lengths", nargs="+",
                        help="Space- or comma-separated lengths. Defaults to every paired archive.")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    lengths = [int(n) for s in args.lengths for n in s.split(",")] if args.lengths else None
    records, diagnostics = summarize(args.results, lengths)
    if args.plot:
        plot(args.results, records, diagnostics)

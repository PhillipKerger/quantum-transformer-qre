"""Offline tables and figures from tight_5090/results/raw. No model or GPU required."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TASKS = ("paired", "aligned", "count", "lm")
SEEDS = (1701, 1702, 1703)
SWAPS = ("trained", "taylor", "mean")
NORMS = ("guo", "FS", "SF", "SS")
MULT = ("t008", "t031", "t125", "t250", "t500", "t750", "t925")
LENGTHS = (64, 128, 256, 512, 1024)


def laws(task):
    sweep = ("t031", "t125", "t750") if task == "lm" else MULT
    return ("mean", *NORMS, *sweep, "standard")


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(results, tasks):
    rows, article_losses = [], {}
    starts, orders, layouts = {}, {}, {}
    article_sizes = None
    if "lm" in tasks:
        test = json.loads((HERE.parent / "training_5090" / "corpus.json").read_text())["splits"]["test"]
        article_sizes = np.diff(test["starts"] + [test["tokens"]])

    for task in tasks:
        lm = task == "lm"
        lengths = (256,) if lm else LENGTHS
        plan = [[6144, 64, 256]] if lm else [[768, 64, 64], [640, 64, 128], [128, 64, 256]]
        for law in laws(task):
            for seed in SEEDS:
                path = results / "raw" / f"{task}_{law}_{seed}.npz"

                def check(ok, message):
                    if not ok:
                        raise ValueError(f"{path.name} — {message}")

                with np.load(path, allow_pickle=False) as f:
                    run = json.loads(str(f["run"]))
                    check((run["task"], run["mode"], run["seed"]) == (task, law, seed), "run ID")
                    check(run["init_sha256"] == starts.setdefault((task, seed), run["init_sha256"]),
                          "mismatched initialization")
                    check(run["init_sha256"] != run["final_sha256"], "unchanged weights")
                    check(run["plan"] == plan and run["steps"] == sum(u for u, _, _ in plan)
                          and run["tokens"] == sum(u*b*t for u, b, t in plan), "training budget")
                    # Synthetic batches are regenerated from the seed and plan.
                    # LM training logs the digest of the actual window order.
                    if lm:
                        check(run["order_sha256"] == orders.setdefault(seed, run["order_sha256"]),
                              "mismatched training window order")
                    check(tuple(f["fields"]) == ("loss", "correct", "tv", "match")
                          and tuple(f["modes"]) == SWAPS and tuple(f["lengths"]) == lengths, "schema")
                    for n in lengths:
                        doc, sizes = f[f"doc_{n}"], f[f"sizes_{n}"]
                        v = f[f"values_{n}"].astype(float)
                        check(doc.shape == sizes.shape == (len(doc),) and (sizes > 0).all()
                              and v.shape == (len(SWAPS), len(doc), 4), "evaluation dimensions")
                        ids, counts = layouts.setdefault((task, n), (doc, sizes))
                        check(np.array_equal(doc, ids) and np.array_equal(sizes, counts), "held-out layout")
                        check(np.isfinite(v).all() and (v >= 0).all()
                              and (v[:, :, 1:] <= sizes[:, None] * (1 + 1e-6)).all(), "invalid totals")
                        check((v[0, :, 2] == 0).all() and (v[0, :, 3] == sizes).all(), "self-comparison")
                        if law == "mean":
                            check((v == v[:1]).all(), "mean swap should be identity")
                        if lm:
                            check(np.array_equal(np.bincount(doc, weights=sizes), article_sizes),
                                  "held-out article sizes")
                            article_losses[law, seed] = np.bincount(doc, weights=v[0, :, 0])
                        else:
                            check(np.array_equal(doc, np.arange(2048)) and (sizes == 1).all(),
                                  "expected 2,048 synthetic examples with one label each")
                        targets = int(sizes.sum())
                        sums = v.sum(axis=1)
                        for inference, (loss, correct, tv, match) in zip(SWAPS, sums):
                            check(match.is_integer() and correct.is_integer(), "noninteger counts")
                            flips = targets - int(match)
                            rows.append(dict(task=task, trained=law, inference=inference, n=n, seed=seed,
                                             targets=targets, flips=flips, flip_pct=100*flips/targets,
                                             nll=loss/targets, accuracy=correct/targets, tv=tv/targets,
                                             delta_nll=(loss-sums[0, 0])/targets))
        if len({starts[task, seed] for seed in SEEDS}) != len(SEEDS):
            raise ValueError(f"Repeated initialization across seeds for {task}")
        if lm and len(set(orders.values())) != len(SEEDS):
            raise ValueError("Repeated training order across LM seeds")
    return rows, article_losses, article_sizes


def aggregate(rows):
    """Means and full ranges over training seeds. Pool counts over the same seeds."""
    groups = {}
    for r in rows:
        groups.setdefault((r["task"], r["trained"], r["inference"], r["n"]), []).append(r)
    summary = {}
    for key, group in groups.items():
        task, law, inference, n = key
        if tuple(r["seed"] for r in group) != SEEDS:
            raise ValueError(f"Unexpected seeds for {key}")
        targets = sum(r["targets"] for r in group)
        flips = sum(r["flips"] for r in group)
        out = dict(task=task, trained=law, inference=inference, n=n, seeds=len(group),
                   targets=targets, flips=flips, flip_pct=100*flips/targets)
        for metric in ("nll", "accuracy", "delta_nll", "tv"):
            values = [r[metric] for r in group]
            out[metric] = np.mean(values)
            out[metric + "_min"] = min(values)
            out[metric + "_max"] = max(values)
        out["perplexity"] = np.exp(out["nll"]) if task == "lm" else ""
        summary[key] = out
    return summary


def paired(losses, sizes):
    """Paired percentile intervals, conditional on the same three fitted seed pairs.

    Resample whole test articles with replacement. Use one shared draw matrix for
    every contrast. Recompute the target-weighted NLL after each draw.
    """
    rng = np.random.default_rng(1704)
    n = len(sizes)
    draws = rng.integers(n, size=(10000, n))
    denominators = sizes[draws].sum(axis=1)
    rows = []
    for reference in ("standard", "guo"):
        for law in laws("lm"):
            if law == reference:
                continue
            diff = np.stack([losses[law, s] - losses[reference, s] for s in SEEDS])
            per_seed = diff.sum(axis=1) / sizes.sum()
            samples = diff.mean(axis=0)[draws].sum(axis=1) / denominators
            lo, hi = np.quantile(samples, [.025, .975])
            row = dict(trained=law, reference=reference, estimate=per_seed.mean(), lo=lo, hi=hi)
            row.update({f"seed_{s}": d for s, d in zip(SEEDS, per_seed)})
            rows.append(row)
    return rows


def figures(folder, tasks, summary, intervals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, muted, blue, red, teal = "#142d49", "#526477", "#205bb0", "#c54722", "#00796c"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "xtick.color": muted,
                         "ytick.color": ink, "axes.labelcolor": muted, "axes.titlecolor": ink,
                         "axes.titleweight": "bold", "axes.titlepad": 10, "legend.frameon": False})

    def label(law):
        if law.startswith("t"):
            return f"{int(law[1:])/1000:g}×"
        return {"mean": "Mean", "guo": "FF (Guo)", "standard": "1× (standard)"}.get(law, law)

    def layout(names, modes, title):
        fig, axs = plt.subplots(1, len(names), figsize=(4.0*len(names)+1.2, .39*len(modes)+2.45),
                                sharey=True, squeeze=False)
        fig.subplots_adjust(left=1.32/fig.get_figwidth(), right=.976, top=.805,
                            bottom=.165, wspace=.12)
        fig.suptitle(title, y=.985, fontsize=15, fontweight="bold")
        for ax, name in zip(axs[0], names):
            ax.set_title(name)
            ax.set_ylim(len(modes)-.5, -.5)
            ax.set_yticks(range(len(modes)), [label(law) for law in modes])
            ax.axhspan(.5, 4.5, color="#ecf4f6", zorder=0)
            ax.grid(axis="x", color="#d5dfe6", linewidth=.65)
            ax.tick_params(length=0, pad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
        return fig, axs[0]

    def ranges(ax, rows, metric, offset, color, marker, text):
        y = np.arange(len(rows)) + offset
        ax.hlines(y, [r[metric + "_min"] for r in rows], [r[metric + "_max"] for r in rows],
                  color=color, lw=1.7)
        ax.plot([r[metric] for r in rows], y, marker, color=color, markersize=5, label=text)

    def save(fig, name, note):
        legend = {}
        for ax in fig.axes:
            handles, labels = ax.get_legend_handles_labels()
            legend.update(zip(labels, handles))
        fig.legend(legend.values(), legend.keys(), loc="upper center",
                   bbox_to_anchor=(.5, .93), ncol=4, handletextpad=.3, columnspacing=1.5)
        fig.text(.5, .067, "Shading marks input and weight normalization, in that order. "
                 "F = Frobenius, S = spectral estimate.", ha="center", color=muted, fontsize=9)
        fig.text(.5, .031, note, ha="center", color=muted, fontsize=9)
        fig.savefig(folder / name, dpi=200, bbox_inches="tight", pad_inches=.16)
        plt.close(fig)

    synthetic = [task for task in tasks if task != "lm"]
    if synthetic:
        names = {"paired": "Paired recall", "aligned": "Aligned recall", "count": "Counting"}
        modes = laws("paired")
        fig, axs = layout([names[t] for t in synthetic], modes, "Held-out accuracy with the trained attention rule")
        for ax, task in zip(axs, synthetic):
            ax.set_xlim(-.04, 1.04)
            ax.set_xticks(np.linspace(0, 1, 5))
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            for n, offset, color, marker in zip((64, 256, 1024), (-.21, 0, .21), (blue, teal, red), ("o", "s", "D")):
                rows = [summary[task, law, "trained", n] for law in modes]
                ranges(ax, rows, "accuracy", offset, color, marker, f"{n} tokens")
            ax.axvline(1/(8 if task == "count" else 16), color=muted, lw=1.1, ls="--", label="Chance", zorder=1)
        save(fig, "retrieval.png",
             "Markers show three-seed means and lines span the seed range. Multipliers apply to standard logits.")

    if "lm" in tasks:
        modes = laws("lm")
        fig, (ax, tv) = layout(["Excess NLL over standard (nats/token)", "Mean total variation after a swap"],
                               modes, "WikiText-103 at 256 tokens")
        gaps = {r["trained"]: r for r in intervals if r["reference"] == "standard"}
        y = np.arange(len(modes)-1)
        ax.axvline(0, lw=.8, color=muted)
        ax.hlines(y, [gaps[k]["lo"] for k in modes[:-1]], [gaps[k]["hi"] for k in modes[:-1]],
                  color=blue, lw=2)
        ax.plot([gaps[k]["estimate"] for k in modes[:-1]], y, "o", color=blue, label="Trained rule")
        ax.plot(0, len(y), "o", color=blue, markerfacecolor="white")
        tv.set_xscale("log")
        for swap, offset, color, marker, name in (("taylor", -.12, teal, "s", "Taylor swap"),
                                                  ("mean", .12, red, "D", "Mean swap")):
            rows = [summary["lm", law, swap, 256] for law in modes[1:]]
            ranges(tv, rows, "tv", 1+offset, color, marker, name)
        tv.text(.5, 0, "Both swaps identical (TV = 0)", transform=tv.get_yaxis_transform(),
                ha="center", va="center", color=muted, fontsize=9)
        save(fig, "language.png",
             "NLL intervals resample articles (95%, three fixed seeds). TV bars span seeds. "
             "Taylor uses a positivity guard on multiplied logits.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--output", type=Path, help="Write outputs here instead of --results")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()
    rows, losses, sizes = collect(args.results, args.tasks)
    summary = aggregate(rows)
    folder = args.output or args.results
    folder.mkdir(exist_ok=True, parents=True)
    write(folder / "metrics.csv", rows)
    write(folder / "summary.csv", list(summary.values()))
    intervals = paired(losses, sizes) if losses else []
    if intervals:
        write(folder / "paired.csv", intervals)
    if not args.no_plot:
        figures(folder, args.tasks, summary, intervals)
    print(f"{len(rows)} evaluations, {len(summary)} aggregates and {len(intervals)} contrasts in {folder}")


if __name__ == "__main__":
    main()

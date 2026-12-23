"""Render the two manuscript figures from the summary CSV files."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from design import GRID, LENGTHS, SWEEP

INK, BLUE, GREEN, ORANGE = "#192f46", "#2259a8", "#007e72", "#bc4724"
GREY = "#546578"
STYLES = [(ORANGE, "D"), (GREEN, "s"), (BLUE, "o")]
mpl.rcParams.update({
    "font.size": 10, "font.family": "DejaVu Sans", "text.color": INK,
    "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.titlepad": 12,
    "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
    "axes.edgecolor": "#bdcad3", "axes.axisbelow": True, "axes.labelpad": 7,
    "ytick.color": GREY, "xtick.color": GREY, "ytick.major.size": 0,
    "xtick.major.size": 0, "ytick.minor.visible": False, "ytick.major.pad": 6,
    "xtick.major.pad": 7, "grid.color": "#dde4eb", "legend.frameon": False,
    "lines.linewidth": 1.9, "lines.markersize": 5, "lines.markeredgewidth": .5,
    "lines.markeredgecolor": "white", "savefig.dpi": 155,
})


def read(results, name, key="mode"):
    with (results/name).open() as f:
        return {(int(r["n"]), r[key]): r for r in csv.DictReader(f)}


def values(data, keys, field):
    return np.array([float(data[k][field]) for k in keys])


def log_axis(ax, ticks, labels=None):
    ax.set_yscale("log")
    ax.set_yticks(ticks, labels or [str(t) for t in ticks])
    ax.set_ylim(ticks[0]*.65, ticks[-1]*1.55)
    ax.minorticks_off()


def axes_title(ax, title):
    ax.set_title(title, loc="left", fontsize=12)
    ax.grid(axis="y", linewidth=.8)


def length_plot(results, q):
    timing = read(results, "timings.csv", "kind")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 4.3))
    fig.subplots_adjust(left=.07, bottom=.23, top=.86, right=.98, wspace=.24)
    axes_title(a, "A   Prediction TV from normalized softmax")
    axes_title(b, "B   Attention cache across all layers (MiB)")
    x = np.arange(len(LENGTHS))
    keys = [(n, "norm") for n in LENGTHS]
    for (color, marker), name, label in zip(STYLES, ("native", "mean", "linear"),
                                             ("Native Qwen", "Running mean", "Taylor"), strict=True):
        field = "tv_" + name
        a.fill_between(x, values(q, keys, field+"_lo"), values(q, keys, field+"_hi"),
                       color=color, alpha=.16, linewidth=0)
        a.plot(x, values(q, keys, field), marker=marker, color=color, label=label)
    for (color, marker), kind, label in zip(STYLES, ("exact", "mean", "linear"),
                                             ("Exact KV", "Running mean", "Taylor"), strict=True):
        b.plot(x, values(timing, [(n, kind) for n in LENGTHS], "cache_mib"),
               marker=marker, label=label, color=INK if kind == "exact" else color)
    log_axis(a, [0.0001, 0.001, 0.01, 0.1, 1])
    log_axis(b, [.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1,000", "10,000"])
    for ax in (a, b):
        ax.set_xticks(x, ["256", "512", "1,024", "2,048", "4,096", "8,192", "16,384"])
        ax.tick_params(axis="x", labelsize=9)
        ax.set_xlabel("Context length (tokens)")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=3,
                  columnspacing=1.4, fontsize=9.5)
    fig.savefig(results/"lengths.png")
    plt.close(fig)


def sweep_plot(results, q, costs):
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(12, 7.15))
    fig.subplots_adjust(left=.055, bottom=.15, top=.92, right=.98, wspace=.16, hspace=.37)
    axes_title(a, "A   Extra loss vs native Qwen (nats/token)")
    axes_title(b, "B   Prediction TV from native Qwen")
    axes_title(c, "C   Prediction TV from the linear approximation")
    axes_title(d, "D   Median log₁₀ loader CCX count per row")
    x = np.arange(len(GRID))
    for (color, marker), n in zip(STYLES, SWEEP, strict=True):
        keys = [(n, mode) for mode in GRID]
        for ax, field in [(a, "delta_native"), (b, "tv_native"), (c, "tv_linear"),
                          (d, "log10_loader_ccx_median")]:
            data = costs if ax is d else q
            ax.plot(x, values(data, keys, field), marker=marker, color=color,
                    label=f"{n:,} tokens", markersize=5.2)
    a.set_yticks([0, 2, 4, 6, 8, 10])
    b.set_yticks([0, .25, .5, .75, 1])
    log_axis(c, [.0001, .001, .01, .1, 1])
    b.axhline(.05, ls="--", color=GREY, lw=.9)
    c.axhline(.01, ls="--", color=GREY, lw=.9)
    for ax in (a, b, c, d):
        ax.axvspan(-.45, 3.5, color="#f2f5f8", zorder=-10)
        ax.set_xlim(-.45, 11.45)
        ax.set_xticks(x, ["Norm", "G25", "G50", "G75", ".125", ".25", ".5", ".75",
                          ".875", ".925", ".975", "1"])
        ax.tick_params(axis="x", labelsize=8.6)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.5, .04))
    fig.text(.5, .022, "Shaded settings use prefix norms. Numbers are fractions of native logits.",
             ha="center", fontsize=10, color=GREY)
    fig.savefig(results/"sweep.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent/"results")
    results = parser.parse_args().results
    quality = read(results, "quality.csv")
    length_plot(results, quality)
    sweep_plot(results, quality, read(results, "resources.csv"))

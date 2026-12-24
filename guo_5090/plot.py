"""Publication figure from the checked three-seed grid. CPU only."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

if __package__:
    from .plan import DEPTHS, TASKS, WIDTHS
else:
    from plan import DEPTHS, TASKS, WIDTHS

HERE = Path(__file__).resolve().parent
INK, GREY = "#142b43", "#496073"
COLORS = ("#007668", "#bb4d14", "#5947ac")
MARKERS = ("o", "s", "^")
SHADE = LinearSegmentedColormap.from_list("accuracy", ["#f3f7fa", "#94cad0", "#123f64"])
GROUPS = (("Standard", "standard", "accuracy"),
          ("Guo", "guo", "accuracy"),
          ("Std → Guo", "standard", "guo_accuracy"),
          ("Guo → Std", "guo", "standard_accuracy"))
TITLES = ("Aligned recall", "Counting")
STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
         "text.color": INK, "axes.labelcolor": GREY, "axes.edgecolor": "#adbcc6",
         "axes.spines.right": False, "axes.spines.top": False, "axes.axisbelow": True,
         "axes.titleweight": "bold", "xtick.major.size": 0, "xtick.minor.visible": False,
         "ytick.major.size": 0, "ytick.minor.visible": False, "xtick.color": GREY,
         "ytick.color": GREY, "xtick.major.pad": 6, "ytick.major.pad": 5,
         "grid.color": "#d8e2e9", "legend.frameon": False}


def accuracy(ax, task, title, chance, cells):
    ax.set_title(f"{title}  (chance {chance}%)", pad=10, size=12)
    matrix = np.array([[float(cells[task, d, depth, train][metric]) for depth in DEPTHS]
                       for _, train, metric in GROUPS for d in WIDTHS])
    if matrix.min() < 0 or matrix.max() > 1:
        raise ValueError("Expected accuracies between 0 and 1")
    for (y, x), v in np.ndenumerate(matrix):
        ax.add_patch(plt.Rectangle((x-.5, y-.5), 1, 1, facecolor=SHADE(v),
                                   edgecolor="white", lw=.8))
        ax.text(x, y, f"{v*100:.1f}", size=10, ha="center", va="center",
                color="white" if v > .72 else INK)
    ax.set_xlim(-.5, len(DEPTHS)-.5)
    ax.set_ylim(len(matrix)-.5, -.5)
    for i, (name, _, _) in enumerate(GROUPS):
        if i:
            ax.axhline(i*3-.5, lw=3, color="white")
        ax.text(-.105, 3*i+1, name, transform=ax.get_yaxis_transform(),
                ha="right", va="center", weight="bold", size=9.5)
    ax.set_yticks(range(len(matrix)), list(WIDTHS)*len(GROUPS))
    ax.text(-.046, 1.028, "Width", transform=ax.transAxes, color=GREY,
            ha="center", va="bottom", size=9)
    ax.set_xticks(range(len(DEPTHS)), DEPTHS)
    ax.set_xlabel("Layers")
    ax.spines[:].set_visible(False)


def distances(ax, task, title, cells):
    ax.set_title(title, pad=8, size=12)
    ax.set_yscale("log")
    ax.grid(axis="y", lw=.8)
    ax.axhline(np.finfo(np.float64).eps, color="#788790", ls=":", lw=1.15)
    x = np.arange(len(DEPTHS))
    for d, color, marker in zip(WIDTHS, COLORS, MARKERS, strict=True):
        rows = [cells[task, d, depth, "guo"] for depth in DEPTHS]
        for mode, style in (("mean", "-"), ("taylor", "--")):
            y, lo, hi = ([float(r[mode+"_trace"+s]) for r in rows] for s in ("", "_min", "_max"))
            if min(lo) <= 0 or max(hi) > 1:
                raise ValueError("Expected nonzero trace distances at most one")
            ax.fill_between(x, lo, hi, color=color, alpha=.11, linewidth=0)
            ax.plot(x, y, ls=style, marker=marker, color=color, lw=1.6, ms=5.2,
                    mew=.6, mec="white")
    ax.set_xticks(x, DEPTHS)
    ax.set_xlabel("Layers")


def legend(fig):
    handles = [Line2D([], [], color=c, marker=m, label=f"Width {d}", lw=1.9)
               for d, c, m in zip(WIDTHS, COLORS, MARKERS, strict=True)]
    handles.extend([Line2D([], [], color=INK, ls="-", lw=1.9, label="Mean"),
                    Line2D([], [], color=INK, ls="--", lw=1.9, label="Taylor"),
                    Line2D([], [], color="#788790", ls=":", lw=1.5, label="FP64 ε")])
    fig.legend(handles=handles, ncols=len(handles), loc="lower center",
               bbox_to_anchor=(.515, .013), handlelength=2.6, columnspacing=2.8)


@mpl.rc_context(STYLE)
def plot(path):
    with (path/"grid.csv").open(encoding="utf-8") as f:
        cells = {(r["task"], int(r["width"]), int(r["depth"]), r["train"]): r
                 for r in csv.DictReader(f)}
    fig = plt.figure(figsize=(12.5, 10.1))
    gs = fig.add_gridspec(2, 2, left=.128, right=.975, top=.891, bottom=.108,
                          wspace=.43, hspace=.48, height_ratios=(1.39, 1))
    fig.text(.024, .964, "A   Accuracy across widths and depths", weight="bold", size=15)
    fig.text(.024, .934, "Percent correct across three seeds and 2,048 episodes at length 256. Arrows show training → evaluation with frozen weights.",
             size=10.2, color=GREY)
    fig.text(.024, .444, "B   Final-query trace distance from exact Guo attention", weight="bold", size=15)
    fig.text(.024, .416, "Frozen Guo-trained weights on 32 episodes in FP64. Lines show seed means and bands show seed ranges.",
             size=10.2, color=GREY)
    legend(fig)
    axes = []
    for i, (task, title, chance) in enumerate(zip(TASKS, TITLES, ("6.25", "12.5"), strict=True)):
        accuracy(fig.add_subplot(gs[0, i]), task, title, chance, cells)
        ax = fig.add_subplot(gs[1, i])
        distances(ax, task, title, cells)
        if i == 0:
            ax.set_ylabel("Trace distance")
        axes.append(ax)
    ymin = min(ax.get_ylim()[0] for ax in axes)
    ymax = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(ymin, ymax)
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10., numticks=7))
    fig.savefig(path/"depth.png", dpi=190)
    fig.savefig(path/"depth.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE/"results")
    plot(p.parse_args().results)

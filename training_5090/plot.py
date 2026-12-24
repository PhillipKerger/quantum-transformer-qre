"""Render seed-aware figures from the CSV tables on CPU."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from report import SYNTH, TRAIN, EVAL, TASKS, NAMES, SEEDS, HERE

INK = "#142d49"
GREY = "#526477"
COLORS = dict(standard="#205bb0", guo="#c54722", mean="#00796c",
              taylor="#7c48a2", projected="#8357aa")
SHAPES = dict(standard="o", guo="D", mean="s", taylor="^", projected="^")
mpl.rcParams.update({
    "font.size": 10, "font.family": "DejaVu Sans", "text.color": INK,
    "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.titlepad": 11,
    "axes.spines.right": False, "axes.spines.top": False, "axes.spines.left": False,
    "axes.edgecolor": "#bdcad3", "axes.axisbelow": True, "axes.labelpad": 7,
    "ytick.color": GREY, "xtick.color": GREY, "ytick.major.size": 0,
    "xtick.major.size": 0, "ytick.minor.visible": False, "ytick.major.pad": 5,
    "xtick.major.pad": 6, "grid.color": "#dce4ec", "legend.frameon": False,
    "lines.linewidth": 1.85, "lines.markersize": 5.6, "lines.markeredgewidth": .55,
    "lines.markeredgecolor": "white", "savefig.dpi": 150,
})


def load(base, name):
    with (base/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def legend(modes):
    return [Line2D([], [], color=COLORS[m], marker=SHAPES[m], label=NAMES[m]) for m in modes]


def retrieval(base, summary):
    data = load(base, "metrics")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.15))
    fig.subplots_adjust(left=.08, right=.976, top=.922, bottom=.16, wspace=.16, hspace=.37)
    ns = (64, 128, 256, 512, 1024)
    titles = ["A   Separate key and value tokens", "B   Key added to value",
              "C   Same pairing, aligned Q and K at initialization", "D   Counting control"]
    for ax, task, title in zip(axes.flat, TASKS[:-1], titles, strict=True):
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", linewidth=.7)
        ax.axvspan(2.5, 4.5, color="#f1f5f8", zorder=-10)
        ax.axhline(12.5 if task=="count" else 6.25, ls="--", color=GREY, lw=1.05)
        for j, m in enumerate(SYNTH):
            x = np.arange(len(ns)) + (j - 1.5)*.085
            means = [100*float(summary[task, m, m, n]["accuracy"]) for n in ns]
            y = [[100*float(r["accuracy"]) for r in data if
                  r["task"]==task and r["trained"]==r["inference"]==m and int(r["n"])==n]
                 for n in ns]
            ax.vlines(x, np.min(y, 1), np.max(y, 1), color=COLORS[m], lw=1, alpha=.7)
            ax.plot(x, means, color=COLORS[m], marker=SHAPES[m], lw=1.4)
        ax.set(xlim=(-.4,4.4), ylim=(-4,105))
        ax.set_xticks(np.arange(len(ns)), ["64","128","256","512","1,024"])
        ax.set_yticks([0,25,50,75,100], ["0%", "25%", "50%", "75%", "100%"])
    fig.legend(handles=legend(SYNTH), loc="lower center", ncol=4, bbox_to_anchor=(.5, .052))
    fig.text(.5, .036, "Accuracy by sequence length in tokens. Bars span three seeds. "
             "Shading marks unseen lengths. Dashes show chance.", ha="center", fontsize=9.2, color=GREY)
    fig.savefig(base/"retrieval.png")
    plt.close(fig)


def language(base, summary):
    trace = load(base, "learning")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.7, 4.4), gridspec_kw={"width_ratios":[1,1.16]})
    fig.subplots_adjust(left=.062, right=.978, bottom=.22, top=.85, wspace=.28)
    ax.set_title("A   Training loss (nats/token)", loc="left", fontsize=11.8)
    ax.grid(axis="y", linewidth=.8)
    for j, m in enumerate(TRAIN):
        series = [[r for r in trace if r["task"]=="lm" and r["trained"]==m and
                   int(r["seed"])==seed] for seed in SEEDS]
        x = np.array([float(r["tokens"]) for r in series[0]])/1e6
        y = np.array([[float(r["loss"]) for r in trial] for trial in series])
        ax.fill_between(x, y.min(0), y.max(0), color=COLORS[m], alpha=.14)
        ax.plot(x, y.mean(0), color=COLORS[m], marker=SHAPES[m], markevery=(j,4))
    ax.set_xlabel("Training targets (millions)")
    ax.legend(handles=legend(TRAIN), loc="upper right", ncol=2, fontsize=8.8, columnspacing=1.4)
    bx.set_title("B   Held-out loss after swapping attention", loc="left", fontsize=11.8)
    mat = np.array([[float(summary["lm", tr, m, 256]["nll"]) for m in EVAL] for tr in TRAIN])
    bx.imshow(mat, cmap="Blues", aspect="auto", vmin=mat.min()-.3)
    bx.set_xticks(range(len(EVAL)), [NAMES[m] for m in EVAL], fontsize=9)
    bx.set_yticks(range(len(TRAIN)), [NAMES[m] for m in TRAIN], fontsize=9.2)
    bx.set_xlabel("Attention at inference")
    bx.set_ylabel("Training")
    for i, j in np.ndindex(mat.shape):
        val = mat[i,j]
        col = "white" if val > (mat.max()+mat.min())*.5 else INK
        bx.text(j, i, f"{val:.4f}", ha="center", va="center", color=col, fontsize=9.6,
                fontweight="bold" if i==j else "normal")
    fig.text(.5,.032,"WikiText-103   /   39.87M parameters   /   Means over three seeds   /   "
             "Bold cells keep the training attention law.", ha="center", color=GREY, fontsize=9.5)
    fig.savefig(base/"language.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=HERE/"results")
    results = parser.parse_args().results
    summary = {(r["task"], r["trained"], r["inference"], int(r["n"])): r
               for r in load(results, "summary")}
    retrieval(results, summary)
    language(results, summary)
